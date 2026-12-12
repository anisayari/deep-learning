import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def helper(folder, filename="helper.py"):
    spec = importlib.util.spec_from_file_location(folder, Path(__file__).parent / folder / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


seq = helper("seq2seq")
translation = helper("language-translation")
embeddings = helper("embeddings", "utils.py")


class TextTest(unittest.TestCase):
    def test_reserved_and_first_seen_vocabulary(self):
        for forward, reverse in [
            translation.create_lookup_tables("z z <GO> a <PAD>"),
            seq.extract_vocab("z z <s> a <pad>")[::-1],
        ]:
            self.assertEqual((forward["z"], forward["a"]), (4, 5))
            self.assertEqual([forward[reverse[i]] for i in range(6)], list(range(6)))

    def test_batch_alignment_and_remainder(self):
        for module in (seq, translation):
            self.assertEqual(len(list(module.batch_data([[1]] * 3, [[2]] * 3, 2))), 1)
            rows = list(module.batch_data([[1]] * 3, [[2]] * 3, 2, drop_last=False))
            self.assertEqual([len(x) for x, _ in rows], [2, 1])
            with self.assertRaises(ValueError):
                list(module.batch_data([1], [], 1))
            with self.assertRaises(ValueError):
                list(module.batch_data([], [], 0))

    def test_padding_does_not_mutate_input(self):
        sources = [[1, 2]]
        result = seq.pad_id_sequences(sources, {"<pad>": 0}, [(3,)], {"<pad>": 4}, 3)
        self.assertEqual(result, ([[0, 2, 1]], [[3, 4, 4]]))
        self.assertEqual(sources, [[1, 2]])
        with self.assertRaises(ValueError):
            seq.pad_id_sequences(sources, {"<pad>": 0}, [[3]], {"<pad>": 4}, 1)
        self.assertEqual(translation.pad_sentence_batch([]), [])

    def test_next_token_batches_exclude_missing_successors(self):
        for n, expected in [(0, 0), (6, 0), (7, 1), (12, 1), (13, 2)]:
            batches = embeddings.get_batches(list(range(n)), 2, 3)
            self.assertEqual(len(batches), expected)
            for x, y in batches:
                self.assertEqual(x.shape, (2, 3))
                np.testing.assert_array_equal(x + 1, y)
        with self.assertRaises(ValueError):
            embeddings.get_batches([], 2, 0)

    def test_misaligned_files_fail_before_processing(self):
        with tempfile.TemporaryDirectory() as root:
            a = Path(root) / "a"
            b = Path(root) / "b"
            a.write_text("one\ntwo\n", encoding="utf-8")
            b.write_text("un\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                translation.preprocess_and_save_data(a, b, lambda *args: self.fail())

    def test_masking_a_numpy_batch_cannot_modify_the_original_tokens(self):
        tokens = np.arange(13)
        x, y = embeddings.get_batches(tokens, 2, 3)[0]
        x[0, 0] = 100
        y[0, 0] = 200
        np.testing.assert_array_equal(tokens, np.arange(13))

    def test_next_token_inputs_require_a_single_sequence(self):
        for size in (0, 2, 13):
            with self.assertRaises(ValueError):
                embeddings.get_batches(np.arange(size * 2).reshape(size, 2), 2, 3)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        self.source = Path("source.txt")
        self.target = Path("target.txt")

    def preprocess(self, encode):
        translation.preprocess_and_save_data(self.source, self.target, encode)

    @staticmethod
    def encode(source, target, source_vocab, target_vocab):
        def tokens(text, vocabulary):
            return [[vocabulary[word] for word in line.split()] for line in text.split("\n")]

        return tokens(source, source_vocab), tokens(target, target_vocab)

    def test_bom_and_trailing_newlines_do_not_create_empty_pairs(self):
        self.source.write_bytes("One\r\nTwo\r\n".encode("utf-8-sig"))
        self.target.write_text("Un\nDeux", encoding="utf-8")
        self.preprocess(self.encode)
        (source, target), (source_vocab, target_vocab), _ = translation.load_preprocess()
        self.assertEqual(source, [[source_vocab["one"]], [source_vocab["two"]]])
        self.assertEqual(target, [[target_vocab["un"]], [target_vocab["deux"]]])

    def test_empty_or_misaligned_sentences_never_replace_a_valid_checkpoint(self):
        self.source.write_text("One\nTwo", encoding="utf-8")
        self.target.write_text("Un\nDeux", encoding="utf-8")
        self.preprocess(self.encode)
        checkpoint = Path("preprocess.p")
        previous = checkpoint.read_bytes()
        for source, target in [("", ""), ("one\n  \ntwo", "un\ndeux\ntrois")]:
            self.source.write_text(source, encoding="utf-8")
            self.target.write_text(target, encoding="utf-8")
            with self.assertRaises(ValueError):
                self.preprocess(self.encode)
            self.assertEqual(checkpoint.read_bytes(), previous)

    def test_matching_blank_lines_are_ignored_and_dropped_pairs_are_rejected(self):
        self.source.write_text("One\n\nTwo", encoding="utf-8")
        self.target.write_text("Un\n \nDeux", encoding="utf-8")
        self.preprocess(self.encode)
        self.assertEqual(translation.load_preprocess()[0], ([[4], [5]], [[4], [5]]))
        with self.assertRaises(ValueError):
            self.preprocess(lambda *args: ([[4]], [[4]]))

    def test_failed_write_preserves_previous_files_and_retry_works(self):
        self.source.write_text("hello", encoding="utf-8")
        self.target.write_text("bonjour", encoding="utf-8")
        self.preprocess(self.encode)
        translation.save_params(("old", 2))
        snapshot = {p: p.read_bytes() for p in Path.cwd().iterdir()}

        def write_partial(value, stream):
            stream.write(b"partial")
            raise OSError("simulated write error")

        with patch.object(translation.pickle, "dump", side_effect=write_partial):
            with self.assertRaises(OSError):
                self.preprocess(self.encode)
            with self.assertRaises(OSError):
                translation.save_params(("new", 3))
        self.assertEqual({p: p.read_bytes() for p in Path.cwd().iterdir()}, snapshot)
        self.assertEqual(translation.load_params(), ("old", 2))
        translation.save_params(("new", 3))
        self.assertEqual(translation.load_params(), ("new", 3))

    def test_denied_replacement_keeps_old_parameters_and_removes_temporary_file(self):
        translation.save_params(("old", 2))
        blocked = patch.object(translation.os, "replace", side_effect=PermissionError("busy"))
        with blocked, self.assertRaises(PermissionError):
            translation.save_params(("new", 3))
        self.assertEqual(translation.load_params(), ("old", 2))
        self.assertEqual([p.name for p in Path.cwd().iterdir()], ["params.p"])
