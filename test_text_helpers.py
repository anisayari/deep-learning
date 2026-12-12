import importlib.util
import tempfile
import unittest
from pathlib import Path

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
