import os
import pickle
from contextlib import suppress
from itertools import zip_longest
from tempfile import NamedTemporaryFile

import numpy as np

CODES = {'<PAD>': 0, '<EOS>': 1, '<UNK>': 2, '<GO>': 3 }


def load_data(path):
    """
    Load Dataset from File
    """
    input_file = os.path.join(path)
    with open(input_file, 'r', encoding='utf-8-sig') as f:
        return f.read()


def preprocess_and_save_data(source_path, target_path, text_to_ids):
    """
    Preprocess Text Data.  Save to to file.
    """
    source_text, target_text, count = _aligned_text(source_path, target_path)
    source_vocab_to_int, source_int_to_vocab = create_lookup_tables(source_text)
    target_vocab_to_int, target_int_to_vocab = create_lookup_tables(target_text)

    source_text, target_text = text_to_ids(source_text, target_text, source_vocab_to_int, target_vocab_to_int)

    if len(source_text) != count or len(target_text) != count:
        raise ValueError("Encoder must produce one sequence per input sentence")

    _save("preprocess.p", (
        (source_text, target_text),
        (source_vocab_to_int, target_vocab_to_int),
        (source_int_to_vocab, target_int_to_vocab),
    ))


def _aligned_text(source_path, target_path):
    sources, targets = [], []
    with open(source_path, encoding="utf-8-sig") as left, open(target_path, encoding="utf-8-sig") as right:
        for line_number, (source, target) in enumerate(zip_longest(left, right, fillvalue=""), 1):
            source, target = source.strip(), target.strip()
            if not source and not target:
                continue
            if not source or not target:
                raise ValueError(f"Unpaired sentence on line {line_number}")
            sources.append(source.lower())
            targets.append(target.lower())
    if not sources:
        raise ValueError("Provide at least one pair of sentences")
    # Callbacks using split("\n") must see the same sentence boundaries.
    return "\n".join(sources), "\n".join(targets), len(sources)


def _save(path, value):
    """Replace a trusted local artifact only after a complete, flushed write."""
    directory = os.path.dirname(os.path.abspath(path))
    pending = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            pending = temporary.name
            pickle.dump(value, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(pending, path)
        pending = None
    finally:
        if pending is not None:
            with suppress(FileNotFoundError):
                os.unlink(pending)


def load_preprocess():
    """
    Load the Preprocessed Training data and return them in batches of <batch_size> or less
    """
    with open('preprocess.p', mode='rb') as in_file:
        return pickle.load(in_file)


def create_lookup_tables(text):
    """
    Create lookup tables for vocabulary
    """
    vocab_to_int = CODES.copy()
    for word in text.split():
        if word not in vocab_to_int:
            vocab_to_int[word] = len(vocab_to_int)

    int_to_vocab = {v_i: v for v, v_i in vocab_to_int.items()}

    return vocab_to_int, int_to_vocab


def save_params(params):
    """
    Save parameters to file
    """
    _save("params.p", params)


def load_params():
    """
    Load parameters from file
    """
    with open('params.p', mode='rb') as in_file:
        return pickle.load(in_file)


def batch_data(source, target, batch_size, drop_last=True):
    """Preserve fixed training shapes or retain the final partial evaluation batch."""
    if len(source) != len(target) or batch_size <= 0:
        raise ValueError("Aligned inputs and a positive batch size are required")
    for start_i in range(0, len(source), batch_size):
        if drop_last and start_i + batch_size > len(source):
            break
        source_batch = source[start_i:start_i + batch_size]
        target_batch = target[start_i:start_i + batch_size]
        yield np.array(pad_sentence_batch(source_batch)), np.array(pad_sentence_batch(target_batch))


def pad_sentence_batch(sentence_batch):
    """
    Pad sentence with <PAD> id
    """
    max_sentence = max((len(sentence) for sentence in sentence_batch), default=0)
    return [list(sentence) + [CODES['<PAD>']] * (max_sentence - len(sentence))
            for sentence in sentence_batch]
