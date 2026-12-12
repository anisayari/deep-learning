import os


def load_data(path):
    input_file = os.path.join(path)
    with open(input_file, "r", encoding='utf-8-sig') as f:
        data = f.read()

    return data


def extract_vocab(data):
    # Keep the historical end marker and the four checkpoint-compatible IDs.
    words = ['<pad>', '<unk>', '<s>', r'<\s>']
    vocab_to_int = {word: index for index, word in enumerate(words)}
    for word in data.split():
        if word not in vocab_to_int:
            vocab_to_int[word] = len(vocab_to_int)
    int_to_vocab = {index: word for word, index in vocab_to_int.items()}
    return int_to_vocab, vocab_to_int


def pad_id_sequences(source_ids, source_vocab_to_int, target_ids, target_vocab_to_int, sequence_length):
    """Pad both sides, then reverse the source as expected by the encoder."""
    if len(source_ids) != len(target_ids):
        raise ValueError("Source and target sentence counts differ")

    def pad(sentence, pad_id):
        if len(sentence) > sequence_length:
            raise ValueError("A sentence exceeds sequence_length")
        return list(sentence) + [pad_id] * (sequence_length - len(sentence))

    sources = [pad(row, source_vocab_to_int['<pad>'])[::-1] for row in source_ids]
    targets = [pad(row, target_vocab_to_int['<pad>']) for row in target_ids]
    return sources, targets


def batch_data(source, target, batch_size, drop_last=True):
    """Batch aligned examples, optionally retaining a short final batch."""
    if len(source) != len(target) or batch_size <= 0:
        raise ValueError("Aligned inputs and a positive batch size are required")
    for start in range(0, len(source), batch_size):
        end = start + batch_size
        if drop_last and end > len(source):
            break
        yield source[start:end], target[start:end]
