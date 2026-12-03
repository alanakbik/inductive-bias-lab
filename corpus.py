"""
The data of one task: training lines, test lines and the vocabulary.

    corpus = Corpus("data/recall")
    corpus.train_lines     ["a 4 k 7 ? k = 7", ...]
    corpus.test_sets       {4: [lines], 8: [lines], ...}   (from test_len4.txt, test_len8.txt, ...)
    corpus.vocab           ["<pad>", "<eol>", "0", "1", ..., "z"]   (id -> token)
    corpus.train_stream    all training lines as ONE tensor of token ids, <eol> after every line

Tokens are whitespace-separated words, so the vocabulary is simply the set of words in
train.txt plus two special tokens:
    <eol>  end of line, separates the examples in the token stream
    <pad>  fills up rows that are not full (only needed for bidirectional packing)

If the folder does not exist and its name is a task in tasks.py, the data is generated first.
"""

import glob
import os
import re

import torch

from tasks import TASKS, write_task_data

PAD = "<pad>"
EOL = "<eol>"


class Corpus:
    def __init__(self, data_dir):
        task_name = os.path.basename(os.path.normpath(data_dir))
        if not os.path.exists(os.path.join(data_dir, "train.txt")) and task_name in TASKS:
            write_task_data(task_name, out_dir=os.path.dirname(os.path.normpath(data_dir)) or ".")

        self.name = task_name
        with open(os.path.join(data_dir, "train.txt")) as f:
            self.train_lines = [line.strip() for line in f if line.strip()]

        self.test_sets = {}
        for path in glob.glob(os.path.join(data_dir, "test_len*.txt")):
            length = int(re.search(r"test_len(\d+)", path).group(1))
            with open(path) as f:
                self.test_sets[length] = [line.strip() for line in f if line.strip()]
        self.test_sets = dict(sorted(self.test_sets.items()))

        self.vocab = [PAD, EOL] + sorted({tok for line in self.train_lines for tok in line.split()})
        stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.train_stream = torch.tensor(
            [stoi[tok] for line in self.train_lines for tok in line.split() + [EOL]], dtype=torch.long
        )

    def sample_sequences(self, batch_size, context_length, generator=None):
        """batch_size random windows of context_length + 1 tokens from the training stream.
        Returns (batch_size, context_length + 1): the +1 is the target of the last position."""
        starts = torch.randint(0, len(self.train_stream) - context_length - 1, (batch_size,), generator=generator)
        return torch.stack([self.train_stream[s:s + context_length + 1] for s in starts])

    def __repr__(self):
        return (f"Corpus('{self.name}': {len(self.train_lines)} training lines, "
                f"{len(self.train_stream)} tokens, vocab size {len(self.vocab)}, "
                f"test lengths {list(self.test_sets)})")
