"""
The data of one corpus: a folder with plain text files of DOCUMENTS (examples, articles, stories).

    document_separator="\n"    (default, tasks): every line is a document
    document_separator="\n\n"  (text): documents are separated by a blank line and may span
                               several lines; a line break inside a document becomes the token <nl>

    data/recall/                          data/wikitext2/
        train.txt                             train.txt
        test_len4.txt, test_len8.txt ...      valid.txt
                                              test.txt

    corpus = Corpus("data/recall")
    corpus.train_lines     ["a 4 k 7 ? k = 7", ...]          (one entry per document)
    corpus.test_sets       {4: [lines], 8: [lines], ...}   from test_len*.txt (task accuracy)
    corpus.valid_lines     lines of valid.txt, if it exists  (perplexity)
    corpus.test_lines      lines of test.txt, if it exists   (perplexity)
    corpus.vocab           ["<pad>", "<eol>", "<unk>", ...]  (id -> token)

Tokens are whitespace-separated words. All training documents are concatenated into ONE token
stream, as in LM pretraining, with an <eol> token before the first document and after every
document. <eol> is the document separator, like GPT-2's <|endoftext|>: the model learns where a
document ends, and document masking uses it to keep documents apart.

    <eol> a 4 k 7 ? k = 7 <eol> z 0 ? z = 0 <eol> ...                      (tasks)
    <eol> = Robert Boulter = <nl> Robert Boulter is an actor . <nl> ... <eol>  (text, one article)

Next to the token stream there is a stream of ANSWER FLAGS, which marks the tokens after the
first "=" of a line, up to and including the <eol> that ends the line:

    <eol> a 4 k 7 ? k = 7 <eol> z 0 ? z = 0 <eol>
      0   0 0 0 0 0 0 0 1   1   0 0 0 0 0 1   1

The trainer uses these flags when it trains with loss_on="answers" (prefix completion);
with loss_on="all" (language modelling) every token is a target and the flags are ignored.

If the folder does not exist and its name is a task in tasks.py, the data is generated first.
"""

import glob
import os
import re
from array import array

import torch

from tasks import TASKS, write_task_data

PAD = "<pad>"  # fills up packed rows that are not full (bidirectional LM)
EOL = "<eol>"  # end of line: separates the lines in the token stream
UNK = "<unk>"  # tokens that do not occur in train.txt
NL = "<nl>"    # a line break inside a document (only with document_separator="\n\n")


def words_of(document):
    """Whitespace tokenization; a line break inside a document becomes the token <nl>."""
    return document.replace("\n", f" {NL} ").split()


def encode_lines(lines, stoi):
    """
    Turn lines of text into the token stream, the answer flags and the line starts.
        tokens        (L,) token ids:  <eol> line_1 <eol> line_2 <eol> ...
        answer_flags  (L,) bool: True for tokens after the first "=" of their line (incl. the <eol>)
        line_starts   positions of the <eol> tokens that begin a line (training windows start here)
    """
    # compact arrays instead of Python lists: 8 bytes per token instead of ~36 (matters for large files)
    tokens, answer_flags, line_starts = array("q", [stoi[EOL]]), array("b", [0]), array("q")
    for line in lines:
        words = words_of(line)
        line_starts.append(len(tokens) - 1)  # the <eol> just before this line
        after_delimiter = False
        for word in words:
            tokens.append(stoi.get(word, stoi[UNK]))
            answer_flags.append(after_delimiter)
            if word == "=":
                after_delimiter = True
        tokens.append(stoi[EOL])
        answer_flags.append(after_delimiter)  # the <eol> ends the answer
    return (torch.frombuffer(tokens, dtype=torch.int64).clone(),
            torch.frombuffer(answer_flags, dtype=torch.int8).bool(),
            torch.frombuffer(line_starts, dtype=torch.int64).clone() if line_starts else torch.zeros(0, dtype=torch.long))


def read_documents(path, separator="\n"):
    """separator "\n": every line is a document. "\n\n": documents are separated by a blank line."""
    with open(path) as f:
        text = f.read()
    return [document.strip() for document in text.split(separator) if document.strip()]


class Corpus:
    def __init__(self, data_dir, document_separator="\n"):
        self.name = os.path.basename(os.path.normpath(data_dir))
        self.document_separator = document_separator
        if not os.path.exists(os.path.join(data_dir, "train.txt")) and self.name in TASKS:
            write_task_data(self.name, out_dir=os.path.dirname(os.path.normpath(data_dir)) or ".")

        self.train_lines = read_documents(os.path.join(data_dir, "train.txt"), document_separator)

        # optional: held-out text for perplexity
        valid_path, test_path = os.path.join(data_dir, "valid.txt"), os.path.join(data_dir, "test.txt")
        self.valid_lines = read_documents(valid_path, document_separator) if os.path.exists(valid_path) else []
        self.test_lines = read_documents(test_path, document_separator) if os.path.exists(test_path) else []

        # optional: task test sets for exact-match accuracy, one per length
        self.test_sets = {}
        for path in glob.glob(os.path.join(data_dir, "test_len*.txt")):
            length = int(re.search(r"test_len(\d+)", path).group(1))
            self.test_sets[length] = read_documents(path)  # task examples: always one per line
        self.test_sets = dict(sorted(self.test_sets.items()))

        specials = [PAD, EOL, UNK]
        words = sorted({w for line in self.train_lines for w in words_of(line)} - set(specials))
        self.vocab = specials + words
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.train_tokens, self.train_answer_flags, self.train_line_starts = encode_lines(self.train_lines, self.stoi)

    def sample_sequences(self, batch_size, context_length, generator=None, start_anywhere=False):
        """
        batch_size random windows of context_length + 1 tokens from the training stream.
        start_anywhere=False: every window starts at the <eol> in front of a line, so it never begins
            in the middle of an example (every answer in the window has its complete prompt in view).
            Right for tasks, where a line is one example.
        start_anywhere=True: a window can start at any token. Right for running text, where lines
            (paragraphs or articles) are often longer than a window: otherwise only the beginning of
            every line would ever be trained on.
        Returns tokens and answer flags, both (batch_size, context_length + 1).
        """
        if start_anywhere:
            starts = torch.randint(0, len(self.train_tokens) - context_length, (batch_size,), generator=generator)
        else:
            valid_starts = self.train_line_starts[self.train_line_starts + context_length + 1 <= len(self.train_tokens)]
            starts = valid_starts[torch.randint(0, len(valid_starts), (batch_size,), generator=generator)]
        window = starts[:, None] + torch.arange(context_length + 1)
        return self.train_tokens[window], self.train_answer_flags[window]

    def __repr__(self):
        unit = "lines" if self.document_separator == "\n" else "documents"
        parts = [f"{len(self.train_lines)} training {unit}", f"{len(self.train_tokens)} tokens",
                 f"vocab size {len(self.vocab)}"]
        if self.test_sets:
            parts.append(f"test lengths {list(self.test_sets)}")
        if self.valid_lines:
            parts.append(f"{len(self.valid_lines)} valid {unit}")
        if self.test_lines:
            parts.append(f"{len(self.test_lines)} test {unit}")
        return f"Corpus('{self.name}': {', '.join(parts)})"
