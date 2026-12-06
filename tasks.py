"""
Synthetic tasks for probing the inductive biases of sequence models.

Every task is a plain Python function

    task_fn(rng, length) -> (prompt, answer)

that returns two strings of whitespace-separated tokens. The prompt always ends
with the delimiter "=", and the answer is what has to come after it. A line in a
data file is simply

    <prompt> <answer>          e.g.   "a 4 k 7 q 1 ? k = 7"

so the language model sees the delimiter during training and learns that the
answer follows it. Nothing else marks the task structure.

`length` is the difficulty knob of the task (number of key-value pairs, number
of bits, ...). We train on short lengths and test on longer ones as well, which
is where inductive biases show most clearly.

Adding a task
-------------
1. write a function `my_task(rng, length) -> (prompt, answer)`
2. add an entry to the TASKS dict at the bottom of the file
3. run `python tasks.py` (or just start an experiment: missing data is generated)

Usage
-----
    python tasks.py      # writes data/<task>/train.txt, valid.txt and test_len*.txt for all tasks
"""

import os
import random
import string

LETTERS = list(string.ascii_lowercase)  # 26 tokens: a ... z


def associative_recall(rng, length, num_values=10):
    """`length` key-value pairs, then a query key; the answer is its value.
    "a 4 k 7 q 1 ? k =" -> "7"
    Attention can look the key up directly; a recurrent model has to store
    every pair in its fixed-size state.
    Values are the numbers 0 .. num_values-1 (each number is one token)."""
    keys = rng.sample(LETTERS, length)  # distinct keys (so length <= 26)
    values = [str(rng.randint(0, num_values - 1)) for _ in keys]
    query = rng.choice(keys)
    pairs = " ".join(f"{k} {v}" for k, v in zip(keys, values))
    prompt = f"{pairs} ? {query} ="
    answer = values[keys.index(query)]
    return prompt, answer


def associative_recall_100(rng, length):
    """Associative recall with 100 possible values instead of 10.
    "a 47 k 3 q 91 ? k =" -> "3"
    With only 10 values, many values occur several times in a line, so the shortcut
    "answer with the most frequent value of the line" is often right (e.g. 24% with
    16 pairs) and models can stay on that plateau for a long time. With 100 values the
    shortcut is worth much less (11% with 16 pairs)."""
    return associative_recall(rng, length, num_values=100)


def associative_recall_value_first(rng, length):
    """Like associative_recall, but each value comes BEFORE its key.
    "4 a 7 k 1 q ? k =" -> "7"
    In the usual order ("a 4 k 7 ..."), a causal model cannot store the value in the key
    token (the value comes later). It has to store "my key is k" in the value token and
    then match the query against that composed feature: the induction-head circuit.
    With the value first, the key token can store the value that precedes it, and the
    query only has to find the identical key token -- the simple route that the
    bidirectional model can take in either order."""
    keys = rng.sample(LETTERS, length)  # distinct keys (so length <= 26)
    values = [str(rng.randint(0, 9)) for _ in keys]
    query = rng.choice(keys)
    pairs = " ".join(f"{v} {k}" for k, v in zip(keys, values))
    prompt = f"{pairs} ? {query} ="
    answer = values[keys.index(query)]
    return prompt, answer


def associative_recall_filler(rng, length, max_filler=4):
    """Like associative_recall, but 1 to max_filler random letters follow the query key.
    "a 4 k 7 q 1 ? k x b =" -> "7"        (the query is the letter right after "?")
    In plain recall the query key is always the LAST letter of the prompt, so a bidirectional
    model can find it by position alone ("the letter farthest to my right"), a rule that breaks
    on lines longer than in training. Here the last letter is filler, so the query has to be
    found by content: first mark the letter right after "?" (a step at distance 1), then look
    for the marked letter. Causal models need the extra step too ("=" no longer has the query
    directly to its left), so both models need at least one layer more than for plain recall.
    Filler letters are never the query key itself."""
    keys = rng.sample(LETTERS, length)  # distinct keys (so length <= 26)
    values = [str(rng.randint(0, 9)) for _ in keys]
    query = rng.choice(keys)
    filler = [rng.choice([l for l in LETTERS if l != query]) for _ in range(rng.randint(1, max_filler))]
    pairs = " ".join(f"{k} {v}" for k, v in zip(keys, values))
    prompt = f"{pairs} ? {query} {' '.join(filler)} ="
    answer = values[keys.index(query)]
    return prompt, answer


def copy_sequence(rng, length):
    """Repeat a random string of `length` letters.
    "c a t =" -> "c a t"
    Easy for attention (induction heads), needs `length` tokens of memory
    for a recurrent model."""
    seq = [rng.choice(LETTERS) for _ in range(length)]
    return " ".join(seq) + " =", " ".join(seq)


def parity(rng, length):
    """Parity of a bit string.
    "1 0 1 1 =" -> "1"
    A 2-state automaton (trivial for an RNN); notoriously hard for
    softmax attention, especially on lengths not seen in training."""
    bits = [rng.randint(0, 1) for _ in range(length)]
    return " ".join(map(str, bits)) + " =", str(sum(bits) % 2)


def modular_sum(rng, length, p=5):
    """Sum of `length` digits modulo p.
    "3 1 4 =" -> "3"      (3 + 1 + 4 = 8, 8 mod 5 = 3)
    Like parity, but with p states instead of 2."""
    digits = [rng.randint(0, p - 1) for _ in range(length)]
    return " ".join(map(str, digits)) + " =", str(sum(digits) % p)


# name -> (function, lengths used for training, lengths used for testing)
# Training lines use a length drawn uniformly from train_lengths.
# One test file is written per test length (test_len8.txt, test_len16.txt, ...).
TASKS = {
    "recall":    (associative_recall,             range(1, 17), [4, 8, 16, 24]),
    "recall100": (associative_recall_100,         range(1, 17), [4, 8, 16, 24]),
    "recall_vk": (associative_recall_value_first, range(1, 17), [4, 8, 16, 24]),
    "recall_filler": (associative_recall_filler,  range(1, 17), [4, 8, 16, 24]),
    "copy":      (copy_sequence,                  range(1, 21), [5, 10, 20, 30, 40]),
    "parity":    (parity,                         range(1, 21), [5, 10, 20, 40, 80]),
    "modsum":    (modular_sum,                    range(1, 21), [5, 10, 20, 40, 80]),
}


def write_task_data(task_name, out_dir="data", num_train=1_000_000, num_valid=2_000, num_test=500, seed=0):
    """
    Write data/<task>/train.txt, valid.txt and one test_len<L>.txt per test length.

    train.txt is large on purpose: a run sees millions of examples, and with a small training set
    every example would be repeated many times, so a model could MEMORISE the answers instead of
    learning the task (training loss near zero, test accuracy at chance).
    valid.txt contains new examples from the same distribution as train.txt: the gap between the
    loss on training examples and on valid.txt shows whether a model memorises.
    """
    task_fn, train_lengths, test_lengths = TASKS[task_name]
    rng = random.Random(seed)
    task_dir = os.path.join(out_dir, task_name)
    os.makedirs(task_dir, exist_ok=True)

    # training data: one example per line, prompt and answer together
    with open(os.path.join(task_dir, "train.txt"), "w") as f:
        for _ in range(num_train):
            prompt, answer = task_fn(rng, rng.choice(train_lengths))
            f.write(f"{prompt} {answer}\n")

    # validation data: new examples, same length distribution as the training data
    with open(os.path.join(task_dir, "valid.txt"), "w") as f:
        for _ in range(num_valid):
            prompt, answer = task_fn(rng, rng.choice(train_lengths))
            f.write(f"{prompt} {answer}\n")

    # test data: one file per length, same line format
    for length in test_lengths:
        with open(os.path.join(task_dir, f"test_len{length}.txt"), "w") as f:
            for _ in range(num_test):
                prompt, answer = task_fn(rng, length)
                f.write(f"{prompt} {answer}\n")

    print(f"wrote {task_dir}/train.txt ({num_train} lines), valid.txt ({num_valid} lines) "
          f"and test files for lengths {test_lengths}")


if __name__ == "__main__":
    # ------------------------------------------------------------ settings
    TASK_NAMES = list(TASKS)  # or e.g. ["recall"]
    OUT_DIR = "data"
    NUM_TRAIN = 1_000_000     # training lines per task (large, so that examples are rarely repeated)
    NUM_VALID = 2_000         # held-out lines from the training distribution (to detect memorisation)
    NUM_TEST = 500            # test lines per test length
    SEED = 0

    for name in TASK_NAMES:
        write_task_data(name, OUT_DIR, NUM_TRAIN, NUM_VALID, NUM_TEST, SEED)
