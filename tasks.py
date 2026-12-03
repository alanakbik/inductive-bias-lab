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
3. run `python tasks.py --task my_task`

Usage
-----
    python tasks.py --task recall           # writes data/recall/train.txt, test_len*.txt
    python tasks.py --task all
"""

import argparse
import os
import random
import string

LETTERS = list(string.ascii_lowercase)  # 26 tokens: a ... z


def associative_recall(rng, length):
    """`length` key-value pairs, then a query key; the answer is its value.
    "a 4 k 7 q 1 ? k =" -> "7"
    Attention can look the key up directly; a recurrent model has to store
    every pair in its fixed-size state."""
    keys = rng.sample(LETTERS, length)  # distinct keys (so length <= 26)
    values = [str(rng.randint(0, 9)) for _ in keys]
    query = rng.choice(keys)
    pairs = " ".join(f"{k} {v}" for k, v in zip(keys, values))
    prompt = f"{pairs} ? {query} ="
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
    "recall": (associative_recall, range(1, 17), [4, 8, 16, 24]),
    "copy":   (copy_sequence,      range(1, 21), [5, 10, 20, 30, 40]),
    "parity": (parity,             range(1, 21), [5, 10, 20, 40, 80]),
    "modsum": (modular_sum,        range(1, 21), [5, 10, 20, 40, 80]),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help=f"one of {list(TASKS)} or 'all'")
    parser.add_argument("--out_dir", default="data")
    parser.add_argument("--num_train", type=int, default=50_000, help="number of training lines")
    parser.add_argument("--num_test", type=int, default=500, help="number of test lines per test length")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    task_names = list(TASKS) if args.task == "all" else [args.task]
    for name in task_names:
        task_fn, train_lengths, test_lengths = TASKS[name]
        rng = random.Random(args.seed)
        task_dir = os.path.join(args.out_dir, name)
        os.makedirs(task_dir, exist_ok=True)

        # training data: one example per line, prompt and answer together
        with open(os.path.join(task_dir, "train.txt"), "w") as f:
            for _ in range(args.num_train):
                prompt, answer = task_fn(rng, rng.choice(train_lengths))
                f.write(f"{prompt} {answer}\n")

        # test data: one file per length, same line format
        for length in test_lengths:
            with open(os.path.join(task_dir, f"test_len{length}.txt"), "w") as f:
                for _ in range(args.num_test):
                    prompt, answer = task_fn(rng, length)
                    f.write(f"{prompt} {answer}\n")

        print(f"wrote {task_dir}/train.txt ({args.num_train} lines) "
              f"and test files for lengths {test_lengths}")
