"""
Download WikiText and write it as a corpus folder (train.txt, valid.txt, test.txt).
Needs `pip install datasets` (only for this script).
Set the variables below and run:  python prepare_wikitext.py

The default "wikitext-2-v1" is the classic word-level benchmark: already tokenized (words and
punctuation separated by spaces), rare words replaced by <unk>, vocabulary of about 33k words.
Our whitespace tokenizer therefore uses exactly the standard WikiText vocabulary, and the
perplexities are word-level perplexities. Use "wikitext-103-v1" for the 100M-token version.
"""

import os

from datasets import load_dataset

# ------------------------------------------------------------------ settings
VERSION = "wikitext-2-v1"     # or "wikitext-103-v1"
OUT_DIR = "data/wikitext2"    # then use CORPUS = "wikitext2" in experiment.py

# ------------------------------------------------------------------ download and write
dataset = load_dataset("Salesforce/wikitext", VERSION)
os.makedirs(OUT_DIR, exist_ok=True)
for split, filename in [("train", "train.txt"), ("validation", "valid.txt"), ("test", "test.txt")]:
    lines = [line.strip() for line in dataset[split]["text"] if line.strip()]  # one paragraph per line
    with open(os.path.join(OUT_DIR, filename), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT_DIR}/{filename}: {len(lines)} lines, {sum(len(l.split()) for l in lines)} tokens")
