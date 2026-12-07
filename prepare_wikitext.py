"""
Download WikiText and write it as a corpus folder (train.txt, valid.txt, test.txt).
Needs `pip install datasets` (only for this script).
Set the variables below and run:  python prepare_wikitext.py

The default "wikitext-2-v1" is the classic word-level benchmark: already tokenized (words and
punctuation separated by spaces), rare words replaced by <unk>, vocabulary of about 33k words.
Our whitespace tokenizer therefore uses exactly the standard WikiText vocabulary, and the
perplexities are word-level perplexities. Use "wikitext-103-v1" for the 100M-token version.

One line = one article (default) or one paragraph. This matters for document masking
(ATTEND_ACROSS_LINES = False), which only lets tokens attend within their own line: with one
article per line, a token sees the earlier paragraphs of its article, but never another article.
Articles are much longer than a training window, so train with WINDOW_START = "any" (otherwise
every window would start at the beginning of an article).
"""

import os

from datasets import load_dataset

# ------------------------------------------------------------------ settings
VERSION = "wikitext-2-v1"     # or "wikitext-103-v1"
OUT_DIR = "data/wikitext2"    # then use CORPUS = "wikitext2" in experiment.py
ONE_ARTICLE_PER_LINE = True   # False: one paragraph per line


def is_article_title(line):
    """WikiText starts every article with a title line "= Title =" (sections are "= = Section = =")."""
    return line.startswith("= ") and line.endswith(" =") and not line.startswith("= =")


def to_lines(texts, one_article_per_line):
    """WikiText's raw lines (paragraphs, headings, empty lines) -> the lines of our corpus file."""
    paragraphs = [text.strip() for text in texts if text.strip()]
    if not one_article_per_line:
        return paragraphs
    articles = []
    for paragraph in paragraphs:
        if is_article_title(paragraph) or not articles:
            articles.append(paragraph)              # a new article starts with its title
        else:
            articles[-1] += " " + paragraph         # headings and paragraphs join the current article
    return articles


# ------------------------------------------------------------------ download and write
if __name__ == "__main__":
    dataset = load_dataset("Salesforce/wikitext", VERSION)
    os.makedirs(OUT_DIR, exist_ok=True)
    for split, filename in [("train", "train.txt"), ("validation", "valid.txt"), ("test", "test.txt")]:
        lines = to_lines(dataset[split]["text"], ONE_ARTICLE_PER_LINE)
        with open(os.path.join(OUT_DIR, filename), "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {OUT_DIR}/{filename}: {len(lines)} lines, {sum(len(l.split()) for l in lines)} tokens")
