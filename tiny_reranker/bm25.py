"""
BM25, the classic first stage: a sparse bag-of-words score, no training.
The family's one BM25 lives in tiny-nn-search (tiny_nn_search.BM25Index); this is the setting used here.

    bm25 = BM25(passages)
    top, scores = bm25.search(queries, k=100)    # (q, k) passage indices best first, and their scores

    k1 = 0.9, b = 0.4 (Anserini's defaults), words = lowercase runs of letters/digits minus stopwords,
    a word repeated in the query counts once.
"""
import re

import numpy as np

from tiny_nn_search import BM25Index

STOP = set("""a an and are as at be but by for from has have he her his i if in into is it its of on or our she so
that the their them then there these they this to was we were what when where which who why will with you your""".split())
WORD = re.compile(r"\w+")


def words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def query_text(query):
    """Each query word once (BM25Index would count a repeated word twice)."""
    return " ".join(dict.fromkeys(words(query)))


def fill_missing(ids, scores, n):
    """BM25Index marks "fewer than k documents share a word with the query" with id -1: pad those slots with
    the other documents (score 0), as a full ranking would, so every id is a real document."""
    ids, scores = ids.copy(), scores.copy()
    for r in np.where((ids < 0).any(1))[0]:
        miss = ids[r] < 0
        seen = set(ids[r][~miss].tolist())
        ids[r][miss] = [i for i in range(n) if i not in seen][:miss.sum()]
        scores[r][miss] = 0.0
    return ids, scores


class BM25:
    def __init__(self, passages, k1=0.9, b=0.4):
        self.index = BM25Index(k1=k1, b=b, tokenize=words)
        self.index.add(list(passages))

    def search(self, queries, k=100):
        """-> (indices (q, k) best first, scores (q, k))."""
        scores, ids = self.index.search([query_text(q) for q in queries], min(k, len(self.index)))
        return fill_missing(ids, scores, len(self.index))
