"""
BM25, the classic first stage: a sparse bag-of-words score, no training.

    bm25 = BM25(passages)
    top = bm25.search(queries, k=100)        # (q, k) passage indices, best first

    score(q, d) = sum over words w of q:  idf(w) * tf(w, d) * (k1 + 1) / (tf(w, d) + k1 * (1 - b + b * |d| / avgdl))
"""
import re
from collections import Counter

import numpy as np
from scipy import sparse

STOP = set("""a an and are as at be but by for from has have he her his i if in into is it its of on or our she so
that the their them then there these they this to was we were what when where which who why will with you your""".split())
WORD = re.compile(r"\w+")


def words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


class BM25:
    def __init__(self, passages, k1=0.9, b=0.4):
        self.vocab = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(passages), dtype=np.float32)
        for i, p in enumerate(passages):
            counts = Counter(words(p))
            lengths[i] = sum(counts.values())
            for w, c in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(w, len(self.vocab)))
                vals.append(c)
        tf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(passages), len(self.vocab)))
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        n = len(passages)
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-6))  # (n,)
        tf = tf.tocoo()
        w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # (V, n)

    def query_matrix(self, queries):
        rows, cols = [], []
        for i, q in enumerate(queries):
            for w in set(words(q)):
                if w in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[w])
        return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(queries), len(self.vocab)))

    def search(self, queries, k=100, chunk=256):
        """-> (indices (q, k) best first, scores (q, k))."""
        k = min(k, self.W.shape[1])
        out_i, out_s = [], []
        for i in range(0, len(queries), chunk):
            S = (self.query_matrix(queries[i:i + chunk]) @ self.W).toarray()  # (c, n)
            top = np.argpartition(-S, k - 1, axis=1)[:, :k]
            s = np.take_along_axis(S, top, 1)
            order = np.argsort(-s, axis=1)
            out_i.append(np.take_along_axis(top, order, 1))
            out_s.append(np.take_along_axis(s, order, 1))
        return np.concatenate(out_i), np.concatenate(out_s)
