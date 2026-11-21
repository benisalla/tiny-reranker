"""
Ranking metrics. `ranked` is a list (one per query) of candidate ids, best first; `relevant` a list of
{id: grade} dicts (grade > 0 means relevant).

    MRR@10      1 / rank of the first relevant candidate (0 if none in the top 10)
    nDCG@10     discounted gain of the top 10 against the best possible order
    Recall@k    share of the relevant candidates found in the top k (= hit@k when there is one)
"""
import math

import numpy as np


def mrr(ranked, relevant, k=10):
    out = []
    for r, rel in zip(ranked, relevant):
        out.append(next((1.0 / (i + 1) for i, d in enumerate(r[:k]) if rel.get(d, 0) > 0), 0.0))
    return float(np.mean(out))


def ndcg(ranked, relevant, k=10):
    out = []
    for r, rel in zip(ranked, relevant):
        dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(r[:k]))
        best = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(best))
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(out))


def recall(ranked, relevant, k):
    out = []
    for r, rel in zip(ranked, relevant):
        pos = {d for d, g in rel.items() if g > 0}
        out.append(len(pos & set(r[:k])) / max(len(pos), 1))
    return float(np.mean(out))


def text_metrics(ranked, relevant):
    return {"mrr@10": mrr(ranked, relevant), "ndcg@10": ndcg(ranked, relevant),
            "recall@1": recall(ranked, relevant, 1), "recall@5": recall(ranked, relevant, 5),
            "recall@100": recall(ranked, relevant, 100)}


def media_metrics(ranked, relevant):
    return {f"recall@{k}": recall(ranked, relevant, k) for k in (1, 5, 10)}
