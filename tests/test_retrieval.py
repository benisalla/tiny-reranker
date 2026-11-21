import numpy as np

from tiny_reranker.bm25 import BM25
from tiny_reranker.metrics import media_metrics, mrr, ndcg, recall, text_metrics


def test_bm25_finds_the_matching_passage():
    docs = ["the cat sat on the mat", "paris is the capital of france", "shakespeare wrote hamlet", "dogs bark loudly"]
    top, scores = BM25(docs).search(["who wrote hamlet", "capital city of france"], k=3)
    assert top.shape == (2, 3) and top[0, 0] == 2 and top[1, 0] == 1
    assert (np.diff(scores, axis=1) <= 0).all()


def test_metrics():
    ranked = [[3, 1, 2], [0, 1, 2]]
    rel = [{1: 1}, {5: 1}]
    assert mrr(ranked, rel) == 0.25  # (1/2 + 0) / 2
    assert recall(ranked, rel, 1) == 0.0 and recall(ranked, rel, 2) == 0.5
    assert ndcg([[1, 0]], [{1: 1}]) == 1.0 and 0 < ndcg([[0, 1]], [{1: 1}]) < 1
    assert set(text_metrics(ranked, rel)) == {"mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@100"}
    assert media_metrics(ranked, rel)["recall@10"] == 0.5
