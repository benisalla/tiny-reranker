**SQuAD dev** (1000 queries, 2,067 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.826 | 0.854 | 0.761 | 0.909 |
| + tiny-reranker · random init | 0.037 (-0.789) | 0.058 (-0.796) | 0.014 (-0.747) | 0.050 (-0.859) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.909 (+0.083) | 0.925 (+0.071) | 0.866 (+0.105) | 0.960 (+0.051) |
| tiny-embedder (bi-encoder) alone | 0.418 | 0.474 | 0.312 | 0.554 |
| + tiny-reranker · random init | 0.028 (-0.390) | 0.044 (-0.430) | 0.009 (-0.303) | 0.044 (-0.510) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.833 (+0.415) | 0.847 (+0.373) | 0.796 (+0.484) | 0.878 (+0.324) |

**MS MARCO dev (v1.1 subset)** (1000 queries, 81,039 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.383 | 0.466 | 0.205 | 0.582 |
| + tiny-reranker · random init | 0.076 (-0.307) | 0.101 (-0.364) | 0.033 (-0.172) | 0.119 (-0.463) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.605 (+0.223) | 0.673 (+0.207) | 0.416 (+0.211) | 0.818 (+0.236) |
| tiny-embedder (bi-encoder) alone | 0.242 | 0.295 | 0.132 | 0.353 |
| + tiny-reranker · random init | 0.022 (-0.220) | 0.033 (-0.262) | 0.006 (-0.126) | 0.038 (-0.315) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.522 (+0.280) | 0.574 (+0.279) | 0.359 (+0.227) | 0.691 (+0.338) |

**BeIR SciFact** (300 queries, 5,183 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.630 | 0.661 | 0.527 | 0.713 |
| + tiny-reranker · random init | 0.014 (-0.616) | 0.021 (-0.640) | 0.001 (-0.526) | 0.026 (-0.686) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.640 (+0.010) | 0.664 (+0.003) | 0.531 (+0.004) | 0.738 (+0.025) |
| tiny-embedder (bi-encoder) alone | 0.235 | 0.253 | 0.167 | 0.296 |
| + tiny-reranker · random init | 0.008 (-0.227) | 0.012 (-0.242) | 0.003 (-0.163) | 0.006 (-0.290) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.487 (+0.252) | 0.491 (+0.238) | 0.414 (+0.247) | 0.528 (+0.232) |

**Flickr30k test, caption -> picture** (5000 captions, 1000 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.104 | 0.283 | 0.390 |
| + tiny-reranker image · on tiny-embedder | 0.104 (-0.000) | 0.283 (+0.000) | 0.390 (+0.001) |

**COCO test (Karpathy 5k), caption -> picture** (25010 captions, 5000 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.047 | 0.149 | 0.230 |
| + tiny-reranker image · on tiny-embedder | 0.047 (+0.000) | 0.149 (-0.000) | 0.230 (+0.000) |

**Clotho test, caption -> sound** (5210 captions, 1045 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.051 | 0.188 | 0.288 |
| + tiny-reranker audio · on tiny-embedder | 0.050 (-0.002) | 0.181 (-0.007) | 0.276 (-0.012) |

**AudioCaps test, caption -> sound** (957 captions, 957 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.115 | 0.350 | 0.488 |
| + tiny-reranker audio · on tiny-embedder | 0.117 (+0.002) | 0.345 (-0.005) | 0.485 (-0.003) |

**MusicCaps held-out 15% (music), caption -> sound** (803 captions, 803 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.044 | 0.189 | 0.296 |
| + tiny-reranker audio · on tiny-embedder | 0.041 (-0.002) | 0.189 (+0.000) | 0.303 (+0.006) |

| Latency per query | candidates | MPS | CPU | params |
|---|---|---|---|---|
| tiny-reranker · random init | 100 | 82 ms | 223 ms | 9.0M |
| MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 100 | 185 ms | 438 ms | 22.7M |
| tiny-reranker image · on tiny-embedder | 50 | 33 ms | 95 ms | 23.2M |
| tiny-reranker audio · on tiny-embedder | 50 | 104 ms | 318 ms | 23.2M |
