<p align="center">
  <img src="docs/assets/logo.svg" width="128" height="128" alt="tiny-reranker logo">
</p>
<p align="center"><b>tiny-reranker</b> · Text, image and sound rerankers, from scratch</p>

# tiny-reranker

Small cross-encoder rerankers for **text**, **image** and **audio**, trained from scratch in PyTorch on top of
[tiny-bert](https://github.com/benisalla/tiny-bert). They reorder the top-k of a first stage (BM25 or
[tiny-embedder](https://github.com/benisalla/tiny-embedder)). Website: `docs/index.html`.

| | Reads, in one sequence | Trained on (hard negatives) |
|---|---|---|
| Text | `[CLS] query [SEP] passage [SEP]` | MS MARCO 40%, Natural Questions 20%, GooAQ 20%, SQuAD 20% (BM25 negatives) |
| Image | `[CLS] 64 picture patches  caption [SEP]` | Flickr30k + COCO (tiny-embedder's nearest wrong pictures) |
| Audio | `[CLS] 124 log-mel patches  caption [SEP]` | Clotho, AudioCaps, MACS, WavText5K, MusicCaps, Song Describer (tiny-embedder's nearest wrong sounds) |

All three: tiny-bert's 6 x 256 encoder and byte-level BPE, a Linear score on `[CLS]`, listwise softmax loss over
1 positive + 7 hard negatives.

## Results

Measured on 2026-11-27 (Apple M5).

> **These rerankers do not work yet.** The text reranker (random init, 10,000 steps) ranks far worse than the first
> stage it reranks. The image and audio rerankers keep their step-0 checkpoint (training only lowered validation
> scores), so they rank about the same as tiny-embedder alone. Use the first stage without them.

**SQuAD dev** (1000 queries, 2,067 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.826 | 0.854 | 0.761 | 0.909 |
| + tiny-reranker text | 0.037 (-0.789) | 0.058 (-0.796) | 0.014 (-0.747) | 0.050 (-0.859) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.909 (+0.083) | 0.925 (+0.071) | 0.866 (+0.105) | 0.960 (+0.051) |
| tiny-embedder (bi-encoder) alone | 0.418 | 0.474 | 0.312 | 0.554 |
| + tiny-reranker text | 0.028 (-0.390) | 0.044 (-0.430) | 0.009 (-0.303) | 0.044 (-0.510) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.833 (+0.415) | 0.847 (+0.373) | 0.796 (+0.484) | 0.878 (+0.324) |

**MS MARCO dev (v1.1 subset)** (1000 queries, 81,039 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.383 | 0.466 | 0.205 | 0.582 |
| + tiny-reranker text | 0.076 (-0.307) | 0.101 (-0.364) | 0.033 (-0.172) | 0.119 (-0.463) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.605 (+0.223) | 0.673 (+0.207) | 0.416 (+0.211) | 0.818 (+0.236) |
| tiny-embedder (bi-encoder) alone | 0.242 | 0.295 | 0.132 | 0.353 |
| + tiny-reranker text | 0.022 (-0.220) | 0.033 (-0.262) | 0.006 (-0.126) | 0.038 (-0.315) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.522 (+0.280) | 0.574 (+0.279) | 0.359 (+0.227) | 0.691 (+0.338) |

**BeIR SciFact** (300 queries, 5,183 passages, rerank top-100)

| | mrr@10 | ndcg@10 | R@1 | R@5 |
|---|---|---|---|---|
| BM25 alone | 0.630 | 0.661 | 0.527 | 0.713 |
| + tiny-reranker text | 0.014 (-0.616) | 0.021 (-0.640) | 0.001 (-0.526) | 0.026 (-0.686) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.640 (+0.010) | 0.664 (+0.003) | 0.531 (+0.004) | 0.738 (+0.025) |
| tiny-embedder (bi-encoder) alone | 0.235 | 0.253 | 0.167 | 0.296 |
| + tiny-reranker text | 0.008 (-0.227) | 0.012 (-0.242) | 0.003 (-0.163) | 0.006 (-0.290) |
| + MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 0.487 (+0.252) | 0.491 (+0.238) | 0.414 (+0.247) | 0.528 (+0.232) |

**Flickr30k test, caption -> picture** (5000 captions, 1000 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.104 | 0.283 | 0.390 |
| + tiny-reranker image on tiny-embedder | 0.104 (-0.000) | 0.283 (+0.000) | 0.390 (+0.001) |

**COCO test (Karpathy 5k), caption -> picture** (25010 captions, 5000 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.047 | 0.149 | 0.230 |
| + tiny-reranker image on tiny-embedder | 0.047 (+0.000) | 0.149 (-0.000) | 0.230 (+0.000) |

**Clotho test, caption -> sound** (5210 captions, 1045 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.051 | 0.188 | 0.288 |
| + tiny-reranker audio on tiny-embedder | 0.050 (-0.002) | 0.181 (-0.007) | 0.276 (-0.012) |

**AudioCaps test, caption -> sound** (957 captions, 957 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.115 | 0.350 | 0.488 |
| + tiny-reranker audio on tiny-embedder | 0.117 (+0.002) | 0.345 (-0.005) | 0.485 (-0.003) |

**MusicCaps held-out 15% (music), caption -> sound** (803 captions, 803 candidates, rerank tiny-embedder's top-50)

| | R@1 | R@5 | R@10 |
|---|---|---|---|
| tiny-embedder alone | 0.044 | 0.189 | 0.296 |
| + tiny-reranker audio on tiny-embedder | 0.041 (-0.002) | 0.189 (+0.000) | 0.303 (+0.006) |

| Latency per query | candidates | MPS | CPU | params |
|---|---|---|---|---|
| tiny-reranker text | 100 | 82 ms | 223 ms | 9.0M |
| MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO) | 100 | 185 ms | 438 ms | 22.7M |
| tiny-reranker image on tiny-embedder | 50 | 33 ms | 95 ms | 23.2M |
| tiny-reranker audio on tiny-embedder | 50 | 104 ms | 318 ms | 23.2M |

## Data

Counts measured on the prepared files (`python scripts/prepare_data.py --summary` -> `data/sources.json`, table
written by `scripts/plot_metrics.py`). The test column is never trained on.

<!-- DATA -->
<!-- /DATA -->

Text: a training query or positive that is in a test set, or anywhere in MS MARCO v1.1 validation or SQuAD dev
(tiny-embedder tests on other queries of them), is removed, and so is a test passage among the negatives
(`data/text/<source>/leak_filter.json`). Pictures and sounds are tiny-embedder's prepared files (the same splits),
read in place, never copied: `data/<modality>/<split>.npz` only holds the captions and a table of where each medium is.

## Quick start

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[data,bench,test]"        # pulls tiny-bert from GitHub
python scripts/prepare_data.py --modality text
python scripts/train.py --modality text --bert_ckpt ../tiny-bert/checkpoints/pretrain.pt
python scripts/evaluate_all.py --modalities text
bash scripts/benchmark.sh                     # everything: 6 models, benchmark, graphs (prints the estimated time)
QUICK=1 bash scripts/benchmark.sh             # CPU only, tiny models, 20 steps each, into /tmp: checks it all works
```

Image and audio read tiny-embedder's prepared data and use its models for hard negatives and test candidates
(`TINY_EMBEDDER=path/to/tiny-embedder`):

```bash
python scripts/prepare_data.py --modality image && python scripts/prepare_data.py --modality image --mine
python scripts/prepare_data.py --summary      # counts -> data/sources.json
python scripts/train.py --modality image --max_len 64 --learning_rate 2e-4
```

## API

```python
from tiny_reranker import TextReranker, ImageReranker, AudioReranker

r = TextReranker.load("checkpoints/text.pt")              # device="auto": mps / cuda / cpu
r.rerank("who wrote hamlet?", passages, top_k=5)            # [(index, score), ...] best first
r.score(queries, passages)                                  # (n,) numpy, one score per pair

ImageReranker.load("checkpoints/image.pt").rerank("a dog runs on the beach", images, top_k=5)   # paths / PIL / uint8
AudioReranker.load("checkpoints/audio.pt").rerank("rain on a tin roof", audios, top_k=5)        # paths / 16 kHz arrays
```

## Structure

```
tiny_reranker/
  config.py       ModelConfig, TrainConfig (every field is a --flag)
  model.py        TextCrossEncoder, MediaCrossEncoder (patch embedding + tiny-bert blocks), listwise_loss
  audio.py        waveform -> log-mel (same features as tiny-embedder)
  data.py         listwise batches, token caches, image crops
  training.py     training loop, validation MRR / recall
  checkpoint.py   init from tiny-bert (pre-trained or random), save / load
  reranker.py     TextReranker, ImageReranker, AudioReranker
  bm25.py         the BM25 first stage
  embedder.py     tiny-embedder as first stage
  metrics.py      MRR@10, nDCG@10, Recall@k
scripts/          prepare_data.py, train.py, evaluate_all.py, plot_metrics.py, sanity_check.py, benchmark.sh
tests/            score shapes, padding invariance, rerank permutation consistency, save / load, overfitting
docs/             index.html, assets/results.json, assets/plots/
```

## Tests

```bash
python -m pytest
```

## Trained models

`bash scripts/benchmark.sh` ends with `scripts/publish_models.py`: the finished checkpoints (weights only, with a
`manifest.json` of sha256 hashes) go to the family's model store, `~/.cache/tiny-models/tiny-reranker/` (or `$TINY_MODELS`),
where tiny-nn-search and tiny-rag load them. `RELEASE=1 bash scripts/benchmark.sh` (or
`python scripts/publish_models.py --release`) also uploads them to this repo's GitHub release `v0.1.0`.

On Hugging Face: [`liamsi/tiny-reranker-text`](https://huggingface.co/liamsi/tiny-reranker-text),
[`-image`](https://huggingface.co/liamsi/tiny-reranker-image), [`-audio`](https://huggingface.co/liamsi/tiny-reranker-audio)
(safetensors + model card, written by `python scripts/publish_hf.py`):

```python
from tiny_reranker import TextReranker
model = TextReranker.from_pretrained("liamsi/tiny-reranker-text")
```

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): bi-encoders, the first stage
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoders, the second stage
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
