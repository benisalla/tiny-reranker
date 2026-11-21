# tiny-reranker

Small cross-encoder rerankers for **text**, **image** and **audio**, trained from scratch in PyTorch on top of
[tiny-bert](https://github.com/benisalla/tiny-bert). They reorder the top-k of a first stage (BM25 or
[tiny-embedder](https://github.com/benisalla/tiny-embedder)). Website: `docs/index.html`.

| | Reads, in one sequence | Trained on (hard negatives) |
|---|---|---|
| Text | `[CLS] query [SEP] passage [SEP]` | MS MARCO (BM25 negatives) + SQuAD (BM25 negatives) |
| Image | `[CLS] 64 picture patches  caption [SEP]` | Flickr30k (tiny-embedder's nearest wrong pictures) |
| Audio | `[CLS] 124 log-mel patches  caption [SEP]` | Clotho v2 (tiny-embedder's nearest wrong sounds) |

All three: tiny-bert's 6 x 256 encoder and byte-level BPE, a Linear score on `[CLS]`, listwise softmax loss over
1 positive + 7 hard negatives.

## Results

<!-- RESULTS -->

## Quick start

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[data,bench,test]"        # pulls tiny-bert from GitHub
python scripts/prepare_data.py --modality text
python scripts/train.py --modality text --bert_ckpt ../tiny-bert/checkpoints/pretrain.pt
python scripts/evaluate_all.py --modalities text
bash scripts/benchmark.sh                     # everything: 6 models, benchmark, graphs
```

Image and audio read tiny-embedder's prepared data and use its models for hard negatives and test candidates
(`TINY_EMBEDDER=path/to/tiny-embedder`):

```bash
python scripts/prepare_data.py --modality image && python scripts/prepare_data.py --modality image --mine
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
scripts/          prepare_data.py, train.py, evaluate_all.py, plot_metrics.py, benchmark.sh
tests/            score shapes, padding invariance, rerank permutation consistency, save / load, overfitting
docs/             index.html, assets/results.json, assets/plots/
```

## Tests

```bash
python -m pytest
```

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): bi-encoders, the first stage
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoders, the second stage
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
