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

**Pending training.** Everything is built and tested; the full runs are one command (`bash scripts/benchmark.sh`)
and have not been launched yet. The benchmark it will measure:

- text: rerank the BM25 top-100 (and tiny-embedder's top-100) on SQuAD dev (1,000 questions, 2,067 paragraphs),
  MS MARCO v1.1 dev (1,000 queries, 81,039 passages) and BeIR SciFact (300 claims, 5,183 abstracts):
  MRR@10, nDCG@10, R@1, R@5 before vs after, against the same model with random init and the public
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (a much bigger pre-trained reference)
- image / audio: rerank tiny-embedder's top-50 on Flickr30k test and COCO Karpathy 5k test (pictures), Clotho test,
  AudioCaps test and the MusicCaps held-out 15% (sounds, music): R@1, R@5, R@10
- latency per query on MPS and CPU

Measured so far: the first stage alone (BM25, `data/text/eval`)

| BM25 top-100 | MRR@10 | nDCG@10 | R@1 | R@5 | R@100 |
|---|---|---|---|---|---|
| SQuAD dev | 0.826 | 0.854 | 0.761 | 0.909 | 0.987 |
| MS MARCO dev (v1.1 subset) | 0.383 | 0.466 | 0.205 | 0.582 | 0.917 |
| SciFact | 0.630 | 0.661 | 0.527 | 0.713 | 0.886 |

Sanity check (`python scripts/sanity_check.py`, CPU, ~10 s, not a benchmark): a tiny 2 x 32 model per modality
overfits one batch of 4 queries x 8 candidates; positive ranked first before -> after (chance 0.125):
text 0.25 -> 1.00, image 0.00 -> 1.00, audio 0.25 -> 1.00.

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

On Hugging Face: [`benisalla/tiny-reranker-text`](https://huggingface.co/benisalla/tiny-reranker-text),
[`-image`](https://huggingface.co/benisalla/tiny-reranker-image), [`-audio`](https://huggingface.co/benisalla/tiny-reranker-audio)
(safetensors + model card, written by `python scripts/publish_hf.py`):

```python
from tiny_reranker import TextReranker
model = TextReranker.from_pretrained("benisalla/tiny-reranker-text")
```

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): bi-encoders, the first stage
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoders, the second stage
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
