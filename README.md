<p align="center">
  <img src="docs/assets/logo.svg" width="112" height="112" alt="tiny-reranker logo">
</p>
<h1 align="center">tiny-reranker</h1>
<p align="center"><b>A second look at search results: text, picture and sound rerankers.</b><br>
Three small cross-encoders built from scratch in PyTorch and trained on one Mac.</p>

> **These models are not good yet.** The text reranker ranks far worse than the first search it reorders. The picture
> and sound rerankers ship their step-0 checkpoint (training only lowered validation scores) and do not improve on
> tiny-embedder. Use the first search without them.

## How it works

1. **A fast first search** (BM25 keywords, or [tiny-embedder](https://github.com/benisalla/tiny-embedder)) picks candidates.
2. **The reranker reads the query and one candidate together**, in a single sequence, and gives the pair a score.
3. **The candidates are sorted by that score.** A good reranker moves the right answer up.

| Model | Starts from | Parameters | Hugging Face |
|---|---|---:|---|
| text | random weights | 9.0M | [`tiny-reranker-text`](https://huggingface.co/liamsi/tiny-reranker-text) |
| image | tiny-embedder (14M of the weights frozen) | 23.2M | [`tiny-reranker-image`](https://huggingface.co/liamsi/tiny-reranker-image) |
| audio | tiny-embedder (14M of the weights frozen) | 23.2M | [`tiny-reranker-audio`](https://huggingface.co/liamsi/tiny-reranker-audio) |

### 👉 [See it work: examples you can look at and listen to](https://benisalla.github.io/tiny-reranker/)

Architecture, training and latency: [details page](https://benisalla.github.io/tiny-reranker/details.html).

## Use it

**Access:** the packages depend on [tiny-bert](https://github.com/benisalla/tiny-bert) and [tiny-nn-search](https://github.com/benisalla/tiny-nn-search), which are public. The trained weights are on Hugging Face and private for now, so downloading them needs access.

```python
from tiny_reranker import TextReranker, ImageReranker, AudioReranker

r = TextReranker.load("checkpoints/text.pt")              # device="auto": mps / cuda / cpu
r.rerank("who wrote hamlet?", passages, top_k=5)            # [(index, score), ...] best first
r.score(queries, passages)                                  # (n,) numpy, one score per pair

ImageReranker.load("checkpoints/image.pt").rerank("a dog runs on the beach", images, top_k=5)   # paths / PIL / uint8
AudioReranker.load("checkpoints/audio.pt").rerank("rain on a tin roof", audios, top_k=5)        # paths / 16 kHz arrays
```

From Hugging Face (private for now: run `hf auth login` with an account that has access):

```python
from tiny_reranker import TextReranker
model = TextReranker.from_pretrained("liamsi/tiny-reranker-text")
```

## Examples

Real orderings by the shipped models on test data they never saw. Examples are the next items of a seeded random draw
where the first search had the right answer in its top 5; nothing else is filtered. Three examples can look better or
worse than the average, so read the count tables too. Regenerate with `python scripts/export_showcase.py`.

<!-- EXAMPLES -->
### Text

> This reranker does not work yet: it usually pushes the right answer down. Use the first search without it.

| Query | Right answer's rank, first search | after the reranker | Reranker's first pick |
|---|---:|---:|---|
| What soap operas did ABC cancel in 2011? | 2 | 1 | ✅ On April 14, 2011, ABC canceled the long-running soap operas All My Children and One Life to Live… |
| can you have a underscore in an email domain address name | 5 | 3 | ❌ about is an example of such a custom domain name. The domain owner can then set up sub-level… |
| PDPN promotes efficient motility along stromal surfaces by activating the C-type lectin receptor to rearrange the actin cytoskeleton in dendritic cells. | 1 | 5 | ❌ Persistence of HIV-1 Receptor-Positive Cells after HSV-2 Reactivation: A Potential Mechanism for… |

**What happens to the right answer**

300 test queries where the right answer is in the top 10 of BM25 (keyword search); the reranker reorders those 10.

| Outcome | Share of queries |
|---|---|
| Moved up | 15.7% |
| Stayed | 11.0% |
| Moved down | 73.3% |
| Right answer first, before | 60.0% |
| **Right answer first, after** | **12.3%** |

**Whole test sets**

The reranker reorders BM25's top 100.

| Test set | Order | Right first | Right in top 5 | MRR@10 |
|---|---|---|---|---|
| SQuAD dev | BM25 alone | 76.1% | 90.9% | 82.6% |
| **SQuAD dev** | **BM25 + tiny-reranker** | **1.4%** | **5.0%** | **3.7%** |
| SQuAD dev | BM25 + MiniLM-L6 (public, larger) | 86.6% | 96.0% | 90.9% |
| MS MARCO dev | BM25 alone | 20.5% | 58.2% | 38.3% |
| **MS MARCO dev** | **BM25 + tiny-reranker** | **3.2%** | **11.9%** | **7.6%** |
| MS MARCO dev | BM25 + MiniLM-L6 (public, larger) | 41.6% | 81.8% | 60.5% |
| SciFact | BM25 alone | 52.8% | 71.3% | 63.0% |
| **SciFact** | **BM25 + tiny-reranker** | **0.1%** | **2.6%** | **1.4%** |
| SciFact | BM25 + MiniLM-L6 (public, larger) | 53.1% | 73.8% | 64.0% |

### Pictures

> Training only made this one worse, so the published file is the untrained starting point. It keeps tiny-embedder's order almost unchanged and adds nothing yet.

The green frame is the right photo.

<img src="docs/assets/readme/image_rerank.jpg" alt="photos before and after reranking" width="760">

**What happens to the right answer**

500 test queries where the right answer is in the top 10 of tiny-embedder; the reranker reorders those 10.

| Outcome | Share of queries |
|---|---|
| Moved up | 4.8% |
| Stayed | 90.4% |
| Moved down | 4.8% |
| Right answer first, before | 26.4% |
| **Right answer first, after** | **26.0%** |

**Whole test sets**

The reranker reorders tiny-embedder's top 50.

| Test set | Order | Right first | Right in top 5 | top 10 |
|---|---|---|---|---|
| Flickr30k | tiny-embedder alone | 10.4% | 28.3% | 39.0% |
| **Flickr30k** | **+ tiny-reranker** | **10.4%** | **28.3%** | **39.0%** |
| COCO | tiny-embedder alone | 4.7% | 14.9% | 23.0% |
| **COCO** | **+ tiny-reranker** | **4.7%** | **14.9%** | **23.0%** |

### Sounds

> Training only made this one worse, so the published file is the untrained starting point. It stays close to tiny-embedder's order and does not improve it overall.

| Query | Right answer's rank, first search | after the reranker | Reranker's first pick |
|---|---:|---:|---|
| A stick is repeatedly hitting a hard object, occasionally knocking down other objects when it hits | 4 | 5 | ❌ [listen](docs/assets/showcase/clotho_761.mp3) |
| Two vehicles drive by and a person is talking while birds chirp in the background | 3 | 4 | ❌ [listen](docs/assets/showcase/clotho_780.mp3) |
| Someone takes a sip then a bigger sip of a drink before sitting the cup on a surface | 3 | 4 | ❌ [listen](docs/assets/showcase/clotho_758.mp3) |

**What happens to the right answer**

500 test queries where the right answer is in the top 10 of tiny-embedder; the reranker reorders those 10.

| Outcome | Share of queries |
|---|---|
| Moved up | 36.2% |
| Stayed | 23.2% |
| Moved down | 40.6% |
| Right answer first, before | 18.0% |
| **Right answer first, after** | **19.2%** |

**Whole test sets**

The reranker reorders tiny-embedder's top 50.

| Test set | Order | Right first | Right in top 5 | top 10 |
|---|---|---|---|---|
| Clotho | tiny-embedder alone | 5.1% | 18.8% | 28.8% |
| **Clotho** | **+ tiny-reranker** | **5.0%** | **18.1%** | **27.6%** |
| AudioCaps | tiny-embedder alone | 11.5% | 35.0% | 48.8% |
| **AudioCaps** | **+ tiny-reranker** | **11.7%** | **34.5%** | **48.5%** |
| MusicCaps | tiny-embedder alone | 4.4% | 18.9% | 29.6% |
| **MusicCaps** | **+ tiny-reranker** | **4.1%** | **18.9%** | **30.3%** |
<!-- /EXAMPLES -->

## All benchmark results

<details>
<summary>Every test set, both first stages, latency</summary>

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

</details>

## Architecture and training

| | Reads, in one sequence | Trained on (hard negatives) |
|---|---|---|
| Text | `[CLS] query [SEP] passage [SEP]` | MS MARCO 40%, Natural Questions 20%, GooAQ 20%, SQuAD 20% (BM25 negatives) |
| Image | `[CLS] 64 picture patches  caption [SEP]` | Flickr30k + COCO (tiny-embedder's nearest wrong pictures) |
| Audio | `[CLS] 124 log-mel patches  caption [SEP]` | Clotho, AudioCaps, MACS, WavText5K, MusicCaps, Song Describer (tiny-embedder's nearest wrong sounds) |

All three use tiny-bert's 6 x 256 encoder design and byte-level BPE tokenizer, a linear score on `[CLS]`, and a
listwise softmax loss over 1 positive + 7 hard negatives.

## Train it yourself

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[data,bench,test]"        # pulls tiny-bert from GitHub
python scripts/prepare_data.py --modality text
python scripts/train.py --modality text --bert_init false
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

## Data

Counts measured on the prepared files (`python scripts/prepare_data.py --summary` -> `data/sources.json`, table
written by `scripts/plot_metrics.py`). The test column is never trained on.

<!-- DATA -->
| | Source | Train | Validation | Test (never trained on) |
|---|---|---|---|---|
| text | MS MARCO (`msmarco-bm25` triplet-50, 50 BM25 negatives) | 53,759 queries | 488 queries | – |
| text | SQuAD v1.1 train (BM25 negatives) | 87,076 queries | 500 queries | – |
| text | Natural Questions (BM25 negatives) | 99,727 queries | 500 queries | – |
| text | GooAQ, seeded 300k of 3M (BM25 negatives) | 299,323 queries | 500 queries | – |
| text | MS MARCO v1.1 dev | – | – | 1,000 queries, 81,039 passages |
| text | BeIR SciFact | – | – | 300 queries, 5,183 passages |
| text | SQuAD dev | – | – | 1,000 queries, 2,067 passages |
| image | Flickr30k (Karpathy split) | 29,000 pictures, 145,000 captions | 1,014 pictures, 5,070 captions | 1,000 pictures, 5,000 captions |
| image | COCO captions | 40,743 pictures, 203,855 captions | 1,000 pictures, 5,006 captions | – |
| image | COCO captions (Karpathy 5k) | – | – | 5,000 pictures, 25,010 captions |
| audio | Clotho v2 | 3,839 clips, 19,021 captions | 1,045 clips, 5,174 captions | 1,045 clips, 5,210 captions |
| audio | AudioCaps | 19,961 clips, 19,967 captions | 494 clips, 494 captions | 957 clips, 957 captions |
| audio | MACS | 3,537 clips, 3,537 captions | – | – |
| audio | WavText5K | 4,055 clips, 7,456 captions | – | – |
| audio | MusicCaps | 4,549 clips, 9,098 captions | – | – |
| audio | Song Describer | 547 clips, 746 captions | – | – |
| audio | MusicCaps (seeded 15%) | – | – | 803 clips, 803 captions |
<!-- /DATA -->

Text: a training query or positive that is in a test set, or anywhere in MS MARCO v1.1 validation or SQuAD dev
(tiny-embedder tests on other queries of them), is removed, and so is a test passage among the negatives
(`data/text/<source>/leak_filter.json`). Pictures and sounds are tiny-embedder's prepared files (the same splits),
read in place, never copied: `data/<modality>/<split>.npz` only holds the captions and a table of where each medium is.

## Project structure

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
scripts/          prepare_data.py, train.py, evaluate_all.py, plot_metrics.py, export_showcase.py, benchmark.sh
tests/            score shapes, padding invariance, rerank permutation consistency, save / load, overfitting
docs/             index.html (website), details.html, assets/ (results, plots, examples)
```

## Tests

```bash
python -m pytest
```

## Publishing the models

`bash scripts/benchmark.sh` ends with `scripts/publish_models.py`: the finished checkpoints (weights only, with a
`manifest.json` of sha256 hashes) go to the family's model store, `~/.cache/tiny-models/tiny-reranker/` (or `$TINY_MODELS`),
where tiny-nn-search and tiny-rag load them. `RELEASE=1 bash scripts/benchmark.sh` (or
`python scripts/publish_models.py --release`) also uploads them to this repo's GitHub release `v0.1.0`.

`python scripts/publish_hf.py` writes the Hugging Face repos (safetensors + model card).

## Credits for the example data

The photos, sounds and texts shown on the website and in this README are small samples of public research datasets.
They belong to their authors and keep their original terms, several of which allow non-commercial or research use only.
They are not covered by this repository. If one is yours and you want it removed, open an issue.

| Dataset | Used here for |
|---|---|
| [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) (photos from Flickr; research use) | photos and captions |
| [Clotho](https://zenodo.org/records/4783391) (sounds from Freesound under their uploaders' Creative Commons licences) | sounds and captions |
| [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0) | questions and passages |
| [MS MARCO](https://microsoft.github.io/msmarco/) (non-commercial research) | questions and passages |
| [SciFact](https://github.com/allenai/scifact) | scientific claims and abstracts |

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): bi-encoders, the first stage
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoders, the second stage
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
