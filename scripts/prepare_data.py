"""
Download the data and build the training lists (query, positive, hard negatives) and the benchmark candidates.

    python scripts/prepare_data.py --modality text      # MS MARCO (BM25 negatives) + SQuAD + the 3 test sets
    python scripts/prepare_data.py --modality image     # tiny-embedder's image dataset and splits (+ its top-k)
    python scripts/prepare_data.py --modality audio     # tiny-embedder's audio dataset and splits (+ its top-k)

text
    data/text/msmarco/   55k train queries of sentence-transformers/msmarco-bm25 (triplet-50: 50 BM25 negatives)
    data/text/squad/     SQuAD v1.1 train questions -> their paragraph, negatives = BM25 top paragraphs (our BM25)
    data/text/eval/      squad_dev (1000 dev questions vs all 2067 dev paragraphs), msmarco_dev (1000 MS MARCO v1.1
                         validation queries vs the ~80k passages of all validation queries), scifact (300 test
                         claims vs 5183 abstracts); each with the BM25 top-100 of every query
image   Flickr30k, Karpathy split 29,000 / 1,014 / 1,000 pictures x 5 captions (108 px, read from tiny-embedder's
        data/image, written by its scripts/prepare_data.py: the same pictures and splits)
audio   Clotho v2: 3,839 / 1,045 / 1,045 clips with their captions (tiny-embedder's data/audio log-mels), normalised,
        pooled to 25 frames / s, cut / padded to 20 s
        data/<modality>/{train,val,test}_media.npy + {split}.npz (captions, media_of_caption)
    --mine (once tiny-embedder's model is final, checkpoints/<modality>.DONE): with tiny-embedder's bi-encoder,
        hard_negs = the 32 nearest media of every train / val caption (not its own), topk = the 50 nearest test media
        of every test caption (the first stage the reranker reorders)
"""
import argparse
import json
import os
import random
import time

import numpy as np
from datasets import load_dataset

from tiny_reranker.bm25 import BM25
from tiny_reranker.config import ModelConfig
from tiny_reranker.data import load_jsonl, write_jsonl
from tiny_reranker.embedder import EMBEDDER_DIR, embedder_ready, first_stage_topk, import_embedder, load_embedder


class Passages:
    """Deduplicated passage table: text -> index."""

    def __init__(self):
        self.index, self.texts = {}, []

    def add(self, text):
        i = self.index.get(text)
        if i is None:
            i = self.index[text] = len(self.texts)
            self.texts.append(text)
        return i

    def save(self, path):
        write_jsonl(path, self.texts)


def msmarco_train(out, n_queries, n_val, rng):
    """The first rows of triplet-50 (~28k queries per 290 MB shard): each query, its positive and 50 BM25 negatives."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    n_shards = -(-(n_queries + n_val) // 27900)
    files = [hf_hub_download("sentence-transformers/msmarco-bm25", f"triplet-50/train-{i:05d}-of-00018.parquet",
                             repo_type="dataset") for i in range(n_shards)]
    ds = (r for f in files for r in pq.read_table(f).to_pylist())
    P, train, val = Passages(), [], []
    for r in ds:
        if len(train) + len(val) >= n_queries + n_val:
            break
        negs = [r[f"negative_{j}"] for j in range(1, 51) if r[f"negative_{j}"] and r[f"negative_{j}"] != r["positive"]]
        is_val = len(val) < n_val
        negs = negs[:30] if is_val else rng.sample(negs, min(12, len(negs)))  # val: the same 30 every time
        row = {"query": r["query"], "pos": P.add(r["positive"]), "negs": [P.add(n) for n in negs]}
        (val if is_val else train).append(row)
    P.save(os.path.join(out, "passages.jsonl"))
    write_jsonl(os.path.join(out, "train.jsonl"), train)
    write_jsonl(os.path.join(out, "val.jsonl"), val)
    print(f"  msmarco: {len(train)} train / {len(val)} val queries, {len(P.texts)} passages ({time.time() - t0:.0f}s)")


def squad_train(out, n_val, rng, n_negs=30):
    """SQuAD train: question -> its paragraph; negatives = the BM25 top paragraphs that are not it."""
    t0 = time.time()
    ds = load_dataset("rajpurkar/squad", split="train")
    P = Passages()
    rows = [{"query": r["question"], "pos": P.add(r["context"])} for r in ds]
    bm25 = BM25(P.texts)
    top, _ = bm25.search([r["query"] for r in rows], k=n_negs + 1)
    for r, t in zip(rows, top):
        r["negs"] = [int(j) for j in t if j != r["pos"]][:n_negs]
    rng.shuffle(rows)
    P.save(os.path.join(out, "passages.jsonl"))
    write_jsonl(os.path.join(out, "val.jsonl"), rows[:n_val])
    write_jsonl(os.path.join(out, "train.jsonl"), rows[n_val:])
    print(f"  squad: {len(rows) - n_val} train / {n_val} val questions, {len(P.texts)} paragraphs ({time.time() - t0:.0f}s)")


def write_eval(path, name, passages, queries, relevant, k=100):
    """One benchmark: corpus, queries, relevant ({passage index: grade}) and the BM25 top-k of every query."""
    t0 = time.time()
    top, _ = BM25(passages).search(queries, k=k)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "passages": passages, "queries": queries,
                   "relevant": [{str(d): g for d, g in rel.items()} for rel in relevant],
                   "bm25": top.tolist()}, f)
    print(f"  eval/{name}: {len(queries)} queries, {len(passages)} passages ({time.time() - t0:.0f}s)")


def eval_squad(out, n, rng):
    ds = load_dataset("rajpurkar/squad", split="validation")
    P = Passages()
    rows = [(r["question"], P.add(r["context"])) for r in ds]
    rows = rng.sample(rows, n)
    write_eval(os.path.join(out, "squad_dev.json"), "squad_dev", P.texts, [q for q, _ in rows], [{p: 1} for _, p in rows])


def eval_msmarco(out, n, rng):
    """MS MARCO v1.1 validation: the Bing passages of every validation query form the corpus."""
    ds = load_dataset("microsoft/ms_marco", "v1.1", split="validation")
    P, rows = Passages(), []
    for r in ds:
        ids = [P.add(t) for t in r["passages"]["passage_text"]]
        rel = {i: 1 for i, s in zip(ids, r["passages"]["is_selected"]) if s}
        if rel:
            rows.append((r["query"], rel))
    rows = rng.sample(rows, n)
    write_eval(os.path.join(out, "msmarco_dev.json"), "msmarco_dev", P.texts, [q for q, _ in rows], [r for _, r in rows])


def eval_scifact(out):
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")
    doc_index = {d["_id"]: i for i, d in enumerate(corpus)}
    passages = [(d["title"] + ". " + d["text"]).strip() for d in corpus]
    qtext = {q["_id"]: q["text"] for q in queries}
    rel = {}
    for r in qrels:
        rel.setdefault(str(r["query-id"]), {})[doc_index[str(r["corpus-id"])]] = int(r["score"])
    ids = sorted(rel, key=int)
    write_eval(os.path.join(out, "scifact.json"), "scifact", passages, [qtext[q] for q in ids], [rel[q] for q in ids])


# ---------------------------------------------------------------------------------------------- image / audio
def media_split(src, modality, split, out, cfg, rng):
    """tiny-embedder's files of one split -> our {split}_media.npy + {split}.npz (captions shuffled for val / test)."""
    rows = load_jsonl(os.path.join(src, f"{split}.jsonl"))
    if modality == "image":
        media = np.load(os.path.join(src, f"{split}.npy"))  # (N, 108, 108, 3) uint8
    else:
        mel = np.load(os.path.join(src, f"{split}_mel.npy"), mmap_mode="r")  # all clips back to back, (frames, n_mels)
        from tiny_reranker.audio import pool_and_fit
        media = np.stack([pool_and_fit(np.asarray(mel[r["offset"]:r["offset"] + r["frames"]]).T, cfg).numpy()
                          for r in rows]).astype(np.float16)  # (N, n_mels, n_frames)
    caps = [(c, i) for i, r in enumerate(rows) for c in r["captions"]]
    if split != "train":
        rng.shuffle(caps)
    np.save(os.path.join(out, f"{split}_media.npy"), media)
    np.savez(os.path.join(out, f"{split}.npz"), captions=np.array([c for c, _ in caps]),
             media_of_caption=np.array([i for _, i in caps], dtype=np.int32))
    print(f"  {modality}/{split}: {len(media)} media {media.shape[1:]} {media.dtype}, {len(caps)} captions")


def prepare_media(modality, out_root):
    src = os.path.join(EMBEDDER_DIR, "data", modality)
    out = os.path.join(out_root, modality)
    os.makedirs(out, exist_ok=True)
    cfg = ModelConfig(modality=modality)
    if modality == "audio":
        stats = json.load(open(os.path.join(src, "stats.json")))
        cfg.mel_mean, cfg.mel_std = stats["mel_mean"], stats["mel_std"]
        json.dump(stats, open(os.path.join(out, "stats.json"), "w"))
    for split in ("train", "val", "test"):
        media_split(src, modality, split, out, cfg, random.Random(0))


def embed_split(emb, modality, src, split):
    """tiny-embedder's vectors of every medium and caption of one split (its own preprocessing)."""
    api = import_embedder().api
    rows = load_jsonl(os.path.join(src, f"{split}.jsonl"))
    if modality == "image":
        M = emb.encode_images(list(np.load(os.path.join(src, f"{split}.npy"))))
    else:
        mel = np.load(os.path.join(src, f"{split}_mel.npy"), mmap_mode="r")
        M = api.encode_mels(emb.model, [np.asarray(mel[r["offset"]:r["offset"] + r["frames"]], np.float32) for r in rows],
                            emb.device)
    return M


def mine(modality, out_root, n_hard=32, k_test=50):
    assert embedder_ready(modality), f"tiny-embedder's {modality} model is not final yet"
    src = os.path.join(EMBEDDER_DIR, "data", modality)
    out = os.path.join(out_root, modality)
    emb = load_embedder(modality)
    for split in ("train", "val", "test"):
        t0 = time.time()
        path = os.path.join(out, f"{split}.npz")
        z = dict(np.load(path))
        M = embed_split(emb, modality, src, split)
        C = emb.encode_texts([str(c) for c in z["captions"]])
        top = first_stage_topk(C, M, n_hard + 1 if split != "test" else k_test)
        if split == "test":
            z["topk"] = top.astype(np.int32)
        else:  # the nearest media that are not the caption's own
            own = z["media_of_caption"][:, None]
            z["hard_negs"] = np.stack([t[t != o][:n_hard] for t, o in zip(top, own)]).astype(np.int32)
        np.savez(path, **z)
        hit = (top[:, :1] == z["media_of_caption"][:, None]).mean()
        print(f"  {modality}/{split}: mined with tiny-embedder, its R@1 here {hit:.3f} ({time.time() - t0:.0f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", default="text", choices=["text", "image", "audio"])
    p.add_argument("--out", default="data")
    p.add_argument("--msmarco_queries", type=int, default=55000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--eval_queries", type=int, default=1000)
    p.add_argument("--only", default="", help="text: comma list of steps: msmarco,squad,eval")
    p.add_argument("--mine", action="store_true", help="image / audio: hard negatives + test top-k from tiny-embedder")
    args = p.parse_args()
    if args.modality != "text":
        if args.mine:
            mine(args.modality, args.out)
        else:
            prepare_media(args.modality, args.out)
        return
    steps = set(args.only.split(",")) if args.only else {"msmarco", "squad", "eval"}
    text = os.path.join(args.out, "text")
    os.makedirs(os.path.join(text, "eval"), exist_ok=True)
    if "msmarco" in steps:
        msmarco_train(os.path.join(text, "msmarco"), args.msmarco_queries, args.n_val, random.Random(0))
    if "squad" in steps:
        squad_train(os.path.join(text, "squad"), args.n_val, random.Random(0))
    if "eval" in steps:
        eval_squad(os.path.join(text, "eval"), args.eval_queries, random.Random(0))
        eval_scifact(os.path.join(text, "eval"))
        eval_msmarco(os.path.join(text, "eval"), args.eval_queries, random.Random(0))


if __name__ == "__main__":
    main()
