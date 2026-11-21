"""
Download the data and build the training lists (query, positive, hard negatives) and the benchmark candidates.
Resumable: a step whose files exist is kept.

    python scripts/prepare_data.py --modality text      # MS MARCO, SQuAD, NQ, GooAQ (BM25 negatives) + the 3 test sets
    python scripts/prepare_data.py --modality image     # captions + media tables over tiny-embedder's image files
    python scripts/prepare_data.py --modality audio     # captions + media tables over tiny-embedder's audio files
    python scripts/prepare_data.py --summary            # count what is on disk -> data/sources.json

text
    data/text/eval/      squad_dev (1000 dev questions vs all 2067 dev paragraphs), msmarco_dev (1000 MS MARCO v1.1
                         validation queries vs the ~80k passages of all validation queries), scifact (300 test
                         claims vs 5183 abstracts); each with the BM25 top-100 of every query
    data/text/msmarco/   55k train queries of sentence-transformers/msmarco-bm25 (triplet-50: 50 BM25 negatives)
    data/text/squad/     SQuAD v1.1 train questions -> their paragraph, negatives = BM25 top paragraphs (our BM25)
    data/text/nq/        Natural Questions (sentence-transformers/natural-questions) ~100k, BM25 negatives
    data/text/gooaq/     GooAQ (sentence-transformers/gooaq), a seeded 300k of 3M, BM25 negatives
                         Training queries / positives in a test set (or anywhere in MS MARCO v1.1 validation or SQuAD
                         dev) are removed, negatives in a test set too (leak_filter.json in each folder).
image / audio: tiny-embedder's prepared data (its scripts/prepare_data.py), read in place, never copied
    image   train  Flickr30k train + COCO train      val  Flickr30k val + COCO val
            test   Flickr30k test (test.npz), COCO Karpathy 5k test (test_coco.npz)
    audio   train  Clotho, AudioCaps, MACS, WavText5K, MusicCaps (train part), Song Describer
            val    Clotho val + AudioCaps val
            test   Clotho test (test.npz), AudioCaps test (test_audiocaps.npz), MusicCaps held-out (test_musiccaps.npz)
    data/<modality>/{split}.npz: captions, media_of_caption and the media table (files, media_file, media_row)
    --mine (once tiny-embedder's model is final, checkpoints/<modality>.DONE): with tiny-embedder's bi-encoder,
        hard_negs = the 32 nearest media of every train / val caption (not its own), topk = the 50 nearest test media
        of every test caption (the first stage the reranker reorders)
    --limit N: at most N media per split (spread over its files), for a quick run (QUICK=1, with --out elsewhere)
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np

from tiny_reranker.bm25 import BM25
from tiny_reranker.data import MEDIA_SPLITS, load_jsonl, write_jsonl
from tiny_reranker.embedder import EMBEDDER_DIR, embedder_ready, first_stage_topk, import_embedder, load_embedder

TEXT_SOURCES = ["msmarco", "squad", "nq", "gooaq"]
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


def bm25_rows(out, name, pairs, n_val, rng, n_negs=30, train_negs=15, chunk=20000):
    """(question, answer) pairs -> passages / train / val with the BM25 top answers (not the right one) as negatives."""
    t0 = time.time()
    P = Passages()
    rows = [{"query": q, "pos": P.add(a)} for q, a in pairs]
    bm25 = BM25(P.texts)
    for s in range(0, len(rows), chunk):
        top, _ = bm25.search([r["query"] for r in rows[s:s + chunk]], k=n_negs + 1)
        for r, t in zip(rows[s:s + chunk], top):
            r["negs"] = [int(j) for j in t if j != r["pos"]][:n_negs]
        print(f"  {name}: BM25 negatives {min(s + chunk, len(rows))} / {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    rng.shuffle(rows)
    for r in rows[n_val:]:  # training draws 7 per step: keep the best train_negs (less memory), val keeps 30
        r["negs"] = r["negs"][:train_negs]
    P.save(os.path.join(out, "passages.jsonl"))
    write_jsonl(os.path.join(out, "val.jsonl"), rows[:n_val])
    write_jsonl(os.path.join(out, "train.jsonl"), rows[n_val:])
    print(f"  {name}: {len(rows) - n_val} train / {n_val} val queries, {len(P.texts)} passages ({time.time() - t0:.0f}s)")


def squad_train(out, n_val, rng, n_negs=30):
    """SQuAD train: question -> its paragraph; negatives = the BM25 top paragraphs that are not it."""
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="train")
    bm25_rows(out, "squad", [(r["question"], r["context"]) for r in ds], n_val, rng, n_negs, train_negs=n_negs)


def pairs_from_hub(repo, pattern, qcol, acol, n=None, seed=0):
    """The (question, answer) pairs of a Hub parquet dataset; n: a seeded random n of the rows, read per shard."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo, repo_type="dataset", allow_patterns=[pattern])
    files = sorted(glob.glob(os.path.join(root, pattern)))
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    keep = set(random.Random(seed).sample(range(total), n)) if n and n < total else None
    pairs, seen, start = [], set(), 0
    for f in files:
        t = pq.read_table(f, columns=[qcol, acol])
        local = list(range(t.num_rows)) if keep is None else [i - start for i in range(start, start + t.num_rows) if i in keep]
        for q, a in zip(t.column(qcol).take(local).to_pylist(), t.column(acol).take(local).to_pylist()):
            if q and a and q.strip() and a.strip() and norm_text(q) not in seen:
                seen.add(norm_text(q))
                pairs.append((q.strip(), a.strip()))
        start += t.num_rows
        del t
    print(f"  {repo}: {len(pairs)} pairs (of {total} rows)")
    return pairs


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
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split="validation")
    P = Passages()
    rows = [(r["question"], P.add(r["context"])) for r in ds]
    rows = rng.sample(rows, n)
    write_eval(os.path.join(out, "squad_dev.json"), "squad_dev", P.texts, [q for q, _ in rows], [{p: 1} for _, p in rows])


def eval_msmarco(out, n, rng):
    """MS MARCO v1.1 validation: the Bing passages of every validation query form the corpus."""
    from datasets import load_dataset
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
    from datasets import load_dataset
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


# ---------------------------------------------------------------------------------------------- leaks
def norm_text(s):
    """The form two texts are compared in: lowercase, single spaces, no final '?'."""
    return " ".join(str(s).lower().split()).rstrip("?").strip()


def held_out_text(eval_dir):
    """Every query and passage a test can show: our eval/*.json, all of MS MARCO v1.1 validation and SQuAD dev
    (tiny-embedder tests on other queries of them)."""
    from datasets import load_dataset
    queries, passages = set(), set()
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
        ev = json.load(open(path))
        queries |= {norm_text(q) for q in ev["queries"]}
        passages |= {norm_text(p) for p in ev["passages"]}
    for r in load_dataset("microsoft/ms_marco", "v1.1", split="validation"):
        queries.add(norm_text(r["query"]))
        passages |= {norm_text(t) for t in r["passages"]["passage_text"]}
    for r in load_dataset("rajpurkar/squad", split="validation"):
        queries.add(norm_text(r["question"]))
        passages.add(norm_text(r["context"]))
    return queries, passages


def filter_rows(rows, passages_text, queries, passages):
    """Drop rows whose query or positive is held out, and the held-out passages of the others' negatives."""
    bad = {i for i, t in enumerate(passages_text) if norm_text(t) in passages}
    kept, n_rows, n_negs = [], 0, 0
    for r in rows:
        if norm_text(r["query"]) in queries or r["pos"] in bad:
            n_rows += 1
            continue
        negs = [j for j in r["negs"] if j not in bad]
        n_negs += len(r["negs"]) - len(negs)
        kept.append({**r, "negs": negs})
    return kept, n_rows, n_negs


def leak_filter(folder, queries, passages):
    """train.jsonl / val.jsonl of one source, filtered in place once (leak_filter.json records it)."""
    marker = os.path.join(folder, "leak_filter.json")
    stamp = {f: os.path.getsize(os.path.join(folder, f)) for f in ("train.jsonl", "val.jsonl")}
    if os.path.exists(marker) and json.load(open(marker)).get("files") == stamp:
        print(f"  {os.path.basename(folder)}: leak filter already applied")
        return
    texts = load_jsonl(os.path.join(folder, "passages.jsonl"))
    report = {}
    for split in ("train", "val"):
        path = os.path.join(folder, f"{split}.jsonl")
        rows, n_rows, n_negs = filter_rows(load_jsonl(path), texts, queries, passages)
        if n_rows or n_negs:
            write_jsonl(path, rows)
        report[split] = {"kept": len(rows), "rows_removed": n_rows, "negatives_removed": n_negs}
        print(f"  {os.path.basename(folder)}/{split}: {len(rows)} kept, {n_rows} removed (query or positive in a test set), "
              f"{n_negs} test passages taken out of the negatives")
    stamp = {f: os.path.getsize(os.path.join(folder, f)) for f in ("train.jsonl", "val.jsonl")}
    json.dump({"files": stamp, **report}, open(marker, "w"), indent=1)


def prepare_text(args):
    text = os.path.join(args.out, "text")
    steps = set(args.only.split(",")) if args.only else {"eval", *TEXT_SOURCES}
    os.makedirs(os.path.join(text, "eval"), exist_ok=True)
    done = lambda name: os.path.exists(os.path.join(text, name, "train.jsonl"))  # noqa: E731
    if "eval" in steps and not os.path.exists(os.path.join(text, "eval", "msmarco_dev.json")):
        eval_squad(os.path.join(text, "eval"), args.eval_queries, random.Random(0))
        eval_scifact(os.path.join(text, "eval"))
        eval_msmarco(os.path.join(text, "eval"), args.eval_queries, random.Random(0))
    for name in TEXT_SOURCES:
        if name not in steps:
            continue
        folder = os.path.join(text, name)
        if done(name):
            print(f"{name}: kept {folder}")
            continue
        os.makedirs(folder, exist_ok=True)
        print(name)
        if name == "msmarco":
            msmarco_train(folder, args.msmarco_queries, args.n_val, random.Random(0))
        elif name == "squad":
            squad_train(folder, args.n_val, random.Random(0))
        elif name == "nq":
            pairs = pairs_from_hub("sentence-transformers/natural-questions", "pair/*.parquet", "query", "answer")
            bm25_rows(folder, "nq", pairs, args.n_val, random.Random(0))
        else:
            pairs = pairs_from_hub("sentence-transformers/gooaq", "pair/*.parquet", "question", "answer", n=300000)
            bm25_rows(folder, "gooaq", pairs, args.n_val, random.Random(0))
    print("leak filter")
    queries, passages = held_out_text(os.path.join(text, "eval"))
    print(f"  {len(queries)} test queries, {len(passages)} test passages")
    for name in TEXT_SOURCES:
        if done(name):
            leak_filter(os.path.join(text, name), queries, passages)


# ---------------------------------------------------------------------------------------------- image / audio
def media_split(src, modality, split, stems, out, rng, limit=0):
    """
    tiny-embedder's files of one split -> {split}.npz: captions (shuffled for val / test), media_of_caption and the
    media table (files, media_file, media_row). No media is copied. limit: at most that many media, spread over files.
    """
    stems = [s for s in stems if os.path.exists(os.path.join(src, f"{s}.jsonl"))]
    if not stems:
        print(f"  {modality}/{split}: none of {MEDIA_SPLITS[modality][split]} prepared in {src}: skipped")
        return
    files, media_file, media_row, caps = [], [], [], []
    per_file = -(-limit // len(stems)) if limit else None
    for f, stem in enumerate(stems):
        rows = load_jsonl(os.path.join(src, f"{stem}.jsonl"))[:per_file]
        files.append(stem)
        for j, r in enumerate(rows):
            m = len(media_file)
            media_file.append(f)
            media_row.append(r["image"] if modality == "image" else j)
            caps += [(c, m) for c in r.get("captions", [])]
    if split != "train":
        rng.shuffle(caps)
    np.savez(os.path.join(out, f"{split}.npz"), captions=np.array([c for c, _ in caps]),
             media_of_caption=np.array([i for _, i in caps], dtype=np.int32), root=np.array(os.path.abspath(src)),
             files=np.array(files), media_file=np.array(media_file, dtype=np.int16),
             media_row=np.array(media_row, dtype=np.int64))
    print(f"  {modality}/{split}: {len(media_file)} media from {', '.join(files)}, {len(caps)} captions")


def prepare_media(modality, out_root, limit=0):
    src = os.path.join(EMBEDDER_DIR, "data", modality)
    out = os.path.join(out_root, modality)
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*_media.npy")):  # copies of an earlier layout: media are read in place now
        os.remove(old)
        print(f"  removed {old} (tiny-embedder's files are read in place)")
    if modality == "audio":
        stats = json.load(open(os.path.join(src, "stats.json")))
        json.dump(stats, open(os.path.join(out, "stats.json"), "w"))
    for split, stems in MEDIA_SPLITS[modality].items():
        path = os.path.join(out, f"{split}.npz")
        if os.path.exists(path) and not limit:
            z = np.load(path)
            if "files" in z and list(z["files"]) == [s for s in stems if os.path.exists(os.path.join(src, f"{s}.jsonl"))]:
                print(f"  {modality}/{split}: kept {path}")
                continue
        media_split(src, modality, split, stems, out, random.Random(0), limit)


def embed_media(emb, modality, data, chunk=2048):
    """tiny-embedder's vector of every medium of a split, read file by file in chunks (its own preprocessing)."""
    api = import_embedder().api
    store, out = data.media, []
    for s in range(0, len(store), chunk):
        ids = np.arange(s, min(s + chunk, len(store)))
        if modality == "image":
            out.append(emb.encode_images(list(store.get(ids))))
        else:
            clips = []
            for i in ids:
                f = store.media_file[i]
                mel = store.array(f)
                off, n = store._clips[f][store.media_row[i]]
                clips.append(np.asarray(mel[off:off + n], np.float32))
            out.append(api.encode_mels(emb.model, clips, emb.device))
    return np.concatenate(out)


def mine(modality, out_root, n_hard=32, k_test=50, device="auto"):
    assert embedder_ready(modality), f"tiny-embedder's {modality} model is not final yet"
    from tiny_reranker.data import MediaListwiseData

    class _Tok:  # captions are encoded by the embedder here, not by our tokenizer
        def encode_many(self, texts, workers=4):
            return [[] for _ in texts]

        def build_input(self, ids, _, max_len):
            return ids

    out = os.path.join(out_root, modality)
    emb = load_embedder(modality, device)
    for split in MEDIA_SPLITS[modality]:
        path = os.path.join(out, f"{split}.npz")
        if not os.path.exists(path):
            continue
        t0 = time.time()
        z = dict(np.load(path))
        data = MediaListwiseData(path, _Tok(), image_size=96 if modality == "image" else None)
        M = embed_media(emb, modality, data)
        C = emb.encode_texts([str(c) for c in z["captions"]])
        top = first_stage_topk(C, M, n_hard + 1 if not split.startswith("test") else k_test)
        if split.startswith("test"):
            z["topk"] = top.astype(np.int32)
        else:  # the nearest media that are not the caption's own
            own = z["media_of_caption"][:, None]
            z["hard_negs"] = np.stack([t[t != o][:n_hard] for t, o in zip(top, own)]).astype(np.int32)
        np.savez(path, **z)
        hit = (top[:, :1] == z["media_of_caption"][:, None]).mean()
        print(f"  {modality}/{split}: mined with tiny-embedder, its R@1 here {hit:.3f} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------------------------------------- summary
def summary(data_dir):
    """Count what is on disk -> data/sources.json (never estimates)."""
    rows = []
    for name in TEXT_SOURCES:
        folder = os.path.join(data_dir, "text", name)
        for split in ("train", "val"):
            path = os.path.join(folder, f"{split}.jsonl")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    n = sum(1 for line in f if line.strip())
                rows.append({"modality": "text", "source": name, "role": split, "rows": n})
    for path in sorted(glob.glob(os.path.join(data_dir, "text", "eval", "*.json"))):
        ev = json.load(open(path))
        rows.append({"modality": "text", "source": ev["name"], "role": "test", "rows": len(ev["queries"]),
                     "documents": len(ev["passages"])})
    for modality, splits in MEDIA_SPLITS.items():
        for split in splits:
            path = os.path.join(data_dir, modality, f"{split}.npz")
            if not os.path.exists(path):
                continue
            z = np.load(path)
            files = [str(f) for f in z["files"]]
            per = np.bincount(z["media_file"], minlength=len(files))
            caps = np.bincount(np.asarray(z["media_file"])[z["media_of_caption"]], minlength=len(files))
            for f, n, c in zip(files, per, caps):
                rows.append({"modality": modality, "source": f, "role": "test" if split.startswith("test") else split,
                             "split_file": f"{split}.npz", "items": int(n), "captions": int(c),
                             "mined": bool("hard_negs" in z or "topk" in z)})
    path = os.path.join(data_dir, "sources.json")
    json.dump(rows, open(path, "w"), indent=1)
    for r in rows:
        print(f"  {r['modality']:5s} {r['role']:5s} {r['source']:20s} {r.get('items', r.get('rows')):>8,}"
              + (f"  {r['captions']:,} captions" if "captions" in r else ""))
    print(f"-> {path}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", default="text", choices=["text", "image", "audio"])
    p.add_argument("--out", default="data")
    p.add_argument("--msmarco_queries", type=int, default=55000)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--eval_queries", type=int, default=1000)
    p.add_argument("--only", default="", help="text: comma list of steps: eval,msmarco,squad,nq,gooaq")
    p.add_argument("--mine", action="store_true", help="image / audio: hard negatives + test top-k from tiny-embedder")
    p.add_argument("--limit", type=int, default=0, help="image / audio: at most N media per split (a quick run)")
    p.add_argument("--device", default="auto", help="--mine: where tiny-embedder runs (cpu for a quick run)")
    p.add_argument("--summary", action="store_true", help="only count the prepared files -> data/sources.json")
    args = p.parse_args(argv)
    if args.summary:
        return summary(args.out)
    if args.modality != "text":
        if args.mine:
            mine(args.modality, args.out, device=args.device)
        else:
            prepare_media(args.modality, args.out, args.limit)
        return
    prepare_text(args)


if __name__ == "__main__":
    main()
