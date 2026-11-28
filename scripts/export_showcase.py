"""
The data of the website (docs/index.html) and the pictures of the README: the trained rerankers' real orderings.

    python scripts/export_showcase.py               # -> docs/assets/showcase.js, showcase/ and readme/

Test data only, never trained on. Each example is the next item of a seeded random draw (seed 0) whose right answer
is in the first search's top 5, first place included: nothing else is filtered, so the examples are typical ones. The
count table covers a larger draw of the cases where the right answer is in the first search's top 10.
"""
import argparse
import io
import json
import os
import random
import shutil
import sys
import textwrap
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import export_examples as ex  # noqa: E402
from tiny_reranker.data import MediaListwiseData, crop_images, load_jsonl  # noqa: E402
from tiny_reranker.embedder import EMBEDDER_DIR  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
MEDIA = os.path.join(DOCS, "assets", "showcase")
README_DIR = os.path.join(DOCS, "assets", "readme")
N_EXAMPLES, SHOWN, DEPTH = 3, 5, 10
N_TALLY = {"text": 300, "image": 500, "audio": 500}


def cut(text, n):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def pct(v):
    return f"{100 * v:.1f}%"


def table(title, note, columns, rows):
    return {"title": title, "note": note, "columns": columns,
            "rows": [{"name": n, "cells": c, "ours": o} for n, c, o in rows]}


def first_rank(candidates, right):
    """1-based rank of the first right candidate, or None."""
    return next((r + 1 for r, c in enumerate(candidates) if c in right), None)


def walk(n_queries, candidates_of, right_of, score, show, n_tally):
    """
    Goes through a seeded draw of the queries. Counts what the reranker does to the right answer (over the first
    search's top DEPTH) and keeps the first N_EXAMPLES where that answer is in the top SHOWN.
    """
    examples, moves = [], []
    for q in random.Random(0).sample(range(n_queries), n_queries):
        cands, right = candidates_of(q)[:DEPTH], right_of(q)
        before = first_rank(cands, right)
        if before and len(moves) < n_tally:
            order = np.argsort(-score(q, cands), kind="stable")
            moves.append((before, first_rank([cands[i] for i in order], right)))
        if len(examples) < N_EXAMPLES:
            top = cands[:SHOWN]
            rank = first_rank(top, right)
            if rank:
                s = score(q, top)
                order = np.argsort(-s, kind="stable")
                examples.append(show(q, top, order, s, right, rank, first_rank([top[i] for i in order], right)))
        if len(moves) >= n_tally and len(examples) == N_EXAMPLES:
            break
    return examples, moves


def tally(moves, first_name):
    b, a = np.array([m[0] for m in moves]), np.array([m[1] for m in moves])
    n = len(moves)
    return table("What happens to the right answer",
                 f"{n} test queries where the right answer is in the top {DEPTH} of {first_name}; the reranker "
                 f"reorders those {DEPTH}.", ["Outcome", "Share of queries"],
                 [("Moved up", [pct((a < b).mean())], False), ("Stayed", [pct((a == b).mean())], False),
                  ("Moved down", [pct((a > b).mean())], False),
                  ("Right answer first, before", [pct((b == 1).mean())], False),
                  ("Right answer first, after", [pct((a == 1).mean())], True)])


def benchmark_table(results, modality, sets, metrics, headers, note):
    rows = []
    for key, label in sets:
        r = results[modality][key] if modality == "text" else results["media"][f"{modality}/{key}"]
        if modality == "text":
            pairs = [("BM25 alone", r["first_stage"]["bm25"], False),
                     ("BM25 + tiny-reranker", r["reranked"]["bm25"]["text"], True)]
            if "minilm" in r["reranked"]["bm25"]:
                pairs.append(("BM25 + MiniLM-L6 (public, larger)", r["reranked"]["bm25"]["minilm"], False))
        else:
            pairs = [("tiny-embedder alone", r["first_stage"]["embedder"], False),
                     ("+ tiny-reranker", r["reranked"][modality], True)]
        rows += [(label, [who] + [pct(m[k]) for k in metrics], ours) for who, m, ours in pairs]
    return table("Whole test sets", note, ["Test set", "Order"] + headers, rows)


# ---------------------------------------------------------------------------------------------- text
def text_section(data, reranker, results):
    sets = [("squad_dev", "SQuAD dev"), ("msmarco_dev", "MS MARCO dev"), ("scifact", "SciFact")]
    examples, moves = [], []
    for k, (name, label) in enumerate(sets):
        ev = json.load(open(os.path.join(data, "text", "eval", f"{name}.json")))
        passages, queries = ev["passages"], ev["queries"]

        def show(q, top, order, s, right, before, after):
            row = lambda i, score=None: {"text": cut(passages[top[i]], 170), "match": top[i] in right,  # noqa: E731
                                         **({} if score is None else {"score": round(float(score), 2)})}
            return {"query": queries[q], "set": label, "n": len(top), "rank_before": before, "rank_after": after,
                    "before": [row(i) for i in range(len(top))], "after": [row(int(i), s[i]) for i in order]}

        found, m = walk(len(queries), lambda q: ev["bm25"][q],
                        lambda q: {int(d) for d, g in ev["relevant"][q].items() if g > 0},
                        lambda q, c: reranker.score(queries[q], [passages[d] for d in c]), show, N_TALLY["text"] // 3)
        examples.append(found[0])
        moves += m
        print(f"  text/{name}: {len(m)} queries counted", flush=True)
    acc = [tally(moves, "BM25 (keyword search)"),
           benchmark_table(results, "text", sets, ["recall@1", "recall@5", "mrr@10"], ["Right first", "Right in top 5", "MRR@10"],
                           "The reranker reorders BM25's top 100.")]
    return examples, moves, acc


# ---------------------------------------------------------------------------------------------- media
def media_section(data, modality, reranker, results):
    z = np.load(os.path.join(data, modality, "test.npz"))
    store = MediaListwiseData(os.path.join(data, modality, "test.npz"), ex._NoTok(),
                              image_size=96 if modality == "image" else None, cfg=reranker.cfg).media
    captions, owner, topk = z["captions"], z["media_of_caption"], z["topk"]
    rows = load_jsonl(os.path.join(EMBEDDER_DIR, "data", modality, "test.jsonl"))
    files = {}

    if modality == "image":
        from PIL import Image
        zips = ex.hub_file("nlphuji/flickr30k", "*.zip")
        zf = zipfile.ZipFile(zips[0]) if zips else None
        index = {os.path.basename(n): n for n in zf.namelist()} if zf else {}

        def media(m):
            if m not in files:
                f = rows[m]["file"]
                img = Image.open(io.BytesIO(zf.read(index[f]))) if f in index else Image.fromarray(store.get([m])[0])
                files[m] = {"img": ex.save_thumb(img, f"flickr_{os.path.splitext(f)[0]}", 192), "alt": rows[m]["captions"][0]}
            return files[m]
    else:
        import pyarrow.parquet as pq
        import soundfile as sf

        def media(m):
            if m not in files:
                for f in ex.hub_file("CLAPv2/Clotho", "data/test/*.parquet"):
                    names = pq.read_table(f, columns=["index"]).column("index").to_pylist()
                    if rows[m]["id"] in names:
                        raw = pq.read_table(f, columns=["index", "audio"]).slice(names.index(rows[m]["id"]), 1)
                        wav, sr = sf.read(io.BytesIO(raw.to_pylist()[0]["audio"]["bytes"]), dtype="float32", always_2d=True)
                        files[m] = {"audio": ex.write_clip(wav.mean(1), sr, f"clotho_{m}")}
                        break
                else:
                    raise SystemExit("Clotho audio is not in the Hugging Face cache (scripts/prepare_data.py)")
            return files[m]

    def score(c, cands):
        import torch
        x = store.get(cands)
        if modality == "image":
            x = crop_images(x, reranker.cfg.image_size, train=False)
        return reranker.score_media(str(captions[c]), torch.from_numpy(np.ascontiguousarray(x)))

    def show(c, top, order, s, right, before, after):
        row = lambda i, sc=None: {**media(top[i]), "match": top[i] in right,  # noqa: E731
                                  **({} if sc is None else {"score": round(float(sc), 2)})}
        return {"query": str(captions[c]), "n": len(top), "rank_before": before, "rank_after": after,
                "before": [row(i) for i in range(len(top))], "after": [row(int(i), s[i]) for i in order]}

    examples, moves = walk(len(captions), lambda c: [int(m) for m in topk[c]], lambda c: {int(owner[c])}, score, show,
                           N_TALLY[modality])
    sets = ([("test", "Flickr30k"), ("test_coco", "COCO")] if modality == "image" else
            [("test", "Clotho"), ("test_audiocaps", "AudioCaps"), ("test_musiccaps", "MusicCaps")])
    acc = [tally(moves, "tiny-embedder"),
           benchmark_table(results, modality, sets, ["recall@1", "recall@5", "recall@10"], ["Right first", "Right in top 5", "top 10"],
                           "The reranker reorders tiny-embedder's top 50.")]
    print(f"  {modality}: {len(moves)} queries counted", flush=True)
    return examples, moves, acc


STATUS = {
    "text": "This reranker does not work yet: it usually pushes the right answer down. Use the first search without it.",
    "image": "Training only made this one worse, so the published file is the untrained starting point. It keeps "
             "tiny-embedder's order almost unchanged and adds nothing yet.",
    "audio": "Training only made this one worse, so the published file is the untrained starting point. It stays close "
             "to tiny-embedder's order and does not improve it overall.",
}
NOTES = {
    "text": "One question from each test set: the order of BM25 (keyword search), then the same 5 passages reordered, "
            "with the reranker's score. ✓ is the right passage.",
    "image": "A caption, and the 5 photos tiny-embedder found for it. ✓ is the right photo.",
    "audio": "A caption, and the 5 sounds tiny-embedder found for it. Press play to compare. ✓ is the right sound.",
}


# ---------------------------------------------------------------------------------------------- README
def image_figure(examples):
    """Per example: the first search's row of pictures above the reranker's."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig = plt.figure(figsize=(9.5, 4.3 * len(examples)), dpi=140, layout="constrained")
    for sub, q in zip(fig.subfigures(len(examples), 1, squeeze=False)[:, 0], examples):
        sub.suptitle(textwrap.fill(f"“{q['query']}”  (right photo: rank {q['rank_before']} → {q['rank_after']})", 90),
                     fontsize=10)
        axes = sub.subplots(2, q["n"])
        for row, (name, key) in zip(axes, (("first search", "before"), ("reranked", "after"))):
            for j, (a, x) in enumerate(zip(row, q[key])):
                a.imshow(Image.open(os.path.join(DOCS, x["img"])))
                a.set_xticks([])
                a.set_yticks([])
                for s in a.spines.values():
                    s.set_color("#1a8f5a" if x["match"] else "#cccccc")
                    s.set_linewidth(4 if x["match"] else 2)
                if j == 0:
                    a.set_ylabel(name, fontsize=9)
    fig.savefig(os.path.join(README_DIR, "image_rerank.jpg"), facecolor="white", pil_kwargs={"quality": 88})
    plt.close(fig)


def readme_block(out):
    def md(t):
        lines = [f"**{t['title']}**", "", t["note"], "", "| " + " | ".join(t["columns"]) + " |",
                 "|---" * len(t["columns"]) + "|"]
        for r in t["rows"]:
            cells = [r["name"]] + r["cells"]
            lines.append("| " + " | ".join(f"**{c}**" if r["ours"] else c for c in cells) + " |")
        return "\n".join(lines)

    parts = []
    for key, title in (("text", "Text"), ("image", "Pictures"), ("audio", "Sounds")):
        s = out[key]
        parts += [f"### {title}", "", f"> {s['status']}", ""]
        if key == "image":
            parts += ["The green frame is the right photo.", "",
                      '<img src="docs/assets/readme/image_rerank.jpg" alt="photos before and after reranking" width="760">', ""]
        else:
            parts += ["| Query | Right answer's rank, first search | after the reranker | Reranker's first pick |",
                      "|---|---:|---:|---|"]
            for q in s["examples"]:
                top = q["after"][0]
                pick = cut(top["text"], 100) if key == "text" else f"[listen](docs/{top['audio']['mp3']})"
                parts.append(f"| {q['query']} | {q['rank_before']} | {q['rank_after']} | "
                             f"{'✅' if top['match'] else '❌'} {pick} |")
            parts.append("")
        parts += [md(s["accuracy"][0]), "", md(s["accuracy"][1]), ""]
    return "\n".join(parts).rstrip()


def fill_readme(path, body):
    text = open(path, encoding="utf-8").read()
    start, end = "<!-- EXAMPLES -->", "<!-- /EXAMPLES -->"
    if start not in text or end not in text:
        raise SystemExit(f"{path} has no {start} marks")
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1]
    open(path, "w", encoding="utf-8").write(f"{head}{start}\n{body}\n{end}{tail}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--store", default=os.path.expanduser(os.environ.get("TINY_MODELS", "~/.cache/tiny-models")))
    p.add_argument("--device", default="cpu")
    p.add_argument("--readme", default=os.path.join(ROOT, "README.md"))
    args = p.parse_args(argv)

    import torch
    torch.set_grad_enabled(False)
    from tiny_reranker import AudioReranker, ImageReranker, TextReranker
    for folder in (MEDIA, README_DIR):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
    ex.OUT, ex.REL = MEDIA, "assets/showcase"
    results = json.load(open(os.path.join(DOCS, "assets", "results.json")))
    out = {}
    for name, cls in (("text", TextReranker), ("image", ImageReranker), ("audio", AudioReranker)):
        path = ex.find_model(name, args.ckpt_dir, args.store)
        if not path:
            raise SystemExit(f"no finished {name} reranker")
        r = cls.load(path, device=args.device)
        if name == "text":
            examples, moves, acc = text_section(args.data_dir, r, results)
        else:
            examples, moves, acc = media_section(args.data_dir, name, r, results)
        out[name] = {"status": STATUS[name], "examples": examples, "examples_note": NOTES[name], "accuracy": acc}
        print(f"{name}: " + ", ".join(f"{t['name']} {t['cells'][0]}" for t in acc[0]["rows"]), flush=True)
    with open(os.path.join(DOCS, "assets", "showcase.js"), "w", encoding="utf-8") as f:
        f.write("window.SHOWCASE = " + json.dumps(out, ensure_ascii=False) + ";\n")
    image_figure(out["image"]["examples"])
    fill_readme(args.readme, readme_block(out))
    print("-> docs/assets/showcase.js, showcase/, readme/, README.md")


if __name__ == "__main__":
    main()
