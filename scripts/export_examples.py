"""
Examples for the website -> docs/assets/examples/ (small thumbnails and clips) + docs/assets/examples.{json,js}.

    python scripts/export_examples.py                 # data samples, + the reranked order of every finished model
    python scripts/export_examples.py --no-models     # data samples only

Always exported, from the prepared test data (scripts/prepare_data.py, never trained on):
    text    one query of each text test set (SQuAD dev, MS MARCO dev, SciFact) with BM25's real top-5 and the right
            passage marked. The query is the first of a fixed random draw whose right passage is in BM25's top-5 but
            not first: a case the reranker is there to fix.
    image   2 Flickr30k test captions, each with 4 candidate pictures
    audio   2 Clotho test captions, each with 4 candidate clips (the first 6 s, 16 kHz mono, OGG Vorbis + MP3)
            Candidates = tiny-embedder's top-4 when its model has mined data/<modality>/test.npz ("topk"), else the
            right one + 3 other test media drawn at random, in a random order (said so on the page).

The reranked order is added only for a finished model: checkpoints/<name>.pt next to checkpoints/<name>.DONE, or
the model store ($TINY_MODELS, default ~/.cache/tiny-models)/tiny-reranker/<name>.pt. It is computed here on the CPU
(seconds) over the candidates shown. Without a model the page says "model results appear here after training";
nothing is ever made up.

Pictures and audio: tiny-embedder's data (same splits) and the Hugging Face cache its prepare_data.py filled.
"""
import argparse
import datetime
import glob
import io
import json
import os
import random
import shutil
import sys
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from tiny_reranker.data import load_jsonl  # noqa: E402
from tiny_reranker.embedder import EMBEDDER_DIR  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(DOCS, "assets", "examples")
REL = "assets/examples"
HF = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
TEXT_SETS = [("squad_dev", "SQuAD dev"), ("msmarco_dev", "MS MARCO dev"), ("scifact", "SciFact")]
N_MEDIA_QUERIES, N_CANDIDATES, CLIP_SECONDS, SR, THUMB = 2, 4, 6, 16000, 160


def find_model(name, ckpt_dir, store):
    """A finished checkpoint: checkpoints/<name>.pt with its .DONE marker, else the model store. None if neither."""
    local = os.path.join(ckpt_dir, f"{name}.pt")
    if os.path.exists(local) and os.path.exists(os.path.join(ckpt_dir, f"{name}.DONE")):
        return local
    published = os.path.join(store, "tiny-reranker", f"{name}.pt")
    return published if os.path.exists(published) else None


def hub_file(repo, pattern):
    root = os.path.join(HF, "datasets--" + repo.replace("/", "--"), "snapshots")
    return sorted(glob.glob(os.path.join(root, "*", pattern)))


# ---------------------------------------------------------------------------------------------- text
def text_examples(data, reranker, k=5, chars=360):
    out = []
    for name, label in TEXT_SETS:
        ev = json.load(open(os.path.join(data, "text", "eval", f"{name}.json")))
        order = list(range(len(ev["queries"])))
        random.Random(0).shuffle(order)
        for qi in order:  # the first query whose right passage BM25 puts in its top-k, but not first
            top, rel = ev["bm25"][qi][:k], {int(d) for d, g in ev["relevant"][qi].items() if g > 0}
            if top and top[0] not in rel and rel & set(top):
                break
        item = {"dataset": label, "query": ev["queries"][qi], "n_passages": len(ev["passages"]),
                "bm25": [{"text": ev["passages"][d][:chars], "match": d in rel} for d in top]}
        if reranker:
            ranked = reranker.rerank(ev["queries"][qi], [ev["passages"][d] for d in top])
            item["reranked"] = [{"bm25_rank": i + 1, "score": round(s, 3)} for i, s in ranked]
        out.append(item)
        print(f"  text/{name}: query {qi}, right passage at BM25 rank {[d in rel for d in top].index(True) + 1}")
    return out


# ---------------------------------------------------------------------------------------------- media
def save_thumb(img, name, size=THUMB):
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.LANCZOS)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    img.crop((left, top, left + size, top + size)).save(os.path.join(OUT, name + ".webp"), "WEBP", quality=72, method=6)
    return f"{REL}/{name}.webp"


def write_clip(wav, sr, name):
    """Float mono waveform -> the first CLIP_SECONDS at 16 kHz, OGG Vorbis + MP3 (Safari). Returns {ogg, mp3}."""
    import soundfile as sf

    from tiny_reranker.audio import resample
    x = resample(wav, sr, SR)[: SR * CLIP_SECONDS].copy()
    x = x / max(float(np.abs(x).max()), 1e-6) * 0.89
    fade = min(len(x), SR // 20)
    x[-fade:] *= np.linspace(1, 0, fade)
    out = {"seconds": round(len(x) / SR, 1)}
    for ext, fmt, sub in (("ogg", "OGG", "VORBIS"), ("mp3", "MP3", "MPEG_LAYER_III")):
        try:
            sf.write(os.path.join(OUT, f"{name}.{ext}"), x, SR, format=fmt, subtype=sub)
            out[ext] = f"{REL}/{name}.{ext}"
        except Exception as e:
            print(f"  {name}.{ext}: {e}")
    if "ogg" not in out and "mp3" not in out:
        sf.write(os.path.join(OUT, f"{name}.wav"), x, SR, subtype="PCM_16")
        out["wav"] = f"{REL}/{name}.wav"
    return out


def candidates(z, n, rng):
    """(caption index, candidate media) for n test captions: tiny-embedder's top-4 if mined, else right + 3 random."""
    mined = "topk" in z.files
    caps = list(range(len(z["captions"])))
    rng.shuffle(caps)
    out = []
    for c in caps[:n]:
        right = int(z["media_of_caption"][c])
        if mined:
            cand = [int(m) for m in z["topk"][c][:N_CANDIDATES]]
        else:
            others = [m for m in rng.sample(range(int(z["media_of_caption"].max()) + 1), N_CANDIDATES + 1) if m != right]
            cand = others[:N_CANDIDATES - 1] + [right]
            rng.shuffle(cand)
        out.append((c, right, cand))
    return out, mined


class _NoTok:
    """Captions are not tokenized when only the media are read."""

    def encode_many(self, texts, workers=4):
        return [[] for _ in texts]

    def build_input(self, ids, _, max_len):
        return ids


def media_examples(data, modality, reranker, device):
    z = np.load(os.path.join(data, modality, "test.npz"))
    picks, mined = candidates(z, N_MEDIA_QUERIES, random.Random(0))
    rows = load_jsonl(os.path.join(EMBEDDER_DIR, "data", modality, "test.jsonl"))  # media i = row i (same order)
    media = {m for _, _, cand in picks for m in cand}
    files = {}
    from tiny_reranker.data import MediaListwiseData
    store = MediaListwiseData(os.path.join(data, modality, "test.npz"), _NoTok(), image_size=96 if modality == "image" else None,
                              cfg=reranker.cfg if reranker else None).media  # tiny-embedder's files, read in place
    if modality == "image":
        from PIL import Image
        small = store
        zips = hub_file("nlphuji/flickr30k", "*.zip")
        zf = zipfile.ZipFile(zips[0]) if zips else None
        index = {os.path.basename(n): n for n in zf.namelist()} if zf else {}
        for m in media:
            f = rows[m]["file"]
            img = Image.open(io.BytesIO(zf.read(index[f]))) if f in index else Image.fromarray(small.get([m])[0])
            files[m] = save_thumb(img, f"flickr_{os.path.splitext(f)[0]}")
    else:
        import pyarrow.parquet as pq
        import soundfile as sf
        want = {rows[m]["id"]: m for m in media}
        for f in hub_file("CLAPv2/Clotho", "data/test/*.parquet"):
            names = pq.read_table(f, columns=["index"]).column("index").to_pylist()
            hit = [j for j, n in enumerate(names) if n in want]
            if hit:
                t = pq.read_table(f, columns=["index", "audio"])
                for j in hit:
                    wav, sr = sf.read(io.BytesIO(t.slice(j, 1).to_pylist()[0]["audio"]["bytes"]), dtype="float32", always_2d=True)
                    files[want[names[j]]] = write_clip(wav.mean(1), sr, f"clotho_{want[names[j]]}")
            if len(files) == len(media):
                break
        if not files:
            print("  Clotho audio not in the Hugging Face cache: clips skipped")
    items = []
    for c, right, cand in picks:
        item = {"caption": str(z["captions"][c]),
                "candidates": [{"media": files.get(m), "match": m == right,
                                **({"seconds_of": rows[m]["seconds"]} if modality == "audio" else {})} for m in cand]}
        if reranker:
            import torch

            from tiny_reranker.data import crop_images
            x = store.get(cand)
            if modality == "image":
                x = crop_images(x, reranker.cfg.image_size, train=False)
            s = reranker.score_media(item["caption"], torch.from_numpy(np.ascontiguousarray(x)))
            item["reranked"] = [{"first_rank": int(i) + 1, "score": round(float(s[i]), 3)} for i in np.argsort(-s, kind="stable")]
        items.append(item)
    print(f"  {modality}: {len(items)} captions x {N_CANDIDATES} candidates ({'tiny-embedder top-4' if mined else 'right + 3 random'})")
    return {"items": items, "first_stage": "tiny-embedder" if mined else "random", "n_media": int(z["media_of_caption"].max()) + 1}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--store", default=os.path.expanduser(os.environ.get("TINY_MODELS", "~/.cache/tiny-models")))
    p.add_argument("--device", default="cpu", help="cpu (default: the GPU may be training), mps, cuda")
    p.add_argument("--no-models", dest="models", action="store_false", help="data samples only")
    p.add_argument("--docs", default=DOCS, help="the site folder (another one for a dry run)")
    args = p.parse_args(argv)

    global OUT
    OUT = os.path.join(args.docs, "assets", "examples")
    import torch
    torch.set_grad_enabled(False)
    from tiny_reranker import AudioReranker, ImageReranker, TextReranker
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    models, rr = {}, {}
    for name, cls in (("text", TextReranker), ("image", ImageReranker), ("audio", AudioReranker)):
        path = find_model(name, args.ckpt_dir, args.store) if args.models else None
        if path:
            rr[name] = cls.load(path, device=args.device)
            models[name] = {"file": os.path.basename(path),
                            "steps": torch.load(path, map_location="cpu", weights_only=False).get("iter_num")}
        print(f"{name} reranker: {path or 'not trained yet (data samples only)'}")

    out = {"generated": datetime.date.today().isoformat(), "models": models,
           "text": text_examples(args.data_dir, rr.get("text")),
           "image": media_examples(args.data_dir, "image", rr.get("image"), args.device),
           "audio": media_examples(args.data_dir, "audio", rr.get("audio"), args.device)}
    path = os.path.join(args.docs, "assets", "examples.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(path.replace(".json", ".js"), "w", encoding="utf-8") as f:  # the page reads it without a server too
        f.write("window.EXAMPLES = " + json.dumps(out, ensure_ascii=False) + ";\n")
    size = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"-> {path} (+ .js), {OUT}/: {len(os.listdir(OUT))} files, {size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
