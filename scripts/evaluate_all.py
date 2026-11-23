"""
The benchmark: every trained reranker reorders the candidates of a first stage on held-out data.
Writes docs/assets/results.json (read by the project page, the README and scripts/plot_metrics.py).

    python scripts/evaluate_all.py                          # everything found in checkpoints/
    python scripts/evaluate_all.py --modalities text --max_queries 100

    text    squad_dev, msmarco_dev, scifact: BM25 top-100 (and tiny-embedder top-100 when it is trained), reranked by
            text.pt (tiny-bert init), text_scratch.pt (random init), and the public reference
            cross-encoder/ms-marco-MiniLM-L-6-v2 (if `transformers` is installed). MRR@10, nDCG@10, R@1, R@5, R@100
    image   Flickr30k test and COCO Karpathy 5k test: tiny-embedder top-k reranked by image.pt / image_scratch.pt:
            R@1, R@5, R@10
    audio   same with audio.pt / audio_scratch.pt on Clotho test, AudioCaps test and MusicCaps held-out (music)
    latency ms per query (100 passages, or k media) on MPS and CPU
"""
import argparse
import json
import os
import statistics
import time

import numpy as np
import torch

from tiny_reranker import AudioReranker, ImageReranker, ModelConfig, TextReranker
from tiny_reranker.data import MEDIA_SPLITS, TEST_LABELS, MediaListwiseData, crop_images
from tiny_reranker.embedder import embedder_ready, embedder_stamp, first_stage_topk, load_embedder
from tiny_reranker.metrics import media_metrics, text_metrics
from tiny_reranker.model import count_params

# NO_BERT=1 (tiny-bert not trained yet): the "main" models start from random weights
INIT = "random init" if os.environ.get("NO_BERT") == "1" else "tiny-bert init"

TEXT_SETS = {"squad_dev": "SQuAD dev", "msmarco_dev": "MS MARCO dev (v1.1 subset)", "scifact": "BeIR SciFact"}
NAMES = {
    "bm25": "BM25", "embedder": "tiny-embedder (bi-encoder)",
    "text": f"tiny-reranker · {INIT}", "text_scratch": "tiny-reranker · random init",
    "minilm": "MiniLM-L6 cross-encoder (reference: 22M params, pre-trained BERT + full MS MARCO)",
    "image": "tiny-reranker image · on tiny-embedder", "image_scratch": "tiny-reranker image · random init",
    "audio": "tiny-reranker audio · on tiny-embedder", "audio_scratch": "tiny-reranker audio · random init",
}
REFERENCE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class ReferenceCrossEncoder:
    """The public MiniLM cross-encoder, with the same .score(query, passages) as TextReranker."""

    def __init__(self, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(REFERENCE)
        self.model = AutoModelForSequenceClassification.from_pretrained(REFERENCE).to(device).eval()
        self.device = device

    @torch.no_grad()
    def score(self, query, passages):
        out = []
        for i in range(0, len(passages), 128):
            p = passages[i:i + 128]
            enc = self.tok([query] * len(p), p, truncation=True, max_length=256, padding=True, return_tensors="pt")
            out.append(self.model(**enc.to(self.device)).logits[:, 0].float().cpu())
        return torch.cat(out).numpy()

    def params(self):
        return sum(p.numel() for p in self.model.parameters())


def load_text_rerankers(ckpt_dir, device, reference=True):
    out = {}
    for name in ("text", "text_scratch"):
        path = os.path.join(ckpt_dir, f"{name}.pt")
        if os.path.exists(path):
            out[name] = TextReranker.load(path, device)
    if reference:
        try:
            out["minilm"] = ReferenceCrossEncoder(device)
        except Exception as e:  # not installed / offline
            print(f"  reference cross-encoder skipped: {e}")
    return out


def text_embedder_topk(ev, k, cache):
    if os.path.exists(cache):
        return np.load(cache)
    emb = load_embedder("text")
    P = emb.encode_passages(ev["passages"]) if hasattr(emb, "encode_passages") else emb.encode(ev["passages"])
    Q = emb.encode_queries(ev["queries"]) if hasattr(emb, "encode_queries") else emb.encode(ev["queries"])
    top = first_stage_topk(np.asarray(Q, np.float32), np.asarray(P, np.float32), k)
    np.save(cache, top)
    return top


def eval_text(args, out):
    rerankers = load_text_rerankers(args.ckpt_dir, args.device, not args.no_reference)
    print(f"text rerankers: {list(rerankers)}")
    for name in args.text_sets.split(","):
        path = os.path.join(args.data_dir, "text", "eval", f"{name}.json")
        if not os.path.exists(path):
            continue
        ev = json.load(open(path))
        n = min(args.max_queries or len(ev["queries"]), len(ev["queries"]))
        relevant = [{int(d): g for d, g in r.items()} for r in ev["relevant"][:n]]
        stages = {"bm25": [list(t[:args.k]) for t in ev["bm25"][:n]]}
        if embedder_ready("text"):
            top = text_embedder_topk(ev, args.k, path.replace(".json", f".embedder_{embedder_stamp('text')}_top100.npy"))
            stages["embedder"] = [list(map(int, t[:args.k])) for t in top[:n]]
        res = {"label": TEXT_SETS.get(name, name), "queries": n, "passages": len(ev["passages"]), "k": args.k,
               "first_stage": {s: text_metrics(c, relevant) for s, c in stages.items()}, "reranked": {}}
        for m, r in rerankers.items():
            t0 = time.time()
            ranked = {s: [] for s in stages}
            for qi in range(n):
                union = sorted({d for c in stages.values() for d in c[qi]})
                sc = dict(zip(union, r.score(ev["queries"][qi], [ev["passages"][d] for d in union])))
                for s, c in stages.items():
                    ranked[s].append(sorted(c[qi], key=lambda d: -sc[d]))
            for s in stages:
                res["reranked"].setdefault(s, {})[m] = text_metrics(ranked[s], relevant)
            print(f"  {name} {m}: " + ", ".join(f"{s} MRR@10 {res['first_stage'][s]['mrr@10']:.3f} -> "
                                               f"{res['reranked'][s][m]['mrr@10']:.3f}" for s in stages)
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        out.setdefault("text", {})[name] = res
    return rerankers


def load_test_media(path, modality, cfg=None):
    """Test media as a reranker with config `cfg` reads them: the center of tiny-embedder's 108 px pictures, or the
    log-mels (normalised and pooled as cfg says, its first window), read from tiny-embedder's files."""
    size = (cfg or ModelConfig()).image_size
    data = MediaListwiseData(path, _NoTok(), image_size=size if modality == "image" else None, cfg=cfg)
    media = data.media.get(np.arange(len(data.media)))
    if modality == "image":
        media = crop_images(media, size, train=False)
    return torch.from_numpy(np.ascontiguousarray(media))


_MEDIA = {}


def media_for(path, modality, reranker):
    """load_test_media with the reranker's own config (an embedder-based audio reranker reads 10.24 s, unpooled)."""
    key = (path, json.dumps(reranker.cfg.to_dict(), sort_keys=True))
    if key not in _MEDIA:
        _MEDIA[key] = load_test_media(path, modality, reranker.cfg)
    return _MEDIA[key]


class _NoTok:
    """Captions are not tokenized when only the media are read."""

    def encode_many(self, texts, workers=4):
        return [[] for _ in texts]

    def build_input(self, ids, _, max_len):
        return ids


def media_sets(data_dir, modality):
    """(split file, key, label) of every prepared test set of a modality: test.npz first (Flickr30k / Clotho)."""
    out = []
    for split in MEDIA_SPLITS[modality]:
        if split.startswith("test") and os.path.exists(os.path.join(data_dir, modality, f"{split}.npz")):
            label = TEST_LABELS[split][modality] if isinstance(TEST_LABELS[split], dict) else TEST_LABELS[split]
            out.append((split, f"{modality}/{split}", label))
    return out


def audio_config(data_dir):
    cfg = ModelConfig(modality="audio")
    stats = os.path.join(data_dir, "audio", "stats.json")
    if os.path.exists(stats):
        s = json.load(open(stats))
        cfg.mel_mean, cfg.mel_std = s["mel_mean"], s["mel_std"]
    return cfg


def eval_media(args, modality, out):
    cls = ImageReranker if modality == "image" else AudioReranker
    rerankers = {}
    for split, key, label in media_sets(args.data_dir, modality):
        path = os.path.join(args.data_dir, modality, f"{split}.npz")
        z = np.load(path)
        if "topk" not in z:
            print(f"  {key}: no tiny-embedder top-k yet (prepare_data.py --mine): skipped")
            continue
        captions = [str(c) for c in z["captions"]]
        media_of = z["media_of_caption"]
        labels = z["labels"] if "labels" in z else None
        topk = z["topk"][:, :args.media_k]  # the embedder's ranking of every test medium for every caption
        n = min(args.max_queries or len(captions), len(captions))

        def rel(i):
            if labels is not None:  # captions are class descriptions: every clip of the class is relevant
                return {int(m): 1 for m in np.nonzero(labels == labels[media_of[i]])[0]}
            return {int(media_of[i]): 1}

        relevant = [rel(i) for i in range(n)]
        res = {"label": label, "queries": n, "media": len(z["media_file"]), "k": int(topk.shape[1]),
               "first_stage": {"embedder": media_metrics([list(map(int, t)) for t in topk[:n]], relevant)},
               "reranked": {}}
        for name in (modality, f"{modality}_scratch"):
            p = os.path.join(args.ckpt_dir, f"{name}.pt")
            if not os.path.exists(p):
                continue
            r = rerankers.get(name) or cls.load(p, args.device)
            rerankers[name] = r
            media = media_for(path, modality, r)
            ranked = []
            for i in range(n):
                c = topk[i]
                s = r.score_media(captions[i], media[torch.from_numpy(c.astype(np.int64))])
                ranked.append([int(c[j]) for j in np.argsort(-s, kind="stable")])
            res["reranked"][name] = media_metrics(ranked, relevant)
            print(f"  {key} {name}: R@1 {res['first_stage']['embedder']['recall@1']:.3f} -> "
                  f"{res['reranked'][name]['recall@1']:.3f}", flush=True)
        out.setdefault("media", {})[key] = res
        if split == "test":
            out[modality] = res  # the page's first table of the modality (Flickr30k / Clotho)
    return rerankers


def latency(args, out):
    """Median ms to rerank one query's candidates, batched in one call, per device."""
    ev_path = os.path.join(args.data_dir, "text", "eval", "msmarco_dev.json")
    lat = {}
    for device in args.latency_devices.split(","):
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        jobs = {}
        if os.path.exists(ev_path):
            ev = json.load(open(ev_path))
            for name, r in load_text_rerankers(args.ckpt_dir, device, not args.no_reference).items():
                jobs[name] = (lambda r=r, ev=ev: [(ev["queries"][q], [ev["passages"][d] for d in ev["bm25"][q][:100]])
                                                   for q in range(12)], r.score, 100)
        for modality, cls in (("image", ImageReranker), ("audio", AudioReranker)):
            path = os.path.join(args.data_dir, modality, "test.npz")
            for name in (modality, f"{modality}_scratch"):
                p = os.path.join(args.ckpt_dir, f"{name}.pt")
                if os.path.exists(p) and os.path.exists(path) and "topk" in np.load(path):
                    z = np.load(path)
                    r = cls.load(p, device)
                    media, caps, topk = media_for(path, modality, r), z["captions"], z["topk"][:, :args.media_k]
                    jobs[name] = (lambda media=media, caps=caps, topk=topk: [
                        (str(caps[i]), media[torch.from_numpy(topk[i].astype(np.int64))]) for i in range(12)],
                        r.score_media, int(topk.shape[1]))
        for name, (make, fn, k) in jobs.items():
            items = make()
            fn(*items[0]), fn(*items[1])  # warm up
            ts = []
            for q, c in items[2:]:
                if device == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                fn(q, c)
                ts.append((time.perf_counter() - t0) * 1000)
            lat.setdefault(name, {"candidates": k})[device] = statistics.median(ts)
            print(f"  latency {name} {device}: {lat[name][device]:.1f} ms / query ({k} candidates)", flush=True)
    out["latency"] = lat


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out", default="docs/assets/results.json")
    p.add_argument("--modalities", default="text,image,audio")
    p.add_argument("--text_sets", default=",".join(TEXT_SETS))
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--media_k", type=int, default=50)
    p.add_argument("--max_queries", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--latency_devices", default="mps,cpu")
    p.add_argument("--no_reference", action="store_true")
    p.add_argument("--no_latency", action="store_true")
    args = p.parse_args(argv)
    if args.device == "auto":
        args.device = "mps" if torch.backends.mps.is_available() else "cpu"

    out = json.load(open(args.out)) if os.path.exists(args.out) else {}  # keep what is not re-measured
    models = out.get("models", {})
    mods = args.modalities.split(",")
    if "text" in mods:
        for name, r in eval_text(args, out).items():
            models[name] = {"params": r.params() if name == "minilm" else count_params(r.model)}
    for m in ("image", "audio"):
        if m in mods:
            for name, r in eval_media(args, m, out).items():
                models[name] = {"params": count_params(r.model)}
    if not args.no_latency:
        latency(args, out)
    out["models"], out["names"] = models, NAMES
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
