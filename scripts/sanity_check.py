"""
Does each reranker learn at all? On the CPU, in seconds: a tiny model (2 layers x 32) per modality overfits one small
listwise batch (4 queries x 8 candidates) of real data from data/ (synthetic if data/ is missing), and must then put
every positive first (chance: 1 / 8).

    python scripts/sanity_check.py
    python scripts/sanity_check.py --steps 150 --modalities text,image,audio
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from tiny_bert import BPETokenizer, ModelConfig as BertConfig, TinyBERT

from tiny_reranker import ModelConfig, build_model
from tiny_reranker.data import MediaListwiseData, load_jsonl

B, K = 4, 7  # queries, negatives per query


def tokenizer_for(texts):
    return BPETokenizer.train(texts * 3, vocab_size=600, workers=1)


def tiny(tok, **cfg):
    torch.manual_seed(0)
    bert = TinyBERT(BertConfig(vocab_size=len(tok), block_size=256, n_layer=2, n_head=4, n_embd=32, drop_rate=0.0))
    return build_model(ModelConfig(**cfg), bert)


def text_batch(data_dir, rng):
    folder = os.path.join(data_dir, "text", "msmarco")
    if os.path.exists(os.path.join(folder, "val.jsonl")):
        rows = load_jsonl(os.path.join(folder, "val.jsonl"))[:B]
        need = sorted({i for r in rows for i in [r["pos"]] + r["negs"][:K]})
        with open(os.path.join(folder, "passages.jsonl"), encoding="utf-8") as f:
            import json
            passages = {i: json.loads(line) for i, line in enumerate(f) if i in set(need)}
        queries = [r["query"] for r in rows]
        cands = [[passages[r["pos"]]] + [passages[i] for i in r["negs"][:K]] for r in rows]
        source = "MS MARCO val (BM25 negatives)"
    else:
        words = "the a cat dog sun rain city river music bread paper glass".split()
        cands = [[" ".join(rng.choices(words, k=12)) for _ in range(K + 1)] for _ in range(B)]
        queries = [c[0].split()[3] + " " + c[0].split()[7] for c in cands]
        source = "synthetic"
    tok = tokenizer_for(queries + [p for c in cands for p in c])
    seqs = [tok.build_input(tok.encode(q), tok.encode(p), 96) for q, c in zip(queries, cands) for p in c]
    idx = tok.pad(seqs).view(B, K + 1, -1)
    return tok, (idx,), source, dict(modality="text", max_len=96)


def media_config(cfg, data_dir):
    """The ModelConfig the media are read with (the audio log-mel normalisation from data/audio/stats.json)."""
    c = ModelConfig(**cfg)
    stats = os.path.join(data_dir, "audio", "stats.json")
    if c.modality == "audio" and os.path.exists(stats):
        s = json.load(open(stats))
        c.mel_mean, c.mel_std = s["mel_mean"], s["mel_std"]
    return c


def media_batch(modality, data_dir, rng):
    path = os.path.join(data_dir, modality, "train.npz")
    if modality == "image":
        cfg = dict(modality="image", max_len=32, image_size=96, patch_size=12)
    else:
        cfg = dict(modality="audio", max_len=32)
    if os.path.exists(path):
        z = np.load(path)
        caps = [str(c) for c in z["captions"][:2000]]
        tok = tokenizer_for(caps[:200])
        data = MediaListwiseData(path, tok, 32, cfg.get("image_size"), cfg=media_config(cfg, data_dir))
        ix = rng.sample(range(len(data)), B)
        idx, media, _ = data.batch(ix, K, "cpu", rng)  # random negatives (tiny-embedder's are mined later)
        return tok, (idx, media), f"{modality} train split (random negatives)", cfg
    caps = ["a dog runs", "rain on a roof", "a red car", "birds sing"]
    tok = tokenizer_for(caps)
    idx = tok.encode_batch(caps, max_len=32)
    c = ModelConfig(**cfg)
    shape = (B, K + 1, 96, 96, 3) if modality == "image" else (B, K + 1, c.n_mels, c.n_frames)
    media = torch.randint(0, 256, shape, dtype=torch.uint8) if modality == "image" else torch.randn(shape)
    return tok, (idx, media), "synthetic", cfg


def top1(model, args):
    model.eval()
    with torch.no_grad():
        s, _ = model(*args)
    model.train()
    return (s.argmax(-1) == 0).float().mean().item()


def check(modality, data_dir, steps, lr):
    rng = random.Random(0)
    t0 = time.time()
    tok, args, source, cfg = text_batch(data_dir, rng) if modality == "text" else media_batch(modality, data_dir, rng)
    model = tiny(tok, **cfg).train()
    before = top1(model, args)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    target = torch.zeros(B, dtype=torch.long)
    for _ in range(steps):
        _, loss = model(*args, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = top1(model, args)
    ok = after == 1.0 and loss.item() < 0.1
    print(f"{modality:5s} | {source:32s} | positive ranked first: {before:.2f} -> {after:.2f} (chance {1 / (K + 1):.2f}) | "
          f"loss {loss.item():.3f} | {time.time() - t0:.0f}s | {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--modalities", default="text,image,audio")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--learning_rate", type=float, default=3e-3)
    args = p.parse_args()
    torch.set_num_threads(4)
    results = [check(m, args.data_dir, args.steps, args.learning_rate) for m in args.modalities.split(",")]
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
