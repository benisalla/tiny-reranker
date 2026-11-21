"""
Data for listwise training: every query comes with its positive and a pool of hard negatives.

    text    data/text/<source>/{passages.jsonl, train.jsonl, val.jsonl}      (scripts/prepare_data.py)
            passages.jsonl   one passage string per line
            train.jsonl      {"query": str, "pos": passage index, "negs": [passage index, ...]}   (BM25 negatives)
    image   data/image/{split}_media.npy     (N, 108, 108, 3) uint8 Flickr30k pictures (tiny-embedder's files)
            data/image/{split}.npz           captions (C,), media_of_caption (C,), hard_negs (C, K) / topk (C, K):
                                             media indices from tiny-embedder's top-k for every caption
    audio   data/audio/{split}_media.npy     (N, n_mels, n_frames) float16 Clotho log-mels, normalised and pooled

Token ids are kept in one flat uint16 array + offsets (a Python list of millions of ints would fill the memory).
"""
import hashlib
import json
import os
import random

import numpy as np
import torch


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_image(im, size, stored=108 / 96):
    """
    path / PIL image / uint8 array -> (size, size, 3) uint8, as tiny-embedder tests: shorter side resized to
    stored * size (108 px for 96), then the center square of `size`.
    """
    from PIL import Image
    if isinstance(im, str):
        im = Image.open(im)
    elif isinstance(im, np.ndarray):
        im = Image.fromarray(im.astype(np.uint8))
    im = im.convert("RGB")
    short = round(size * stored)
    w, h = im.size
    k = short / min(w, h)
    im = im.resize((max(short, round(w * k)), max(short, round(h * k))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8)


def crop_images(x, size, train, rng=random):
    """(..., H, W, 3) uint8 stored at 108 px -> (..., size, size, 3): a random square (training) or the center."""
    H, W = x.shape[-3], x.shape[-2]
    if H == size and W == size:
        return x
    top, left = (rng.randrange(H - size + 1), rng.randrange(W - size + 1)) if train else ((H - size) // 2, (W - size) // 2)
    return x[..., top:top + size, left:left + size, :]


class TokenStore:
    """Many token sequences in one flat array. store[i] -> list of ids."""

    def __init__(self, seqs=None, flat=None, offsets=None):
        if seqs is not None:
            lengths = np.array([len(s) for s in seqs], dtype=np.int64)
            offsets = np.concatenate([[0], np.cumsum(lengths)])
            flat = np.fromiter((t for s in seqs for t in s), dtype=np.uint16, count=int(offsets[-1]))
        self.flat, self.offsets = flat, offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.flat[self.offsets[i]:self.offsets[i + 1]].tolist()

    def save(self, path):
        path = str(path)
        np.save(path[:-4] + ".flat.npy", self.flat)
        np.save(path[:-4] + ".offsets.npy", self.offsets)
        open(path, "w").close()  # marker: the two arrays next to it are complete

    @classmethod
    def load(cls, path):
        path = str(path)
        return cls(flat=np.load(path[:-4] + ".flat.npy", mmap_mode="r"), offsets=np.load(path[:-4] + ".offsets.npy"))


def tokenize_cached(tok, texts_fn, cache_path, max_tokens=None):
    """
    encode_many once, then reuse data/.../<name>.<tokenizer hash>.npz (memory-mapped, not loaded).
    texts_fn() returns the texts: only called when the cache does not exist yet.
    """
    key = hashlib.md5(json.dumps(tok.to_dict()["merges"]).encode()).hexdigest()[:10]
    path = f"{cache_path}.{key}.npz"
    if not os.path.exists(path):
        seqs = tok.encode_many(texts_fn())
        if max_tokens:
            seqs = [s[:max_tokens] for s in seqs]
        TokenStore(seqs).save(path)
    return TokenStore.load(path)


class TextListwiseData:
    """
        One source (MS MARCO or SQuAD): queries, passages and BM25 negatives, as token ids.

        b queries, n = 1 + n_negatives candidates, s tokens

        Tensor          Type            Shape        (batch)
        ===========================================================================
        idx             long            (b, n, s)    [CLS] query [SEP] passage [SEP]; candidate 0 = the positive
        target          long            (b,)         zeros
        ===========================================================================
    """

    def __init__(self, folder, split, tok, max_len=192):
        self.tok, self.max_len = tok, max_len
        rows = load_jsonl(os.path.join(folder, f"{split}.jsonl"))
        self.pos = [r["pos"] for r in rows]
        self.negs = [r["negs"] for r in rows]

        def passages():
            with open(os.path.join(folder, "passages.jsonl"), encoding="utf-8") as f:
                return [json.loads(line) for line in f]

        self.passages = tokenize_cached(tok, passages, os.path.join(folder, "passages"), max_tokens=max_len)
        self.queries = tokenize_cached(tok, lambda: [r["query"] for r in rows], os.path.join(folder, f"{split}_queries"), 64)

    def __len__(self):
        return len(self.pos)

    def candidates(self, i, n_negatives, rng):
        negs = self.negs[i]
        if n_negatives is None:
            return [self.pos[i]] + list(negs)
        picked = rng.sample(negs, min(n_negatives, len(negs)))
        while len(picked) < n_negatives:  # few BM25 negatives: fill with random passages
            j = rng.randrange(len(self.passages))
            if j != self.pos[i]:
                picked.append(j)
        return [self.pos[i]] + picked

    def pairs(self, i, cands):
        q = self.queries[i]
        return [self.tok.build_input(q, self.passages[c], self.max_len) for c in cands]

    def batch(self, ix, n_negatives, device, rng=random):
        seqs = [s for i in ix for s in self.pairs(i, self.candidates(i, n_negatives, rng))]
        idx = self.tok.pad(seqs, device)
        return idx.view(len(ix), -1, idx.size(-1)), torch.zeros(len(ix), dtype=torch.long, device=device)


class MixedBatches:
    """Equal parts of every source in each batch."""

    def __init__(self, datasets, batch_size, n_negatives, device, seed=0):
        self.datasets, self.bs, self.k, self.device = datasets, batch_size, n_negatives, device
        self.rng = random.Random(seed)

    def __call__(self):
        idx, tgt = [], []
        share = [self.bs // len(self.datasets) + (j < self.bs % len(self.datasets)) for j in range(len(self.datasets))]
        parts = [d.batch(self.rng.sample(range(len(d)), n), self.k, "cpu", self.rng) for d, n in zip(self.datasets, share)]
        s = max(p[0].size(-1) for p in parts)
        idx = torch.cat([torch.nn.functional.pad(p[0], (0, s - p[0].size(-1))) for p in parts])
        tgt = torch.cat([p[1] for p in parts])
        return idx.to(self.device), tgt.to(self.device)


class MediaListwiseData:
    """
        Captions (queries) and media (candidates) of one split, with each caption's hard negatives.

        b captions, n = 1 + n_negatives media, s caption tokens

        Tensor          Type            Shape        (batch)
        ===========================================================================
        idx             long            (b, s)              [CLS] caption [SEP]
        media           uint8 / float16 (b, n, ...)         image (H, W, 3) or log-mel (n_mels, frames); 0 = positive
        target          long            (b,)                zeros
        ===========================================================================
    """

    def __init__(self, path, tok, max_len=64, image_size=None):
        z = np.load(path, allow_pickle=False)
        self.tok, self.image_size = tok, image_size
        self.media = np.load(path.replace(".npz", "_media.npy"), mmap_mode="r")  # on disk, read per batch
        self.captions = [str(c) for c in z["captions"]]
        self.media_of = z["media_of_caption"].astype(np.int64)  # (C,)
        self.hard_negs = z["hard_negs"].astype(np.int64) if "hard_negs" in z else None  # (C, K)
        self.labels = z["labels"].astype(np.int64) if "labels" in z else None  # (N,) class of each clip, if any
        self.seqs = [tok.build_input(ids, None, max_len) for ids in tok.encode_many(self.captions)]

    def __len__(self):
        return len(self.captions)

    def is_positive(self, i, m):
        """Media m matches caption i (same item, or same class when the captions are class labels)."""
        if self.labels is not None:
            return self.labels[m] == self.labels[self.media_of[i]]
        return m == self.media_of[i]

    def negatives(self, i, k, rng):
        pool = [m for m in (self.hard_negs[i] if self.hard_negs is not None else []) if not self.is_positive(i, m)]
        picked = rng.sample(pool, min(k, len(pool)))
        while len(picked) < k:
            m = rng.randrange(len(self.media))
            if not self.is_positive(i, m) and m not in picked:
                picked.append(m)
        return picked

    def batch(self, ix, n_negatives, device, rng=random):
        cands = [[int(self.media_of[i])] + self.negatives(i, n_negatives, rng) for i in ix]
        idx = self.tok.pad([self.seqs[i] for i in ix], device)
        media = self.media[np.array(cands).ravel()]  # (b * n, ...), read from the memory map
        media = media.reshape(len(ix), -1, *media.shape[1:])  # (b, n, ...)
        if self.image_size:  # one random crop per batch while training (rng is random.Random), the center otherwise
            media = crop_images(media, self.image_size, train=isinstance(rng, random.Random), rng=rng)
        media = torch.from_numpy(np.ascontiguousarray(media))
        return idx, media.to(device), torch.zeros(len(ix), dtype=torch.long, device=device)

    def random_batch(self, batch_size, n_negatives, device, rng=random):
        return self.batch(rng.sample(range(len(self)), min(batch_size, len(self))), n_negatives, device, rng)
