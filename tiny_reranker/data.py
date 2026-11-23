"""
Data for listwise training: every query comes with its positive and a pool of hard negatives.

    text    data/text/<source>/{passages.jsonl, train.jsonl, val.jsonl}      (scripts/prepare_data.py)
            sources: msmarco, squad, nq, gooaq
            passages.jsonl   one passage string per line
            train.jsonl      {"query": str, "pos": passage index, "negs": [passage index, ...]}   (BM25 negatives)
    image   data/image/{split}.npz           captions (C,), media_of_caption (C,), the media table (below),
            audio   data/audio/{split}.npz   hard_negs (C, K) / topk (C, K): media indices from tiny-embedder's top-k
            media table      root (tiny-embedder's data/<modality>), files (F,) its file stems ("train", "coco_train",
                             ...), media_file (N,), media_row (N,): medium i = row media_row[i] of files[media_file[i]]

The pictures and sounds are never copied: MediaStore reads tiny-embedder's memory-mapped files (108 px uint8
pictures, 100 frames / s log-mels) and turns the log-mels into what the audio reranker reads (normalised, 25 frames
/ s, 20 s) per batch. Token ids are kept in one flat uint16 array + offsets (a Python list of millions of ints
would fill the memory); token caches are named by the data file's stamp and the tokenizer's hash.
"""
import hashlib
import json
import os
import random

import numpy as np
import torch


MEDIA_SPLITS = {  # split -> tiny-embedder file stems (its data/<modality>/<stem>.jsonl), read in place
    "image": {"train": ["train", "coco_train"], "val": ["val", "coco_val"], "test": ["test"], "test_coco": ["coco_test"]},
    "audio": {"train": ["train", "audiocaps_train", "macs_train", "wavtext5k_train", "musiccaps_train",
                        "songdescriber_train"],
              "val": ["val", "audiocaps_val"], "test": ["test"], "test_audiocaps": ["audiocaps_test"],
              "test_musiccaps": ["musiccaps_test"]},
}
TEST_LABELS = {"test": {"image": "Flickr30k test", "audio": "Clotho test"}, "test_coco": "COCO test (Karpathy 5k)",
               "test_audiocaps": "AudioCaps test", "test_musiccaps": "MusicCaps held-out 15% (music)"}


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


def data_stamp(*paths):
    """A short id of data files (name, size, modification time): a cache made from other files is not reused."""
    key = [(os.path.basename(str(p)), os.path.getsize(p), os.stat(p).st_mtime_ns) for p in paths]
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:8]


def tokenize_cached(tok, texts_fn, cache_path, max_tokens=None, source=None):
    """
    encode_many once, then reuse data/.../<name>[.<data stamp>].<tokenizer hash>.npz (memory-mapped, not loaded).
    texts_fn() returns the texts: only called when the cache does not exist yet. source: the file the texts come
    from (its stamp goes in the name: new data, new cache).
    """
    key = hashlib.md5(json.dumps(tok.to_dict()["merges"]).encode()).hexdigest()[:10]
    path = f"{cache_path}.{data_stamp(source)}.{key}.npz" if source else f"{cache_path}.{key}.npz"
    if not os.path.exists(path):
        seqs = tok.encode_many(texts_fn(), workers=4)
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

        self.passages = tokenize_cached(tok, passages, os.path.join(folder, "passages"), max_tokens=max_len,
                                        source=os.path.join(folder, "passages.jsonl"))
        self.queries = tokenize_cached(tok, lambda: [r["query"] for r in rows], os.path.join(folder, f"{split}_queries"), 64,
                                       source=os.path.join(folder, f"{split}.jsonl"))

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


def parse_mix(spec):
    """ "msmarco:0.4,nq:0.2" -> {"msmarco": 0.4, "nq": 0.2}; a name without weight counts 1 (equal parts)."""
    out = {}
    for part in filter(None, (p.strip() for p in str(spec).split(","))):
        name, _, w = part.partition(":")
        out[name.strip()] = float(w) if w else 1.0
    return out


class MixtureSampler:
    """
        How many queries of a batch each source gives: floor(b * p) each, the rest by systematic sampling on the
        fractional parts, so every source gets b * p queries on average exactly. Sources without data are dropped
        and the weights renormalised; `held_out` names can never be part of a mixture.
    """

    def __init__(self, sizes, weights=None, held_out=()):
        sizes = {s: int(n) for s, n in sizes.items() if n > 0}
        assert not set(sizes) & set(held_out), f"held-out set(s) in a training mixture: {sorted(set(sizes) & set(held_out))}"
        assert sizes, "no training data"
        w = {s: float(weights[s]) for s in sizes if weights and weights.get(s, 0) > 0} or \
            {s: n / sum(sizes.values()) for s, n in sizes.items()}
        self.sources = sorted(w)
        self.p = np.array([w[s] for s in self.sources]) / sum(w.values())

    @property
    def weights(self):
        return dict(zip(self.sources, self.p.tolist()))

    def counts(self, b, rng=random):
        exact = b * self.p
        base = np.floor(exact).astype(int)
        r = b - int(base.sum())
        if r > 0:
            edges, u = np.cumsum(exact - base), rng.random()
            for k in range(r):
                base[min(int(np.searchsorted(edges, u + k, side="right")), len(base) - 1)] += 1
        return {s: int(n) for s, n in zip(self.sources, base) if n > 0}


class MixedBatches:
    """Each batch takes queries from every source by the mixture weights (equal parts without weights)."""

    def __init__(self, datasets, batch_size, n_negatives, device, seed=0, weights=None):
        self.datasets = datasets if isinstance(datasets, dict) else {str(k): d for k, d in enumerate(datasets)}
        self.bs, self.k, self.device = batch_size, n_negatives, device
        self.rng = random.Random(seed)
        names = list(self.datasets)
        self.sampler = MixtureSampler({n: len(d) for n, d in self.datasets.items()},
                                      weights or {n: 1.0 for n in names})

    def __call__(self):
        parts = [self.datasets[s].batch(self.rng.sample(range(len(self.datasets[s])), n), self.k, "cpu", self.rng)
                 for s, n in self.sampler.counts(self.bs, self.rng).items()]
        s = max(p[0].size(-1) for p in parts)
        idx = torch.cat([torch.nn.functional.pad(p[0], (0, s - p[0].size(-1))) for p in parts])
        tgt = torch.cat([p[1] for p in parts])
        return idx.to(self.device), tgt.to(self.device)


class MediaStore:
    """
        The media of a split, read from tiny-embedder's prepared files (never copied).

        image   files[f].npy: uint8 (n, 108, 108, 3)            -> get(ids): uint8 (len(ids), 108, 108, 3)
        audio   files[f]_mel.npy + files[f].jsonl (offset, frames): log-mels at 100 frames / s
                                                                 -> get(ids): float16 (len(ids), n_mels, n_frames),
                normalised and pooled like log_mel() (cfg); while training, a random window of a longer clip
    """

    def __init__(self, root, files, media_file, media_row, modality, cfg=None):
        self.root, self.files, self.modality, self.cfg = root, [str(f) for f in files], modality, cfg
        self.media_file, self.media_row = np.asarray(media_file, np.int64), np.asarray(media_row, np.int64)
        self._arrays, self._clips = {}, {}

    def __len__(self):
        return len(self.media_file)

    def array(self, f):
        if f not in self._arrays:
            name = self.files[f] + (".npy" if self.modality == "image" else "_mel.npy")
            self._arrays[f] = np.load(os.path.join(self.root, name), mmap_mode="r")
            if self.modality == "audio":
                rows = load_jsonl(os.path.join(self.root, self.files[f] + ".jsonl"))
                self._clips[f] = np.array([(r["offset"], r["frames"]) for r in rows], dtype=np.int64)
        return self._arrays[f]

    def get(self, ids, train=False, rng=random):
        ids = np.asarray(ids, np.int64).ravel()
        if self.modality == "image":
            return np.stack([self.array(self.media_file[i])[self.media_row[i]] for i in ids])
        from tiny_reranker.audio import pool_and_fit
        cfg, out = self.cfg, []
        span = cfg.n_frames * cfg.time_pool  # raw frames of one reranker input
        for i in ids:
            f = self.media_file[i]
            mel = self.array(f)
            off, n = self._clips[f][self.media_row[i]]
            start = rng.randrange(n - span + 1) if train and n > span else 0
            x = np.asarray(mel[off + start:off + min(n, start + span)], dtype=np.float32).T  # (n_mels, T)
            out.append(pool_and_fit(x, cfg).numpy().astype(np.float16))
        return np.stack(out)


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

    def __init__(self, path, tok, max_len=64, image_size=None, cfg=None, root=None):
        z = np.load(path, allow_pickle=False)
        self.tok, self.image_size = tok, image_size
        modality = "image" if image_size else "audio"
        if root is None:  # where prepare_data.py found tiny-embedder's files, else its clone ($TINY_EMBEDDER)
            from tiny_reranker.embedder import EMBEDDER_DIR
            root = str(z["root"]) if os.path.isdir(str(z["root"])) else os.path.join(EMBEDDER_DIR, "data", modality)
        self.media = MediaStore(root, z["files"], z["media_file"], z["media_row"], modality, cfg)
        self.captions = [str(c) for c in z["captions"]]
        self.media_of = z["media_of_caption"].astype(np.int64)  # (C,)
        self.hard_frac = 1.0  # share of the negatives taken from hard_negs (training sets it from cfg.hard_negatives)
        self.hard_negs = z["hard_negs"].astype(np.int64) if "hard_negs" in z else None  # (C, K)
        self.topk = z["topk"].astype(np.int64) if "topk" in z else None  # (C, K) test: the first stage's ranking
        self.labels = z["labels"].astype(np.int64) if "labels" in z else None  # (N,) class of each clip, if any
        self.seqs = [tok.build_input(ids, None, max_len) for ids in tok.encode_many(self.captions, workers=4)]

    def __len__(self):
        return len(self.captions)

    def is_positive(self, i, m):
        """Media m matches caption i (same item, or same class when the captions are class labels)."""
        if self.labels is not None:
            return self.labels[m] == self.labels[self.media_of[i]]
        return m == self.media_of[i]

    def negatives(self, i, k, rng):
        pool = [m for m in (self.hard_negs[i] if self.hard_negs is not None else []) if not self.is_positive(i, m)]
        picked = rng.sample(pool, min(round(k * self.hard_frac), len(pool)))  # the rest: random media
        while len(picked) < k:
            m = rng.randrange(len(self.media))
            if not self.is_positive(i, m) and m not in picked:
                picked.append(m)
        return picked

    def batch(self, ix, n_negatives, device, rng=random):
        cands = [[int(self.media_of[i])] + self.negatives(i, n_negatives, rng) for i in ix]
        idx = self.tok.pad([self.seqs[i] for i in ix], device)
        train = isinstance(rng, random.Random)  # a random crop / window while training, the center / start otherwise
        media = self.media.get(np.array(cands).ravel(), train=train, rng=rng)  # (b * n, ...), from the memory maps
        media = media.reshape(len(ix), -1, *media.shape[1:])  # (b, n, ...)
        if self.image_size:  # one random crop per batch while training, the center otherwise
            media = crop_images(media, self.image_size, train=train, rng=rng)
        media = torch.from_numpy(np.ascontiguousarray(media))
        return idx, media.to(device), torch.zeros(len(ix), dtype=torch.long, device=device)

    def random_batch(self, batch_size, n_negatives, device, rng=random):
        return self.batch(rng.sample(range(len(self)), min(batch_size, len(self))), n_negatives, device, rng)
