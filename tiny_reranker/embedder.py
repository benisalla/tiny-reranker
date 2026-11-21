"""
First stage from tiny-embedder (github.com/benisalla/tiny-embedder), imported from a local clone
(~/personal/tiny-embedder by default, or $TINY_EMBEDDER) without installing it or writing into it. Its finished models
are read from <clone>/checkpoints (or $TINY_EMBEDDER_CKPT: QUICK=1 points it at the quick run's checkpoints).

    first_stage_topk(query_vecs, cand_vecs, k)   cosine top-k (the embedder's vectors are L2-normalised)
"""
import os
import sys

import numpy as np

EMBEDDER_DIR = os.path.expanduser(os.environ.get("TINY_EMBEDDER", "~/personal/tiny-embedder"))


def embedder_ckpt_dir():
    return os.path.expanduser(os.environ.get("TINY_EMBEDDER_CKPT", os.path.join(EMBEDDER_DIR, "checkpoints")))


def embedder_ready(modality):
    return os.path.exists(os.path.join(embedder_ckpt_dir(), f"{modality}.DONE"))


def embedder_stamp(modality):
    """A short id of the embedder checkpoint (path, size, time): cached first-stage rankings are per checkpoint."""
    import hashlib
    path = os.path.join(embedder_ckpt_dir(), f"{modality}.pt")
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.abspath(path)}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:8]


def import_embedder():
    sys.dont_write_bytecode = True  # no __pycache__ inside the other repo
    if EMBEDDER_DIR not in sys.path:
        sys.path.insert(0, EMBEDDER_DIR)
    import tiny_embedder
    return tiny_embedder


def load_embedder(modality, device="auto"):
    te = import_embedder()
    cls = {"text": "TextEmbedder", "image": "ImageEmbedder", "audio": "AudioEmbedder"}[modality]
    path = os.path.join(embedder_ckpt_dir(), f"{modality}.pt")
    return getattr(te, cls).load(path, device=device)


def first_stage_topk(Q, C, k, chunk=1024):
    """Q (q, d), C (n, d) L2-normalised -> (q, k) indices of the best candidates, best first."""
    k = min(k, len(C))
    out = []
    for i in range(0, len(Q), chunk):
        S = Q[i:i + chunk] @ C.T
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, top, 1), axis=1)
        out.append(np.take_along_axis(top, order, 1))
    return np.concatenate(out)
