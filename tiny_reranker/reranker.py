"""
The public API: load a trained reranker, give it a query and candidates, get them back best first.

    from tiny_reranker import TextReranker, ImageReranker, AudioReranker

    r = TextReranker.load("checkpoints/text.pt")
    r.rerank("who wrote hamlet?", passages, top_k=5)        # -> [(index, score), ...] best first
    r.score(queries, passages)                                # -> (n,) numpy, one score per (query, passage) pair

    ImageReranker.load("checkpoints/image.pt").rerank("a dog runs on the beach", images, top_k=5)
    AudioReranker.load("checkpoints/audio.pt").rerank("rain on a tin roof", audios, top_k=5)

    images: file paths, PIL images or uint8 arrays (H, W, 3); audios: file paths or float waveforms at sample_rate.
"""
import numpy as np
import torch

from tiny_bert.runtime import resolve_device
from tiny_bert.training import autocast

from tiny_reranker.audio import load_audio, log_mel
from tiny_reranker.checkpoint import load_checkpoint


class _Reranker:
    modality = None

    def __init__(self, model, tokenizer, device, batch_size=128):
        assert model.config.modality == self.modality, f"{model.config.modality} checkpoint, not {self.modality}"
        self.model, self.tok, self.device, self.batch_size = model.eval(), tokenizer, device, batch_size
        self.cfg = model.config
        self.ctx = autocast(device)

    @classmethod
    def load(cls, path, device="auto", batch_size=128):
        device = resolve_device(device)
        model, tok, _ = load_checkpoint(path, device)
        return cls(model, tok, device, batch_size)

    @classmethod
    def from_pretrained(cls, name_or_path, device="auto", batch_size=128, revision=None):
        """A Hugging Face Hub repo ("benisalla/tiny-reranker-text") or a folder written by hub.save_pretrained."""
        from tiny_reranker.hub import load_pretrained
        device = resolve_device(device)
        model, tok, _ = load_pretrained(name_or_path, device, revision)
        return cls(model, tok, device, batch_size)

    def rerank(self, query, candidates, top_k=None):
        """-> [(index into candidates, score)], best first, at most top_k."""
        if len(candidates) == 0:
            return []
        s = self.score_candidates(query, candidates)
        order = np.argsort(-s, kind="stable")[:top_k]
        return [(int(i), float(s[i])) for i in order]


class TextReranker(_Reranker):
    modality = "text"

    @torch.no_grad()
    def score(self, queries, passages):
        """Pairs (queries[i], passages[i]) -> (n,) scores (a query string is repeated for every passage)."""
        if isinstance(queries, str):
            queries = [queries] * len(passages)
        assert len(queries) == len(passages)
        q_ids = {q: self.tok.encode(q) for q in set(queries)}
        seqs = [self.tok.build_input(q_ids[q], self.tok.encode(p), self.cfg.max_len) for q, p in zip(queries, passages)]
        out = []
        for i in range(0, len(seqs), self.batch_size):
            idx = self.tok.pad(seqs[i:i + self.batch_size], self.device)
            with self.ctx:
                out.append(self.model.score_pairs(idx).float().cpu())
        return torch.cat(out).numpy()

    def score_candidates(self, query, passages):
        return self.score(query, list(passages))


class _MediaReranker(_Reranker):
    def to_media(self, items):
        raise NotImplementedError

    @torch.no_grad()
    def score_media(self, query, media):
        """media: a ready tensor (n, ...) (uint8 images or log-mels) -> (n,) scores."""
        idx = self.tok.pad([self.tok.build_input(self.tok.encode(query), None, self.cfg.max_len)], self.device)
        out = []
        for i in range(0, len(media), self.batch_size):
            m = media[i:i + self.batch_size].to(self.device)
            with self.ctx:
                out.append(self.model.score_pairs(idx.expand(len(m), -1), m).float().cpu())
        return torch.cat(out).numpy()

    def score_candidates(self, query, items):
        return self.score_media(query, self.to_media(items))


class ImageReranker(_MediaReranker):
    modality = "image"

    def to_media(self, images):
        """paths / PIL images / uint8 arrays -> (n, H, W, 3) uint8 at image_size (center crop, as in testing)."""
        if isinstance(images, torch.Tensor):
            return images
        from tiny_reranker.data import load_image
        return torch.from_numpy(np.stack([load_image(im, self.cfg.image_size) for im in images]))


class AudioReranker(_MediaReranker):
    modality = "audio"

    def to_media(self, audios):
        """paths / float waveforms -> (n, n_mels, frames) log-mel."""
        if isinstance(audios, torch.Tensor):
            return audios
        waves = [load_audio(a, self.cfg.sample_rate) if isinstance(a, str) else np.asarray(a, np.float32) for a in audios]
        return torch.stack([log_mel(w, self.cfg) for w in waves])
