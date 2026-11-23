"""
Cross-encoder rerankers. A bi-encoder (tiny-embedder) reads the query and the candidate apart and compares two
vectors; a cross-encoder reads them TOGETHER in one sequence, so every query token can look at every candidate
token. Slower (one forward pass per pair) but much sharper: the second stage after a fast first stage.

    TextCrossEncoder    [CLS] query [SEP] passage [SEP]                      -> TinyBERT -> [CLS] -> Linear -> score
    MediaCrossEncoder   [CLS] patch_1 .. patch_P  caption [SEP]  (ViLT-style, one stream)
                        patches: image squares or log-mel rectangles -> Conv2d (from scratch) + positions + type
                        then the same TinyBERT blocks as the text                -> [CLS] -> Linear -> score

Training is listwise: each query comes with 1 positive and k hard negatives, the scores of the 1 + k candidates
go through a softmax and the loss is -log p(positive).
"""
import json

import torch
import torch.nn as nn
from torch.nn import functional as F

from tiny_bert import TinyBERT, run_blocks

from tiny_reranker.towers import FirstStage, build_tower


def listwise_loss(scores, target=None, mask=None):
    """
        Softmax cross-entropy over the candidates of each query.

        Tensor          Type            Shape
        ===========================================================================
        scores          float           (b, n)          n = 1 positive + k negatives
        target          long            (b,)            index of the positive (default 0)
        mask            bool            (b, n)          False = empty slot (optional)
        ---------------------------------------------------------------------------
        loss            float           ()
        ===========================================================================
    """
    scores = scores.float()
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    if target is None:
        target = torch.zeros(scores.size(0), dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores, target)


def strip_mlm(bert):
    """The masked-word head is not used for reranking (mlm_head stays: it is tied to the token embedding)."""
    for name in ("mlm_transform", "mlm_norm"):
        if hasattr(bert, name):
            delattr(bert, name)
    return bert


class TextCrossEncoder(nn.Module):
    """
        b queries, n candidates per query, s tokens, e embedding size

        Tensor          Type            Shape
        ===========================================================================
        idx             long            (b, n, s)       [CLS] query [SEP] passage [SEP] [PAD]..., or (B, s)
        target          long            (b,)            index of the positive candidate (training)
        ---------------------------------------------------------------------------
        scores          float           (b, n)          one relevance score per pair, or (B,)
        ===========================================================================
    """

    def __init__(self, config, bert):
        super().__init__()
        assert config.modality == "text"
        self.config = config
        self.bert = strip_mlm(bert)
        self.drop = nn.Dropout(bert.config.drop_rate)
        self.head = nn.Linear(bert.config.n_embd, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def score_pairs(self, idx):
        H = self.bert.encode(idx)  # (B, s, e)
        return self.head(self.drop(H[:, 0])).squeeze(-1)  # (B,)

    def forward(self, idx, target=None):
        shape = idx.shape[:-1]
        scores = self.score_pairs(idx.reshape(-1, idx.size(-1))).view(shape)
        loss = listwise_loss(scores, target) if target is not None or (idx.dim() == 3 and self.training) else None
        return scores, loss


class PatchEmbed(nn.Module):
    """
        Cut a picture (or a log-mel spectrogram) into non-overlapping rectangles, one vector per rectangle.
        A Conv2d with stride = kernel size is exactly "flatten each patch, multiply by one matrix".

        Tensor          Type            Shape
        ===========================================================================
        x               float           (B, C, H, W)    image (C=3) or log-mel (C=1, H=n_mels, W=frames)
        ---------------------------------------------------------------------------
        output          float           (B, P, e)       P = (H / ph) * (W / pw), row by row
        ===========================================================================
    """

    def __init__(self, channels, patch, n_patches, n_embd):
        super().__init__()
        self.proj = nn.Conv2d(channels, n_embd, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, n_embd))  # learned 2-D positions, flattened
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2) + self.pos


class MediaCrossEncoder(nn.Module):
    """
        One transformer reads the caption and the media together (ViLT-style single stream):

            [CLS]  m_1 .. m_P  t_1 .. t_T [SEP] [PAD]...
             ^      patches     caption tokens (tiny-bert BPE)
             score = Linear(H[CLS])

        The media come first so the caption padding stays at the end: padding then changes nothing.
        Text tokens start from tiny-bert's embeddings; patch tokens get the patch projection + learned positions
        + a type vector. RoPE runs over the whole joint sequence.

        b queries (captions), n candidate media per query, s caption tokens, P patches

        Tensor          Type            Shape
        ===========================================================================
        idx             long            (b, s)          [CLS] caption [SEP] [PAD]...
        media           uint8 / float   (b, n, C, H, W) images: uint8 RGB; audio: log-mel (b, n, n_mels, frames)
        target          long            (b,)            index of the positive (training)
        ---------------------------------------------------------------------------
        scores          float           (b, n)
        ===========================================================================
    """

    def __init__(self, config, bert):
        super().__init__()
        assert config.modality in ("image", "audio")
        assert bert.config.pos_encoding == "rope", "the joint sequence needs RoPE (no learned text positions)"
        self.config = config
        self.bert = strip_mlm(bert)
        e = bert.config.n_embd
        self.from_embedder = config.media_init == "embedder"
        if self.from_embedder:  # tiny-embedder's trained tower gives the media tokens (init_model loads its weights)
            t = json.loads(config.tower)
            self.tower = build_tower(config.modality, t)
            self.media_proj = nn.Linear(t["enc_embd"], e, bias=False)
            with torch.no_grad():
                if t["enc_embd"] == e:
                    self.media_proj.weight.copy_(torch.eye(e))
                else:
                    nn.init.orthogonal_(self.media_proj.weight)
            if config.freeze_tower:
                self.tower.requires_grad_(False)
            self.first_stage = FirstStage(bert.config, t) if config.residual else None
        else:
            assert config.media_init == "patches", config.media_init
            if config.modality == "image":
                self.patch = PatchEmbed(config.channels, config.patch_size, config.n_patches, e)
            else:
                self.patch = PatchEmbed(1, (config.patch_mels, config.patch_frames), config.n_patches, e)
        self.media_type = nn.Parameter(torch.zeros(e))  # marks the media tokens (text tokens get none)
        self.drop = nn.Dropout(bert.config.drop_rate)
        self.head = nn.Linear(e, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        need = 1 + config.n_patches + config.max_len
        rotary = self.bert.transformer.h[0].attn.rotary  # one table shared by every layer
        if rotary.max_positions < need:
            rotary.max_positions = need
            rotary.reset_buffers()

    def train(self, mode=True):
        super().train(mode)
        if self.from_embedder and self.config.freeze_tower:
            self.tower.eval()  # a frozen tower stays exactly as trained (no dropout)
        if getattr(self, "first_stage", None) is not None:
            self.first_stage.eval()
        return self

    def media_tokens(self, media):
        """media (B, ...) -> tokens (B, P, e), keep (B, P), the tower's raw tokens (or None)"""
        if self.from_embedder:
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.config.freeze_tower):
                M, keep = self.tower(media)
            return self.media_proj(M), keep, M
        M = self.patch(self.prepare(media).float())
        return M, torch.ones(M.shape[:2], dtype=torch.bool, device=M.device), None

    def prepare(self, media):
        """uint8 RGB (.., H, W, 3) or (.., 3, H, W) -> float in [-1, 1]; audio log-mel gets a channel axis."""
        if self.config.modality == "image":
            if media.shape[-1] == self.config.channels and media.shape[-3] != self.config.channels:
                media = media.movedim(-1, -3)
            if media.dtype == torch.uint8:
                media = media.float() / 127.5 - 1.0
            return media
        return media.unsqueeze(-3)  # (.., 1, n_mels, frames)

    def score_pairs(self, idx, media):
        """idx (B, s), media (B, C, H, W) -> (B,)"""
        bert = self.bert.transformer
        M, media_keep, raw = self.media_tokens(media)
        base = None
        if getattr(self, "first_stage", None) is not None:
            with torch.no_grad():
                base = self.first_stage(idx, raw, media_keep)  # (B,) tiny-embedder's own score
        M = M + self.media_type  # (B, P, e)
        T = bert.wte(idx)  # (B, s, e)
        X = torch.cat([T[:, :1], M.to(T.dtype), T[:, 1:]], dim=1)  # [CLS] media text
        keep = torch.cat([idx.new_ones(idx.size(0), 1, dtype=torch.bool), media_keep,
                          idx[:, 1:] != self.bert.config.pad_id], dim=1)  # (B, 1 + P + s - 1)
        X = bert.drop(X)
        X = run_blocks(bert.h, X, keep)
        H = bert.ln_f(X)
        score = self.head(self.drop(H[:, 0])).squeeze(-1)
        return score if base is None else score.float() + base

    def forward(self, idx, media, target=None):
        b, n = media.shape[:2]
        flat_idx = idx.unsqueeze(1).expand(b, n, idx.size(-1)).reshape(b * n, -1)
        scores = self.score_pairs(flat_idx, media.reshape(b * n, *media.shape[2:])).view(b, n)
        loss = listwise_loss(scores, target) if target is not None or self.training else None
        return scores, loss


def build_model(config, bert):
    return TextCrossEncoder(config, bert) if config.modality == "text" else MediaCrossEncoder(config, bert)


def fresh_bert(bert_config):
    """Same architecture as the pre-trained encoder, random weights (the 'no pre-training' baseline)."""
    return TinyBERT(bert_config)


def count_params(model):
    seen, n = set(), 0
    for p in model.parameters():  # tied weights counted once
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n
