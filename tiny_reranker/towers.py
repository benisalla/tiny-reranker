"""
tiny-embedder's image and audio towers, as token encoders: the same layers and parameter names as tiny-embedder's
ImageTower / AudioTower (so a trained tower's weights load as they are), but they stop before the mean pool and
return one vector per patch. A media reranker built with media_init="embedder" reads the media through one of them:
the patch tokens are already trained to match captions, so the cross-encoder starts with a real signal.

    image   uint8 (b, H, W, 3) -> ImageNet mean / std -> 12 x 12 patches + positions -> EBlocks -> (b, 64, e)
    audio   normalised log-mel (b, n_mels, 1024) -> 16 x 16 patches + freq / time positions -> EBlocks -> (b, 256, e)
"""
import torch
from torch import nn
from tiny_bert import ModelConfig as BertConfig
from tiny_bert.block import EBlock, run_blocks
from tiny_bert.norm import build_norm

IMAGE_MEAN = (0.485, 0.456, 0.406)  # tiny-embedder's normalize_images
IMAGE_STD = (0.229, 0.224, 0.225)


class TokenEncoder(nn.Module):
    """tiny-embedder's Encoder without the pool / proj: EBlocks over patch tokens, final norm. -> (b, n, e)"""

    def __init__(self, t):
        super().__init__()
        cfg = BertConfig(vocab_size=1, n_layer=t["enc_layer"], n_embd=t["enc_embd"], n_head=t["enc_head"],
                         drop_rate=t["enc_drop_rate"], pos_encoding="learned")
        self.drop = nn.Dropout(t["enc_drop_rate"])
        self.h = nn.ModuleList([EBlock(cfg, None, use_positions=False) for _ in range(t["enc_layer"])])
        self.ln_f = build_norm(cfg)

    def forward(self, X, keep):
        return self.ln_f(run_blocks(self.h, self.drop(X), keep))


class ImageTokens(nn.Module):
    def __init__(self, t):
        super().__init__()
        n = (t["image_size"] // t["patch_size"]) ** 2
        self.patch = nn.Conv2d(3, t["enc_embd"], t["patch_size"], stride=t["patch_size"])
        self.pos = nn.Parameter(torch.zeros(1, n, t["enc_embd"]))
        self.encoder = TokenEncoder(t)

    def forward(self, images):
        """uint8 (b, H, W, 3) or (b, 3, H, W) -> (b, n, e), keep (b, n)"""
        if images.shape[-1] == 3 and images.shape[-3] != 3:
            images = images.movedim(-1, -3)
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
        X = self.patch((x - mean) / std).flatten(2).transpose(1, 2) + self.pos
        keep = torch.ones(X.shape[:2], dtype=torch.bool, device=X.device)
        return self.encoder(X, keep), keep


class AudioTokens(nn.Module):
    def __init__(self, t):
        super().__init__()
        e = t["enc_embd"]
        self.pf, self.pt = t["patch_freq"], t["patch_time"]
        self.nf, self.nt = t["n_mels"] // self.pf, t["clip_frames"] // self.pt
        self.patch = nn.Conv2d(1, e, (self.pf, self.pt), stride=(self.pf, self.pt))
        self.freq_pos = nn.Parameter(torch.zeros(self.nf, e))
        self.time_pos = nn.Parameter(torch.zeros(self.nt, e))
        self.encoder = TokenEncoder(t)

    def forward(self, mel):
        """Log-mel already normalised with the tower's mel_mean / mel_std (padding = 0) (b, n_mels, T) -> (b, n, e), keep"""
        b = mel.size(0)
        X = self.patch(mel.float()[:, None])  # (b, e, F', T')
        nt = X.size(-1)
        X = X.permute(0, 3, 2, 1) + self.freq_pos[None, None] + self.time_pos[None, :nt, None]  # (b, T', F', e)
        X = X.reshape(b, nt * self.nf, -1)  # time-major, as in tiny-embedder
        keep = torch.ones(X.shape[:2], dtype=torch.bool, device=X.device)
        return self.encoder(X, keep), keep


def build_tower(modality, tower_args):
    return ImageTokens(tower_args) if modality == "image" else AudioTokens(tower_args)


def tower_state_dict(embedder_state, modality):
    """tiny-embedder model state -> this tower's state (image.* / audio.*, without encoder.proj)."""
    prefix = f"{modality}."
    return {k[len(prefix):]: v for k, v in embedder_state.items()
            if k.startswith(prefix) and not k.startswith(prefix + "encoder.proj")}


class FirstStage(nn.Module):
    """
        tiny-embedder's own similarity, kept frozen inside the reranker: its text tower (TinyBERT -> pool -> proj) and
        the media tower's pool -> proj, so score = scale * cos(caption, media) + the cross-encoder's correction.
        The correction head starts at zero: the reranker begins exactly where the first stage is and learns to fix it.

        Tensor          Type            Shape
        ===========================================================================
        idx             long            (B, s)          [CLS] caption [SEP] [PAD]...
        M               float           (B, P, e)       the media tower's tokens (before media_proj)
        keep            bool            (B, P)
        ---------------------------------------------------------------------------
        output          float           (B,)            scale * cosine similarity
        ===========================================================================
    """

    def __init__(self, bert_config, t):
        super().__init__()
        from tiny_bert import TinyBERT
        self.pool = t.get("pool", "mean")
        self.bert = TinyBERT(bert_config)
        self.text_proj = nn.Linear(bert_config.n_embd, t["proj_dim"], bias=False)
        self.media_proj = nn.Linear(t["enc_embd"], t["proj_dim"], bias=False)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.requires_grad_(False)

    def forward(self, idx, M, keep):
        from torch.nn import functional as F
        H = self.bert.encode(idx)
        q = F.normalize(self.text_proj(self.bert.pool(idx, H, self.pool)), dim=-1)
        w = keep.unsqueeze(-1).to(M.dtype)
        m = F.normalize(self.media_proj((M * w).sum(1) / w.sum(1).clamp(min=1)), dim=-1)
        return self.log_scale.exp().clamp(max=100.0) * (q.float() * m.float()).sum(-1)


def first_stage_state_dict(embedder_state, modality):
    """tiny-embedder model state -> FirstStage's state."""
    out = {"bert." + k[len("text.bert."):]: v for k, v in embedder_state.items() if k.startswith("text.bert.")}
    out["text_proj.weight"] = embedder_state["text.proj.weight"]
    out["media_proj.weight"] = embedder_state[f"{modality}.encoder.proj.weight"]
    out["log_scale"] = embedder_state["log_scale"]
    return out
