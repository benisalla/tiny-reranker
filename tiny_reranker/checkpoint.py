"""
A reranker checkpoint holds everything needed to use it alone: weights, the reranker config, the tiny-bert encoder
config and the tiny-bert byte-level BPE tokenizer.
"""
import os

import torch
from tiny_bert import BPETokenizer, ModelConfig as BertConfig, TinyBERT, load_checkpoint as load_bert

from tiny_reranker.config import ModelConfig
from tiny_reranker.model import build_model

BERT_TOKENIZER = "~/personal/tiny-bert/data/pretrain/tokenizer.json"


def init_model(cfg, bert_ckpt, init="bert", device="cpu", **bert_overrides):
    """
    A new reranker from a tiny-bert checkpoint: init="bert" keeps its pre-trained weights,
    init="scratch" keeps only its architecture and tokenizer (random weights). -> (model, tokenizer)
    """
    if init == "scratch" and not os.path.exists(os.path.expanduser(bert_ckpt)):
        # tiny-bert not trained yet: its tokenizer (data/pretrain/tokenizer.json) and its default architecture
        tok = BPETokenizer.load(os.path.expanduser(os.environ.get("TINY_BERT_TOKENIZER", BERT_TOKENIZER)))
        torch.manual_seed(torch.initial_seed())
        bert = TinyBERT(BertConfig(vocab_size=len(tok), pad_id=tok.pad_id, n_classes=0, **bert_overrides))
        return build_model(cfg, bert).to(device), tok
    if init == "embedder":
        return init_from_embedder(cfg, device)
    bert, tok, _ = load_bert(bert_ckpt, "cpu", **bert_overrides)
    if init == "scratch":
        torch.manual_seed(torch.initial_seed())
        bert = TinyBERT(bert.config)
    else:
        assert init == "bert", init
    return build_model(cfg, bert).to(device), tok


def init_from_embedder(cfg, device="cpu", ckpt_path=None):
    """
    An image / audio reranker from tiny-embedder's finished model of the same modality: its image / audio tower gives
    the media tokens, its text tower (a TinyBERT) becomes the joint encoder. Sets cfg's media fields to the tower's
    (image size and patches; log-mel settings, 10.24 s windows, no time pooling) so the data matches what it was trained on.
    """
    import json
    from tiny_reranker.embedder import embedder_ckpt_dir
    from tiny_reranker.towers import first_stage_state_dict, tower_state_dict
    assert cfg.modality in ("image", "audio"), "init_from=embedder is for the image and audio rerankers"
    path = ckpt_path or os.path.join(embedder_ckpt_dir(), f"{cfg.modality}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    t = ck["model_args"]
    assert t["modality"] == cfg.modality, (path, t["modality"])
    cfg.media_init, cfg.tower = "embedder", json.dumps(t)
    if cfg.modality == "image":
        cfg.image_size, cfg.patch_size = t["image_size"], t["patch_size"]
    else:
        for k in ("sample_rate", "n_fft", "win_length", "hop_length", "n_mels", "f_min", "f_max", "mel_mean", "mel_std"):
            setattr(cfg, k, t[k])
        cfg.time_pool, cfg.patch_mels, cfg.patch_frames = 1, t["patch_freq"], t["patch_time"]
        cfg.clip_seconds = t["clip_frames"] * t["hop_length"] / t["sample_rate"]
        assert cfg.n_frames == t["clip_frames"], (cfg.n_frames, t["clip_frames"])
    bert = TinyBERT(BertConfig.from_dict({**ck["bert_args"], "n_classes": 0}))
    text = {k[len("text.bert."):]: v for k, v in ck["model"].items() if k.startswith("text.bert.")}
    bert.load_state_dict(text, strict=True)
    model = build_model(cfg, bert)
    model.tower.load_state_dict(tower_state_dict(ck["model"], cfg.modality), strict=True)
    if model.first_stage is not None:
        fs = first_stage_state_dict(ck["model"], cfg.modality)
        own = model.first_stage.state_dict()
        missing = set(own) - set(fs)
        assert not missing, missing
        model.first_stage.load_state_dict({k: v for k, v in fs.items() if k in own}, strict=True)
        nn_zero = model.head
        torch.nn.init.zeros_(nn_zero.weight)  # the correction starts at 0: the reranker = the first stage at step 0
    return model.to(device), BPETokenizer.from_dict(ck["tokenizer"])


def save_checkpoint(path, model, tokenizer, optimizer=None, iter_num=0, best_score=float("-inf"), extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "model_args": model.config.to_dict(),
        "bert_args": model.bert.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "iter_num": iter_num,
        "best_score": best_score,
        **(extra or {}),
    }, path)
    print(f"Checkpoint saved to {path} :)")


def load_checkpoint(path, device="cpu"):
    """-> (model in eval mode, tokenizer, checkpoint dict)"""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    bert_cfg = BertConfig.from_dict({**ckpt["bert_args"], "n_classes": 0})
    model = build_model(ModelConfig.from_dict(ckpt["model_args"]), TinyBERT(bert_cfg))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, BPETokenizer.from_dict(ckpt["tokenizer"]), ckpt
