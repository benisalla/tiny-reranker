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
    bert, tok, _ = load_bert(bert_ckpt, "cpu", **bert_overrides)
    if init == "scratch":
        torch.manual_seed(torch.initial_seed())
        bert = TinyBERT(bert.config)
    else:
        assert init == "bert", init
    return build_model(cfg, bert).to(device), tok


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
