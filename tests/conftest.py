import pytest
import torch

from tiny_bert import BPETokenizer, ModelConfig as BertConfig, TinyBERT
from tiny_reranker import ModelConfig, build_model

TEXTS = [
    "The quick brown fox jumps over the lazy dog. Paris is the capital of France.",
    "who wrote hamlet? William Shakespeare wrote Hamlet around 1600.",
    "a dog runs on the beach; rain falls on a tin roof; a bird sings in the morning",
] * 40


@pytest.fixture(scope="session")
def tokenizer():
    return BPETokenizer.train(TEXTS, vocab_size=400, workers=1)


def tiny_bert(tok):
    torch.manual_seed(0)
    return TinyBERT(BertConfig(vocab_size=len(tok), block_size=64, n_layer=2, n_head=4, n_embd=32, drop_rate=0.0))


def make_model(tok, modality="text", **kw):
    args = dict(modality=modality, max_len=48, image_size=16, patch_size=4, clip_seconds=0.5, n_mels=16,
                patch_mels=8, patch_frames=4, time_pool=2)
    args.update(kw)
    torch.manual_seed(0)
    return build_model(ModelConfig(**args), tiny_bert(tok)).eval()


@pytest.fixture
def text_model(tokenizer):
    return make_model(tokenizer, "text")
