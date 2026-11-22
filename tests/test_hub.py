import numpy as np

from tiny_reranker import TextReranker
from tiny_reranker.checkpoint import init_model, save_checkpoint
from tiny_reranker.config import ModelConfig
from tiny_reranker.hub import save_pretrained


def test_save_and_load_pretrained_same_scores(tmp_path):
    model, tok = init_model(ModelConfig(), "/nonexistent.pt", "scratch", n_layer=1, n_embd=32, n_head=2)
    save_checkpoint(str(tmp_path / "m.pt"), model, tok)
    config = save_pretrained(tmp_path / "m.pt", tmp_path / "hf")
    assert config["library"] == "tiny-reranker"
    a, b = TextReranker.load(str(tmp_path / "m.pt"), "cpu"), TextReranker.from_pretrained(str(tmp_path / "hf"), "cpu")
    q, p = "capital of France", ["Paris is the capital of France.", "Berlin is in Germany."]
    assert np.allclose(a.score(q, p), b.score(q, p), atol=1e-6)
