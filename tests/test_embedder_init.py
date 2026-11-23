"""init_from=embedder: the media reranker built from a (fake, tiny) tiny-embedder checkpoint."""
import torch

from tiny_reranker import ModelConfig, load_checkpoint, save_checkpoint
from tiny_reranker.checkpoint import init_from_embedder
from tiny_reranker.towers import FirstStage, build_tower

from conftest import tiny_bert

TOWER = dict(modality="image", image_size=16, patch_size=4, enc_layer=1, enc_embd=32, enc_head=4, enc_drop_rate=0.0,
             proj_dim=16, pool="mean")


def fake_embedder(tok, path):
    bert = tiny_bert(tok)
    torch.manual_seed(1)
    tower, fs = build_tower("image", TOWER), FirstStage(bert.config, TOWER)
    state = {f"text.bert.{k}": v for k, v in bert.state_dict().items()}
    state.update({f"image.{k}": v for k, v in tower.state_dict().items()})
    state["text.proj.weight"] = torch.randn_like(fs.text_proj.weight)
    state["image.encoder.proj.weight"] = torch.randn_like(fs.media_proj.weight)
    state["log_scale"] = torch.tensor(3.0)
    torch.save({"model": state, "model_args": TOWER, "bert_args": bert.config.to_dict(), "tokenizer": tok.to_dict()}, path)


def test_starts_at_the_first_stage_and_roundtrips(tokenizer, tmp_path):
    fake_embedder(tokenizer, tmp_path / "image.pt")
    cfg = ModelConfig(modality="image", max_len=16)
    model, tok = init_from_embedder(cfg, ckpt_path=tmp_path / "image.pt")
    model.eval()
    assert cfg.image_size == 16 and cfg.media_init == "embedder"
    assert all(not p.requires_grad for p in model.tower.parameters())
    assert all(not p.requires_grad for p in model.first_stage.parameters())
    idx = tok.pad([tok.build_input(tok.encode("a dog runs"), None, 16)] * 3, "cpu")
    media = torch.randint(0, 256, (3, 16, 16, 3), dtype=torch.uint8)
    with torch.no_grad():
        s = model.score_pairs(idx, media)
        M, keep = model.tower(media)
        assert torch.allclose(s, model.first_stage(idx, M, keep), atol=1e-5)  # the correction starts at 0
    model.train()
    _, loss = model(idx[:1], media[None])
    loss.backward()
    assert model.head.weight.grad is not None and model.tower.patch.weight.grad is None
    save_checkpoint(tmp_path / "r.pt", model.eval(), tok)
    model2, _, _ = load_checkpoint(tmp_path / "r.pt")
    with torch.no_grad():
        assert torch.allclose(model2.score_pairs(idx, media), s, atol=1e-5)
