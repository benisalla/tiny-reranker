import numpy as np
import torch

from conftest import make_model
from tiny_reranker import AudioReranker, ImageReranker, TextReranker, listwise_loss, load_checkpoint, save_checkpoint
from tiny_reranker.audio import log_mel

PASSAGES = ["William Shakespeare wrote Hamlet.", "Paris is the capital of France.", "The fox jumps over the dog.",
            "rain falls on a tin roof", "a bird sings in the morning"]


def test_text_score_shapes(text_model, tokenizer):
    idx = torch.stack([tokenizer.encode_batch(["who wrote hamlet"] * 5, PASSAGES, max_len=48)] * 3)  # (3, 5, s)
    scores, loss = text_model.train()(idx, torch.zeros(3, dtype=torch.long))
    assert scores.shape == (3, 5) and loss.ndim == 0 and loss.requires_grad
    flat, loss = text_model.eval()(idx[0])
    assert flat.shape == (5,) and loss is None


def test_media_score_shapes(tokenizer):
    img = make_model(tokenizer, "image")
    idx = tokenizer.encode_batch(["a dog", "a bird"], max_len=48)
    media = torch.randint(0, 256, (2, 4, 16, 16, 3), dtype=torch.uint8)
    scores, _ = img(idx, media)
    assert scores.shape == (2, 4) and img.config.n_patches == 16
    aud = make_model(tokenizer, "audio")
    mel = torch.stack([log_mel(torch.randn(8000 + 900 * i), aud.config) for i in range(8)])  # any length
    assert mel.shape == (8, 16, aud.config.n_frames) and aud.config.n_frames == 24
    scores, _ = aud(idx, mel.view(2, 4, *mel.shape[1:]))
    assert scores.shape == (2, 4)


def test_padding_does_not_change_scores(text_model, tokenizer):
    ids = tokenizer.encode_batch(["who wrote hamlet"], ["William Shakespeare wrote Hamlet."])
    padded = torch.cat([ids, torch.zeros(1, 7, dtype=torch.long)], dim=1)
    with torch.no_grad():
        assert torch.allclose(text_model.score_pairs(ids), text_model.score_pairs(padded), atol=1e-5)
    img = make_model(tokenizer, "image")
    cap = tokenizer.encode_batch(["a dog runs"])
    media = torch.randint(0, 256, (1, 16, 16, 3), dtype=torch.uint8)
    with torch.no_grad():
        a = img.score_pairs(cap, media)
        b = img.score_pairs(torch.cat([cap, torch.zeros(1, 5, dtype=torch.long)], 1), media)
    assert torch.allclose(a, b, atol=1e-5)


def test_rerank_is_permutation_consistent(text_model, tokenizer):
    r = TextReranker(text_model, tokenizer, "cpu")
    out = r.rerank("who wrote hamlet", PASSAGES)
    perm = [3, 0, 4, 2, 1]
    out_p = r.rerank("who wrote hamlet", [PASSAGES[i] for i in perm])
    assert [PASSAGES[i] for i, _ in out] == [PASSAGES[perm[i]] for i, _ in out_p]
    assert np.allclose([s for _, s in out], [s for _, s in out_p], atol=1e-5)
    assert [s for _, s in out] == sorted((s for _, s in out), reverse=True)
    assert len(r.rerank("who wrote hamlet", PASSAGES, top_k=2)) == 2
    # batching does not change the scores
    assert np.allclose(TextReranker(text_model, tokenizer, "cpu", batch_size=2).score("who wrote hamlet", PASSAGES),
                       r.score("who wrote hamlet", PASSAGES), atol=1e-5)


def test_media_rerank_permutation(tokenizer):
    img = ImageReranker(make_model(tokenizer, "image"), tokenizer, "cpu")
    images = [np.random.RandomState(i).randint(0, 256, (20, 24, 3)).astype(np.uint8) for i in range(4)]
    out = img.rerank("a dog runs", images)
    out_r = img.rerank("a dog runs", images[::-1])
    assert [3 - i for i, _ in out_r] == [i for i, _ in out]
    aud = AudioReranker(make_model(tokenizer, "audio"), tokenizer, "cpu")
    waves = [np.random.RandomState(i).randn(6000).astype(np.float32) for i in range(3)]
    assert sorted(i for i, _ in aud.rerank("rain", waves)) == [0, 1, 2]


def test_save_load_roundtrip(text_model, tokenizer, tmp_path):
    save_checkpoint(tmp_path / "r.pt", text_model, tokenizer)
    model, tok, ckpt = load_checkpoint(tmp_path / "r.pt")
    ids = tokenizer.encode_batch(["who wrote hamlet"] * 2, PASSAGES[:2])
    with torch.no_grad():
        assert torch.allclose(model.score_pairs(ids), text_model.score_pairs(ids), atol=1e-6)
    assert tok.merges == tokenizer.merges and ckpt["model_args"]["modality"] == "text"
    img = make_model(tokenizer, "image")
    save_checkpoint(tmp_path / "i.pt", img, tokenizer)
    img2, _, _ = load_checkpoint(tmp_path / "i.pt")
    m = torch.randint(0, 256, (2, 16, 16, 3), dtype=torch.uint8)
    with torch.no_grad():
        assert torch.allclose(img2.score_pairs(ids[:, :10], m), img.score_pairs(ids[:, :10], m), atol=1e-6)


def test_listwise_loss():
    s = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert listwise_loss(s[1:]).item() == torch.log(torch.tensor(3.0)).item()
    masked = listwise_loss(s[1:], mask=torch.tensor([[True, True, False]]))
    assert abs(masked.item() - np.log(2)) < 1e-6
    assert listwise_loss(s[:1]).item() < 0.02


def test_overfits_tiny_batch(tokenizer):
    for modality in ("text", "image", "audio"):
        model = make_model(tokenizer, modality).train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        torch.manual_seed(1)
        if modality == "text":
            q = ["who wrote hamlet", "capital of france"]
            qs = [qq for qq in q for _ in range(4)]
            ps = [PASSAGES[(j + k) % 5] for j in range(2) for k in range(4)]
            idx = tokenizer.encode_batch(qs, ps, max_len=48).view(2, 4, -1)
            args = (idx,)
        elif modality == "image":
            idx = tokenizer.encode_batch(["a dog", "a bird"], max_len=48)
            args = (idx, torch.randint(0, 256, (2, 4, 16, 16, 3), dtype=torch.uint8))
        else:
            idx = tokenizer.encode_batch(["rain on a roof", "a bird sings"], max_len=48)
            args = (idx, torch.randn(2, 4, model.config.n_mels, model.config.n_frames))
        for _ in range(150):
            _, loss = model(*args, torch.zeros(2, dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert loss.item() < 0.05, (modality, loss.item())
