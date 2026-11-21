import random

import numpy as np

from tiny_reranker.data import MediaListwiseData, TextListwiseData, TokenStore, crop_images, write_jsonl


def test_token_store_roundtrip(tmp_path):
    seqs = [[5, 6, 7], [], [300, 2]]
    s = TokenStore(seqs)
    s.save(tmp_path / "t.npz")
    s2 = TokenStore.load(tmp_path / "t.npz")
    assert [s2[i] for i in range(3)] == seqs and len(s2) == 3


def test_text_listwise_batch(tmp_path, tokenizer):
    d = tmp_path / "src"
    write_jsonl(d / "passages.jsonl", ["Paris is in France.", "Hamlet is a play.", "Dogs bark.", "Rain falls."])
    write_jsonl(d / "train.jsonl", [{"query": "where is paris", "pos": 0, "negs": [1, 2]},
                                    {"query": "who wrote hamlet", "pos": 1, "negs": [0, 2, 3]}])
    data = TextListwiseData(str(d), "train", tokenizer, max_len=32)
    idx, tgt = data.batch([0, 1], 3, "cpu", random.Random(0))
    assert idx.shape[:2] == (2, 4) and (tgt == 0).all()
    assert idx[0, 0].tolist()[:len(data.pairs(0, [0])[0])] == data.pairs(0, [0])[0]  # candidate 0 = the positive


def media_npz(path, root, files, media_file, media_row, captions, media_of, **extra):
    np.savez(path, captions=np.array(captions), media_of_caption=np.array(media_of), root=np.array(str(root)),
             files=np.array(files), media_file=np.array(media_file, dtype=np.int16),
             media_row=np.array(media_row), **extra)


def test_media_batch_hard_negatives_and_crop(tmp_path, tokenizer):
    media = np.random.RandomState(0).randint(0, 256, (6, 20, 20, 3)).astype(np.uint8)
    np.save(tmp_path / "train.npy", media)  # tiny-embedder's file, read in place
    media_npz(tmp_path / "train.npz", tmp_path, ["train"], [0] * 6, range(6), ["a dog", "a cat", "rain", "a bird"],
              [0, 1, 2, 3], hard_negs=np.array([[0, 4, 5], [2, 3, 1], [5, 1, 4], [0, 1, 2]]))
    data = MediaListwiseData(str(tmp_path / "train.npz"), tokenizer, 16, image_size=16)
    idx, m, tgt = data.batch([0, 1], 2, "cpu", random.Random(0))
    assert idx.shape[0] == 2 and m.shape == (2, 3, 16, 16, 3) and tgt.tolist() == [0, 0]
    assert set(data.negatives(0, 2, random.Random(0))) == {4, 5}  # its own picture is never a negative
    assert data.negatives(1, 3, random.Random(0)) and 1 not in data.negatives(1, 3, random.Random(0))
    assert crop_images(media, 16, train=False).shape == (6, 16, 16, 3)
    assert np.array_equal(crop_images(media, 16, train=False), media[:, 2:18, 2:18])


def test_media_store_two_files_and_audio_windows(tmp_path, tokenizer):
    from tiny_reranker import ModelConfig
    from tiny_reranker.data import MediaStore
    a = np.zeros((3, 20, 20, 3), np.uint8)
    b = np.full((2, 20, 20, 3), 7, np.uint8)
    np.save(tmp_path / "train.npy", a), np.save(tmp_path / "coco_train.npy", b)
    store = MediaStore(str(tmp_path), ["train", "coco_train"], [0, 0, 0, 1, 1], [0, 1, 2, 1, 0], "image")
    assert len(store) == 5 and (store.get([4, 3]) == 7).all() and (store.get([1]) == 0).all()
    cfg = ModelConfig(modality="audio", clip_seconds=0.32, time_pool=2, n_mels=16, patch_mels=8, patch_frames=4)
    assert cfg.n_frames == 16  # 0.32 s = 32 raw frames = 16 pooled
    mel = np.arange(200 * 16, dtype=np.float16).reshape(200, 16) % 50  # 2 clips: 150 and 50 raw frames
    np.save(tmp_path / "x_mel.npy", mel)
    write_jsonl(tmp_path / "x.jsonl", [{"offset": 0, "frames": 150}, {"offset": 150, "frames": 50}])
    s = MediaStore(str(tmp_path), ["x"], [0, 0], [0, 1], "audio", cfg)
    first = s.get([0, 1])
    assert first.shape == (2, 16, 16) and first.dtype == np.float16
    from tiny_reranker.audio import pool_and_fit
    assert np.allclose(first[1], pool_and_fit(mel[150:182].astype(np.float32).T, cfg).numpy(), atol=1e-2)
    windows = {s.get([0], train=True, rng=random.Random(k)).tobytes() for k in range(20)}
    assert len(windows) > 1  # a random window of the long clip while training, always the start otherwise


def test_mixed_batches_weights(tmp_path, tokenizer):
    from tiny_reranker.data import MixedBatches, MixtureSampler, parse_mix
    sets = {}
    for name, n in (("msmarco", 30), ("nq", 10)):
        d = tmp_path / name
        write_jsonl(d / "passages.jsonl", [f"passage {i} of {name}" for i in range(n)])
        write_jsonl(d / "train.jsonl", [{"query": f"q {i}", "pos": i, "negs": [(i + 1) % n, (i + 2) % n]} for i in range(n)])
        sets[name] = TextListwiseData(str(d), "train", tokenizer, max_len=32)
    mb = MixedBatches(sets, 8, 2, "cpu", 0, parse_mix("msmarco:0.75,nq:0.25,gooaq:0.2"))  # gooaq missing: dropped
    assert mb.sampler.weights == {"msmarco": 0.75, "nq": 0.25}
    idx, tgt = mb()
    assert idx.shape[:2] == (8, 3) and (tgt == 0).all()
    s, rng, total = MixtureSampler({"a": 5, "b": 5, "c": 5}, {"a": 0.5, "b": 0.3, "c": 0.2}), random.Random(0), np.zeros(3)
    for _ in range(3000):
        c = s.counts(16, rng)
        assert sum(c.values()) == 16
        total += [c.get(k, 0) for k in "abc"]
    assert np.allclose(total / total.sum(), [0.5, 0.3, 0.2], atol=0.005)
    import pytest
    with pytest.raises(AssertionError):
        MixtureSampler({"a": 5, "test": 5}, None, held_out={"test"})
