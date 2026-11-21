import json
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


def test_media_batch_hard_negatives_and_crop(tmp_path, tokenizer):
    media = np.random.RandomState(0).randint(0, 256, (6, 20, 20, 3)).astype(np.uint8)
    np.save(tmp_path / "train_media.npy", media)
    np.savez(tmp_path / "train.npz", captions=np.array(["a dog", "a cat", "rain", "a bird"]),
             media_of_caption=np.array([0, 1, 2, 3]), hard_negs=np.array([[0, 4, 5], [2, 3, 1], [5, 1, 4], [0, 1, 2]]))
    data = MediaListwiseData(str(tmp_path / "train.npz"), tokenizer, 16, image_size=16)
    idx, m, tgt = data.batch([0, 1], 2, "cpu", random.Random(0))
    assert idx.shape[0] == 2 and m.shape == (2, 3, 16, 16, 3) and tgt.tolist() == [0, 0]
    assert set(data.negatives(0, 2, random.Random(0))) == {4, 5}  # its own picture is never a negative
    assert data.negatives(1, 3, random.Random(0)) and 1 not in data.negatives(1, 3, random.Random(0))
    assert crop_images(media, 16, train=False).shape == (6, 16, 16, 3)
    assert np.array_equal(crop_images(media, 16, train=False), media[:, 2:18, 2:18])
