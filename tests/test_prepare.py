"""scripts/prepare_data.py on tiny synthetic data (no download): leak filter, BM25 negatives, media tables, summary."""
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiny_reranker.data import MediaListwiseData, load_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prep():
    spec = importlib.util.spec_from_file_location("prepare_data", ROOT / "scripts" / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_filter_rows_and_leak_filter(prep, tmp_path):
    passages = ["Paris is in France.", "A TEST passage", "dogs bark", "cats sleep"]
    rows = [{"query": "Where is Paris?", "pos": 0, "negs": [2]}, {"query": "q2", "pos": 1, "negs": [2]},
            {"query": "q3", "pos": 2, "negs": [1, 3]}, {"query": "q4", "pos": 3, "negs": [2]}]
    kept, n_rows, n_negs = prep.filter_rows(rows, passages, {"where is paris"}, {"a test passage"})
    assert n_rows == 2 and n_negs == 1 and [r["query"] for r in kept] == ["q3", "q4"] and kept[0]["negs"] == [3]
    d = tmp_path / "nq"
    write_jsonl(d / "passages.jsonl", passages)
    write_jsonl(d / "train.jsonl", rows)
    write_jsonl(d / "val.jsonl", rows[2:])
    prep.leak_filter(str(d), {"where is paris"}, {"a test passage"})
    assert len(load_jsonl(d / "train.jsonl")) == 2 and json.load(open(d / "leak_filter.json"))["train"]["rows_removed"] == 2
    prep.leak_filter(str(d), {"q3"}, set())  # once filtered, the marker keeps it as it is
    assert len(load_jsonl(d / "train.jsonl")) == 2


def test_bm25_rows_and_pairs(prep, tmp_path, monkeypatch):
    root = tmp_path / "hub"
    (root / "pair").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"question": f"how tall is the {w} tree", "answer": f"the {w} tree is tall"}
                                         for w in ("oak", "pine", "palm", "birch", "maple", "oak")]), root / "pair" / "a.parquet")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **k: str(root))
    pairs = prep.pairs_from_hub("x/gooaq", "pair/*.parquet", "question", "answer")
    assert len(pairs) == 5  # the repeated question is kept once
    out = tmp_path / "gooaq"
    out.mkdir()
    prep.bm25_rows(str(out), "gooaq", pairs, 1, random.Random(0), n_negs=3, train_negs=2)
    train, val = load_jsonl(out / "train.jsonl"), load_jsonl(out / "val.jsonl")
    assert len(train) == 4 and len(val) == 1 and all(r["pos"] not in r["negs"] for r in train + val)
    assert all(len(r["negs"]) <= 2 for r in train) and len(val[0]["negs"]) == 3
    assert len(load_jsonl(out / "passages.jsonl")) == 5


def test_media_split_reads_embedder_files_in_place(prep, tmp_path):
    src = tmp_path / "emb" / "image"
    src.mkdir(parents=True)
    for stem, n in (("train", 3), ("coco_train", 2)):
        np.save(src / f"{stem}.npy", np.full((n, 20, 20, 3), n, np.uint8))
        write_jsonl(src / f"{stem}.jsonl", [{"image": i, "captions": [f"{stem} {i} a", f"{stem} {i} b"]} for i in range(n)])
    out = tmp_path / "data" / "image"
    out.mkdir(parents=True)
    prep.media_split(str(src), "image", "train", ["train", "coco_train", "flickr_missing"], str(out), random.Random(0))
    z = np.load(out / "train.npz")
    assert list(z["files"]) == ["train", "coco_train"] and z["media_file"].tolist() == [0, 0, 0, 1, 1]
    assert len(z["captions"]) == 10 and z["media_of_caption"].tolist()[:2] == [0, 0]
    assert not list(out.glob("*_media.npy"))  # nothing copied
    data = MediaListwiseData(str(out / "train.npz"), _Tok(), image_size=16)
    assert (data.media.get([3]) == 2).all() and (data.media.get([0]) == 3).all()
    prep.media_split(str(src), "image", "val", ["train"], str(out), random.Random(0), limit=2)
    assert len(np.load(out / "val.npz")["media_file"]) == 2


class _Tok:
    def encode_many(self, texts, workers=4):
        return [[] for _ in texts]

    def build_input(self, ids, _, max_len):
        return ids


def test_summary_counts(prep, tmp_path):
    d = tmp_path / "data"
    write_jsonl(d / "text" / "nq" / "train.jsonl", [{"query": "q", "pos": 0, "negs": []}] * 3)
    (d / "text" / "eval").mkdir(parents=True)
    json.dump({"name": "scifact", "queries": ["a", "b"], "passages": ["x"] * 5}, open(d / "text" / "eval" / "scifact.json", "w"))
    (d / "image").mkdir()
    np.savez(d / "image" / "test_coco.npz", captions=np.array(["a", "b", "c"]), media_of_caption=np.array([0, 1, 1]),
             files=np.array(["coco_test"]), media_file=np.zeros(2, np.int16), media_row=np.arange(2), root=np.array("x"))
    rows = {(r["modality"], r["source"], r["role"]): r for r in prep.summary(str(d))}
    assert rows[("text", "nq", "train")]["rows"] == 3 and rows[("text", "scifact", "test")]["documents"] == 5
    assert rows[("image", "coco_test", "test")]["items"] == 2 and rows[("image", "coco_test", "test")]["captions"] == 3
