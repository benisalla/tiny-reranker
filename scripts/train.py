"""
Train one reranker (listwise softmax over 1 positive + n_negatives hard negatives per query).

    python scripts/train.py --modality text                         # tiny-bert init -> checkpoints/text.pt
                                                                    # MS MARCO 40%, NQ 20%, GooAQ 20%, SQuAD 20% (--sources)
    python scripts/train.py --modality text --init_from scratch --ckpt_name text_scratch.pt   # no pre-training
    python scripts/train.py --modality image --max_len 64           # Flickr30k + COCO (scripts/prepare_data.py)
    python scripts/train.py --modality audio --max_len 64           # Clotho, AudioCaps, MACS, WavText5K, MusicCaps, Song Describer
"""
import json
import os
import random
from dataclasses import asdict

import torch
from tiny_bert import set_grad_checkpointing
from tiny_bert.runtime import parse_config_args, resolve_device, setup_torch
from tiny_bert.training import autocast

from tiny_reranker.checkpoint import init_model
from tiny_reranker.config import ModelConfig, TrainConfig
from tiny_reranker.data import MediaListwiseData, MixedBatches, TextListwiseData, parse_mix
from tiny_reranker.model import count_params
from tiny_reranker.training import build_optimizer, media_val_recall, text_val_mrr, train


def main(argv=None):
    cfg, mcfg = parse_config_args(TrainConfig, ModelConfig, description=__doc__, argv=argv)
    cfg.ckpt_name = cfg.ckpt_name or f"{mcfg.modality}.pt"
    stats = os.path.join(cfg.data_dir, "audio", "stats.json")
    if mcfg.modality == "audio" and mcfg.mel_std == 1.0 and os.path.exists(stats):  # log-mel normalisation
        s = json.load(open(stats))
        mcfg.mel_mean, mcfg.mel_std = s["mel_mean"], s["mel_std"]
    setup_torch(cfg.seed)
    set_grad_checkpointing(cfg.grad_checkpoint)
    device = resolve_device(cfg.device)
    ctx = autocast(device, cfg.dtype)
    model, tok = init_model(mcfg, cfg.bert_ckpt, cfg.init_from, device)
    print(f"{mcfg.modality} reranker | init {cfg.init_from} from {cfg.bert_ckpt} | "
          f"{count_params(model) / 1e6:.2f}M params | device {device}", flush=True)

    if mcfg.modality == "text":
        weights = parse_mix(cfg.sources)
        sources = [s for s in weights if os.path.exists(os.path.join(cfg.data_dir, "text", s, "train.jsonl"))]
        missing = [s for s in weights if s not in sources]
        if missing:
            print(f"  not prepared, left out of the mixture: {missing}")
        folders = [os.path.join(cfg.data_dir, "text", s) for s in sources]
        train_sets = [TextListwiseData(f, "train", tok, mcfg.max_len) for f in folders]
        val_sets = [TextListwiseData(f, "val", tok, mcfg.max_len) for f in folders]
        train_mix = MixedBatches(dict(zip(sources, train_sets)), cfg.batch_size, cfg.n_negatives, device, cfg.seed, weights)
        print("  " + ", ".join(f"{s}: {len(a)} train / {len(b)} val ({train_mix.sampler.weights[s]:.0%} of a batch)"
                               for s, a, b in zip(sources, train_sets, val_sets)))
        get_batch_fns = {"train": train_mix,
                         "val": MixedBatches(dict(zip(sources, val_sets)), cfg.batch_size, cfg.n_negatives, device, 0)}

        def eval_fn(m):
            out = {f"val_mrr@10/{s}": text_val_mrr(m, d, device, ctx, cfg.eval_queries) for s, d in zip(sources, val_sets)}
            return {"score": sum(out.values()) / len(out), **out}
    else:
        folder = os.path.join(cfg.data_dir, mcfg.modality)
        size = mcfg.image_size if mcfg.modality == "image" else None
        train_set = MediaListwiseData(os.path.join(folder, "train.npz"), tok, mcfg.max_len, size, cfg=mcfg)
        val_set = MediaListwiseData(os.path.join(folder, "val.npz"), tok, mcfg.max_len, size, cfg=mcfg)
        train_set.hard_frac = cfg.hard_negatives
        print(f"  {len(train_set)} train captions / {len(train_set.media)} media | {len(val_set)} val captions | "
              f"hard negatives: {train_set.hard_negs is not None} ({cfg.hard_negatives:.0%} of the training negatives)")
        rng, vrng = random.Random(cfg.seed), random.Random(0)
        get_batch_fns = {"train": lambda: train_set.random_batch(cfg.batch_size, cfg.n_negatives, device, rng),
                         "val": lambda: val_set.random_batch(cfg.batch_size, cfg.n_negatives, device, vrng)}

        def eval_fn(m):
            r1 = media_val_recall(m, val_set, device, ctx, cfg.eval_queries)
            val_set.hard_frac = 0.0  # also with 31 random negatives: shows learning before the hard ones move
            r1_easy = media_val_recall(m, val_set, device, ctx, cfg.eval_queries)
            val_set.hard_frac = 1.0
            return {"score": r1, "val_r@1_of_32": r1, "val_r@1_of_32_random": r1_easy}

    optimizer = build_optimizer(model, cfg)
    best = train(model, tok, optimizer, cfg, get_batch_fns, eval_fn, ctx,
                 ckpt_extra={"init": cfg.init_from, "bert_ckpt": cfg.bert_ckpt, "train_config": asdict(cfg)})
    print(f"done, best validation score {best:.4f} -> {os.path.join(cfg.out_dir, cfg.ckpt_name)}")
    return {"best_score": best}


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
