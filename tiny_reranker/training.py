"""
The optimisation loop (same shape as tiny-bert's), keeping the model with the best validation ranking score.
Shared helpers (autocast, lr schedule, MetricsLog, estimate_loss) come from tiny_bert.training.
"""
import contextlib
import os
import time

import numpy as np
import torch
from tiny_bert.training import MetricsLog, estimate_loss, get_lr

from tiny_reranker.checkpoint import save_checkpoint
from tiny_reranker.metrics import mrr


@torch.no_grad()
def text_val_mrr(model, data, device, ctx, n_queries=300):
    """MRR@10 when reranking each validation query's positive (candidate 0) + all its stored negatives (~31)."""
    model.eval()
    ranked = []
    for i in range(min(n_queries, len(data))):
        idx, _ = data.batch([i], None, device)  # (1, n, s)
        with ctx:
            s = model(idx)[0][0].float().cpu()
        ranked.append(pessimistic_order(s))
    model.train()
    return mrr(ranked, [{0: 1}] * len(ranked))


def pessimistic_order(s):
    """Candidates best first, the positive (candidate 0) AFTER every candidate with the same score: a model giving
    every candidate the same score ranks the positive last, not first."""
    s = s.float().cpu()
    return sorted(range(len(s)), key=lambda j: (-s[j].item(), j == 0))


@torch.no_grad()
def media_val_recall(model, data, device, ctx, n_queries=300, n_candidates=32, chunk=8):
    """R@1 when reranking each validation caption's positive + its n_candidates - 1 hardest negatives."""
    model.eval()
    hits = []
    for i in range(0, min(n_queries, len(data)), chunk):
        ix = list(range(i, min(i + chunk, n_queries, len(data))))
        idx, media, _ = data.batch(ix, n_candidates - 1, device, rng=_FixedRng(i))
        with ctx:
            S = model(idx, media)[0].float()
        hits += (S[:, 0] > S[:, 1:].max(-1).values).tolist()  # a tie is a miss (a collapsed model scores 0)
    model.train()
    return float(np.mean(hits))


class _FixedRng:
    """Deterministic 'sampling' for validation: the hardest negatives first; random fill-ins differ per `seed`."""

    def __init__(self, seed=0):
        self.i = seed * 104729

    def sample(self, pool, k):
        return list(pool)[:k]

    def randrange(self, n):
        self.i = (self.i + 7919) % n
        return self.i


def train(model, tokenizer, optimizer, cfg, get_batch_fns, eval_fn, ctx=contextlib.nullcontext(), ckpt_extra=None):
    """
    Gradient accumulation, grad clipping, lr schedule, periodic evaluation; the model with the best
    eval_fn(model)["score"] is saved to {out_dir}/{ckpt_name}. Every number goes to {ckpt}.metrics.jsonl.
    """
    ckpt_path = os.path.join(cfg.out_dir, cfg.ckpt_name)
    log = MetricsLog(ckpt_path + ".metrics.jsonl")
    trainable = [p for p in model.parameters() if p.requires_grad]
    best, iter_num = float("-inf"), 0
    model.train()
    batch = get_batch_fns["train"]()
    t0 = time.time()
    while True:
        lr = get_lr(iter_num, cfg) if cfg.decay_lr else cfg.learning_rate
        for g in optimizer.param_groups:
            g["lr"] = lr

        if iter_num % cfg.eval_interval == 0 or iter_num == cfg.max_iters:
            losses = estimate_loss(model, get_batch_fns, cfg.eval_iters, ctx)
            extra = eval_fn(model)
            score = extra.pop("score")
            print(f"Val-Step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, "
                  f"score {score:.4f}" + "".join(f", {k} {v:.3f}" for k, v in extra.items()), flush=True)
            log.write(kind="eval", step=iter_num, train_loss=losses["train"], val_loss=losses["val"], score=score, **extra)
            if score > best or not os.path.exists(ckpt_path):
                best = max(best, score)
                save_checkpoint(ckpt_path, model, tokenizer, None, iter_num, best, extra=ckpt_extra)
                print(f"  kept the model of step {iter_num} (score {score:.4f})")
            t0 = time.time()
        if iter_num >= cfg.max_iters:
            break

        for _ in range(cfg.grad_accum_steps):
            with ctx:
                _, loss = model(*batch)
            loss = loss / cfg.grad_accum_steps
            batch = get_batch_fns["train"]()
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip if cfg.grad_clip else float("inf"))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt, t0 = t1 - t0, t1
        if iter_num % cfg.log_interval == 0:
            lossf = loss.item() * cfg.grad_accum_steps
            print(f"iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, grad norm {grad_norm.item():.2f}, "
                  f"time {dt * 1000:.0f}ms", flush=True)
            log.write(kind="train", step=iter_num, loss=lossf, lr=lr, grad_norm=grad_norm.item(), ms_per_step=dt * 1000)
        iter_num += 1
    return best


def build_optimizer(model, cfg):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": nodecay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))
