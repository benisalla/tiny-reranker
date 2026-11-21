"""
Graphs from the training logs (checkpoints/*.metrics.jsonl) and the benchmark (docs/assets/results.json).

    python scripts/plot_metrics.py              # -> docs/assets/plots/*.png

    training_<modality>.png   listwise loss and validation score: tiny-bert init vs random init
    text_benchmark.png        MRR@10 on every text test set: first stage alone, then reranked by each model
    media_benchmark.png       image / audio R@1, R@5, R@10: tiny-embedder alone, then reranked
    latency.png               ms per query on MPS and CPU
    ../results.md             the same numbers as markdown tables (pasted into the README)
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a3a29c"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
COLOR = {"bm25": GRAY, "embedder": YELLOW, "text": BLUE, "image": BLUE, "audio": BLUE, "text_scratch": ORANGE,
         "image_scratch": ORANGE, "audio_scratch": ORANGE, "minilm": AQUA}
SHORT = {"bm25": "BM25 alone", "embedder": "tiny-embedder alone", "text": "+ tiny-reranker", "image": "+ tiny-reranker",
         "audio": "+ tiny-reranker", "text_scratch": "+ random-init reranker", "image_scratch": "+ random-init reranker",
         "audio_scratch": "+ random-init reranker", "minilm": "+ MiniLM-L6 (reference)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11,
    "axes.titlecolor": INK, "legend.frameon": False, "axes.axisbelow": True,
})


def read(path):
    if not os.path.exists(path):
        return [], []
    rows = [json.loads(line) for line in open(path)]
    return [r for r in rows if r["kind"] == "train"], [r for r in rows if r["kind"] == "eval"]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)
    print(f"  {os.path.join(out, name)}")


def training(ckpt_dir, out, modality):
    runs = [(modality, BLUE, "tiny-bert init"), (f"{modality}_scratch", ORANGE, "random init")]
    logs = {n: read(os.path.join(ckpt_dir, f"{n}.pt.metrics.jsonl")) for n, _, _ in runs}
    if not any(t for t, _ in logs.values()):
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, c, label in runs:
        tr, ev = logs[n]
        if tr:
            a.plot([r["step"] for r in tr], [r["loss"] for r in tr], color=c, alpha=0.35, linewidth=1)
        if ev:
            a.plot([r["step"] for r in ev], [r["val_loss"] for r in ev], color=c, label=f"{label} (val)")
            xs, ys = [r["step"] for r in ev], [r["score"] for r in ev]
            b.plot(xs, ys, color=c, marker="o", markersize=4, label=label)
            b.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                       fontsize=9, color=INK)
    a.set_title(f"{modality}: listwise loss (faint: train, line: validation)")
    a.set_xlabel("step")
    b.set_title("validation " + ("MRR@10 (31 candidates)" if modality == "text" else "R@1 among 32 hard candidates"))
    b.set_xlabel("step")
    a.legend(), b.legend()
    save(fig, out, f"training_{modality}.png")


def bars(ax, groups, series, values, fmt="{:.2f}"):
    """Grouped bars with a value on each bar (some colors are light: the number carries the reading)."""
    n = len(series)
    w = 0.8 / n
    for j, s in enumerate(series):
        xs = [i + (j - (n - 1) / 2) * w for i in range(len(groups))]
        ys = [values.get((g, s)) for g in groups]
        for x, y in zip(xs, ys):
            if y is None:
                continue
            ax.bar(x, y, w * 0.92, color=COLOR.get(s, GRAY), label=SHORT.get(s, s))
            ax.annotate(fmt.format(y), (x, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5,
                        color=INK)
    handles = {}
    for h, l in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(l, h)
    ax.legend(handles.values(), handles.keys(), fontsize=8, ncol=min(5, len(handles)), loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    ax.set_xticks(range(len(groups)))
    ax.grid(axis="x", visible=False)


def text_benchmark(res, out):
    t = res.get("text")
    if not t:
        return
    stages = [s for s in ("bm25", "embedder") if any(s in v["first_stage"] for v in t.values())]
    fig, axes = plt.subplots(1, len(stages), figsize=(6.2 * len(stages), 4.2), squeeze=False)
    for ax, stage in zip(axes[0], stages):
        sets = [k for k, v in t.items() if stage in v["first_stage"]]
        models = sorted({m for k in sets for m in t[k]["reranked"].get(stage, {})},
                        key=lambda m: ["text", "text_scratch", "minilm"].index(m) if m in ("text", "text_scratch", "minilm") else 9)
        vals = {}
        for k in sets:
            vals[(k, stage)] = t[k]["first_stage"][stage]["mrr@10"]
            for m in models:
                vals[(k, m)] = t[k]["reranked"][stage][m]["mrr@10"]
        bars(ax, sets, [stage] + models, vals)
        ax.set_xticklabels([t[k]["label"] for k in sets], fontsize=8.5)
        ax.set_title(f"MRR@10 · rerank the {'BM25' if stage == 'bm25' else 'tiny-embedder'} top-100")
        ax.set_ylim(0, 1)
    save(fig, out, "text_benchmark.png")


def media_benchmark(res, out):
    mods = [m for m in ("image", "audio") if m in res and res[m].get("reranked")]
    if not mods:
        return
    fig, axes = plt.subplots(1, len(mods), figsize=(6 * len(mods), 4), squeeze=False)
    for ax, m in zip(axes[0], mods):
        r = res[m]
        ks = ["recall@1", "recall@5", "recall@10"]
        models = [x for x in (m, f"{m}_scratch") if x in r["reranked"]]
        vals = {(k, "embedder"): r["first_stage"]["embedder"][k] for k in ks}
        vals.update({(k, x): r["reranked"][x][k] for k in ks for x in models})
        bars(ax, ks, ["embedder"] + models, vals)
        ax.set_xticklabels(["R@1", "R@5", "R@10"])
        name = "Flickr30k test · text → image" if m == "image" else "Clotho test · text → audio"
        ax.set_title(f"{name} · rerank the tiny-embedder top-{r['k']}")
        ax.set_ylim(0, 1)
    save(fig, out, "media_benchmark.png")


def latency(res, out):
    lat = res.get("latency")
    if not lat:
        return
    names = list(lat)
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.45 * len(names)))
    devices = [d for d in ("mps", "cpu") if any(d in v for v in lat.values())]
    h = 0.8 / len(devices)
    for j, d in enumerate(devices):
        for i, n in enumerate(names):
            if d in lat[n]:
                y = i + (j - (len(devices) - 1) / 2) * h
                ax.barh(y, lat[n][d], h * 0.9, color=[BLUE, ORANGE][j], label=d.upper() if i == 0 else None)
                ax.annotate(f"{lat[n][d]:.0f} ms", (lat[n][d], y), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} ({lat[n]['candidates']} cand.)" for n in names], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("ms per query (all candidates in one call)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, out, "latency.png")


def markdown(res, path):
    """results.json -> markdown tables (first stage, then each reranker with the change)."""
    names = res.get("names", {})
    out = []
    keys = ["mrr@10", "ndcg@10", "recall@1", "recall@5"]
    for name, t in res.get("text", {}).items():
        out += [f"**{t['label']}** ({t['queries']} queries, {t['passages']:,} passages, rerank top-{t['k']})", "",
                "| | " + " | ".join(k.replace("recall", "R") for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for stage, base in t["first_stage"].items():
            out.append(f"| {names.get(stage, stage)} alone | " + " | ".join(f"{base[k]:.3f}" for k in keys) + " |")
            for m, v in t["reranked"].get(stage, {}).items():
                out.append(f"| + {names.get(m, m)} | " + " | ".join(f"{v[k]:.3f} ({v[k] - base[k]:+.3f})" for k in keys) + " |")
        out.append("")
    for m in ("image", "audio"):
        r = res.get(m)
        if not r or not r.get("reranked"):
            continue
        ks = ["recall@1", "recall@5", "recall@10"]
        base = r["first_stage"]["embedder"]
        title = "Flickr30k test, caption -> picture" if m == "image" else "Clotho test, caption -> sound"
        out += [f"**{title}** ({r['queries']} captions, {r['media']} candidates, rerank tiny-embedder's top-{r['k']})", "",
                "| | R@1 | R@5 | R@10 |", "|---|---|---|---|",
                "| tiny-embedder alone | " + " | ".join(f"{base[k]:.3f}" for k in ks) + " |"]
        for n, v in r["reranked"].items():
            out.append(f"| + {names.get(n, n)} | " + " | ".join(f"{v[k]:.3f} ({v[k] - base[k]:+.3f})" for k in ks) + " |")
        out.append("")
    if res.get("latency"):
        out += ["| Latency per query | candidates | MPS | CPU | params |", "|---|---|---|---|---|"]
        for n, v in res["latency"].items():
            p = res.get("models", {}).get(n, {}).get("params")
            ms = lambda d: f"{v[d]:.0f} ms" if d in v else "-"  # noqa: E731
            out.append(f"| {names.get(n, n)} | {v['candidates']} | {ms('mps')} | {ms('cpu')} | "
                       + (f"{p / 1e6:.1f}M" if p else "-") + " |")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"  {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--results", default="docs/assets/results.json")
    p.add_argument("--out", default="docs/assets/plots")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for m in ("text", "image", "audio"):
        training(args.ckpt_dir, args.out, m)
    res = json.load(open(args.results)) if os.path.exists(args.results) else {}
    text_benchmark(res, args.out)
    media_benchmark(res, args.out)
    latency(res, args.out)
    if res:
        markdown(res, os.path.join(os.path.dirname(args.out.rstrip("/")), "results.md"))


if __name__ == "__main__":
    main()
