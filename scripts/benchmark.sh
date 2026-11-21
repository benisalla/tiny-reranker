#!/usr/bin/env bash
# Everything: data, the 6 rerankers (3 modalities x {tiny-bert init, random init}), the benchmark, the graphs.
#
#   bash scripts/benchmark.sh                # a few hours on an M-series Mac
#   QUICK=1 bash scripts/benchmark.sh        # 20 steps each on the CPU, 50 test queries, into /tmp: checks it all works
#   python scripts/sanity_check.py           # seconds, CPU: each reranker overfits one small batch
#
# Needs: tiny-bert's pre-trained checkpoint (BERT=...), and for image / audio tiny-embedder's data + final models
# (TINY_EMBEDDER=~/personal/tiny-embedder, see tiny_reranker/embedder.py). Long runs share the GPU through
# ~/personal/gpu_slot.py when it exists (every GPU job: training, mining, evaluation). One job at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
BERT=${BERT:-../tiny-bert/checkpoints/pretrain.pt}
EMB=${TINY_EMBEDDER:-$HOME/personal/tiny-embedder}
SLOT=""; [ -f "$HOME/personal/gpu_slot.py" ] && SLOT="$PY $HOME/personal/gpu_slot.py --"
export PYTHONUNBUFFERED=1

if [ "${QUICK:-0}" = "1" ]; then
    OUT=/tmp/tiny-reranker-quick; CKPT=$OUT/checkpoints; LOGS=$OUT/logs; SITE=$OUT/docs
    TEXT_STEPS=20; IMAGE_STEPS=20; AUDIO_STEPS=20; EVAL_EVERY=10
    DEV="--device cpu --eval_queries 20 --eval_iters 2"; SLOT=""
    LIMIT="--max_queries 50 --device cpu --latency_devices cpu --no_reference"
else
    CKPT=checkpoints; LOGS=logs; SITE=docs
    TEXT_STEPS=6000; IMAGE_STEPS=8000; AUDIO_STEPS=4000; EVAL_EVERY=500; LIMIT=""; DEV=""
fi
mkdir -p "$CKPT" "$LOGS" "$SITE/assets/plots"
steps() { echo "--max_iters $1 --lr_decay_iters $1 --eval_interval $EVAL_EVERY --out_dir $CKPT --bert_ckpt $BERT $DEV"; }
stage() { echo; echo "== $(date +%H:%M) $*"; }
train() {  # train <name> <modality> <init> <steps> [flags...]
    local name=$1 modality=$2 init=$3 n=$4; shift 4
    [ -f "$CKPT/$name.pt.trained" ] && { echo "   $name already trained: kept (delete $CKPT/$name.pt.trained to retrain)"; return; }
    $SLOT $PY scripts/train.py --modality "$modality" --init_from "$init" $(steps "$n") --ckpt_name "$name.pt" "$@" \
        > "$LOGS/$name.log" 2>&1
    touch "$CKPT/$name.pt.trained"
}

stage "data"
[ -f data/text/eval/scifact.json ] || $PY scripts/prepare_data.py --modality text > "$LOGS/prepare_text.log" 2>&1
for m in image audio; do
    if [ -d "$EMB/data/$m" ] && [ ! -f "data/$m/test.npz" ]; then
        $PY scripts/prepare_data.py --modality $m > "$LOGS/prepare_$m.log" 2>&1
    fi
    if [ -f "$EMB/checkpoints/$m.DONE" ] && [ -f "data/$m/test.npz" ]; then
        $PY -c "import numpy as np,sys; sys.exit('topk' in np.load('data/$m/test.npz'))" && \
            $SLOT $PY scripts/prepare_data.py --modality $m --mine > "$LOGS/mine_$m.log" 2>&1
    fi
done

stage "text: tiny-bert init, then random init (listwise, 1 positive + 7 BM25 negatives)"
train text text bert $TEXT_STEPS
train text_scratch text scratch $TEXT_STEPS
[ "${QUICK:-0}" = "1" ] || touch "$CKPT/text.DONE"

for m in image audio; do
    $PY -c "import numpy as np,sys; sys.exit('hard_negs' not in np.load('data/$m/train.npz'))" 2>/dev/null \
        || { echo "   no data/$m with tiny-embedder hard negatives yet: skipped"; continue; }
    S=$([ $m = image ] && echo $IMAGE_STEPS || echo $AUDIO_STEPS)
    stage "$m: tiny-bert init, then random init (1 positive + 7 tiny-embedder hard negatives)"
    train $m $m bert $S --max_len 64 --learning_rate 2e-4 --min_lr 2e-5
    train ${m}_scratch $m scratch $S --max_len 64 --learning_rate 2e-4 --min_lr 2e-5
    [ "${QUICK:-0}" = "1" ] || touch "$CKPT/$m.DONE"
done

stage "benchmark every model on the same held-out data"
$SLOT $PY scripts/evaluate_all.py --ckpt_dir "$CKPT" $LIMIT --out "$SITE/assets/results.json" > "$LOGS/evaluate_all.log" 2>&1
$PY scripts/sanity_check.py > "$LOGS/sanity_check.log" 2>&1
$PY scripts/plot_metrics.py --ckpt_dir "$CKPT" --results "$SITE/assets/results.json" --out "$SITE/assets/plots"
stage "done"

# publish the finished checkpoints to the family's model store (~/.cache/tiny-models, or $TINY_MODELS),
# where tiny-nn-search and tiny-rag load them; RELEASE=1 also uploads them to this repo's GitHub release
if [ "${QUICK:-0}" != "1" ]; then
    stage "publish the finished checkpoints"
    $PY scripts/publish_models.py --checkpoints "$CKPT" $([ "${RELEASE:-0}" = "1" ] && echo --release)
    stage "website examples: the finished rerankers' order next to the first stage's (CPU)"
    $PY scripts/export_examples.py --ckpt_dir "$CKPT"
fi
