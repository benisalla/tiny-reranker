#!/usr/bin/env bash
# Everything: data, the 6 rerankers (3 modalities x {tiny-bert init, random init}), the benchmark, the graphs.
#
#   bash scripts/benchmark.sh                # many GPU hours on an M-series Mac (the estimate is printed first)
#   QUICK=1 bash scripts/benchmark.sh        # CPU only: tiny-bert's dev model, 20 steps each, 2,000 media per split
#                                            # mined with tiny-embedder's QUICK models, 50 test queries, all in /tmp
#   TEXT_STEPS=4000 bash scripts/benchmark.sh
#   python scripts/sanity_check.py           # seconds, CPU: each reranker overfits one small batch
#
# Needs: tiny-bert's pre-trained checkpoint (BERT=...), and for image / audio tiny-embedder's data + final models
# (TINY_EMBEDDER=~/personal/tiny-embedder, see tiny_reranker/embedder.py; QUICK=1 uses the models of its own QUICK
# run in /tmp/tiny-embedder-quick). Long runs share the GPU through ~/personal/gpu_slot.py when it exists (every
# GPU job: training, mining, evaluation). One job at a time.
# NO_BERT=1: tiny-bert is not trained yet: text, image, audio only, random init (tiny-bert's tokenizer), no *_scratch
# copies (they would be the same models).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
EMB=${TINY_EMBEDDER:-$HOME/personal/tiny-embedder}
SLOT=""; [ -f "$HOME/personal/gpu_slot.py" ] && SLOT="$PY $HOME/personal/gpu_slot.py --"
export PYTHONUNBUFFERED=1

if [ "${QUICK:-0}" = "1" ]; then
    OUT=/tmp/tiny-reranker-quick; CKPT=$OUT/checkpoints; LOGS=$OUT/logs; SITE=$OUT/docs; DATA=$OUT/data
    BERT=${BERT:-checkpoints/dev/bert_dev.pt}
    TEXT_STEPS=20; IMAGE_STEPS=20; AUDIO_STEPS=20; EVAL_EVERY=10
    DEV="--device cpu --eval_queries 20 --eval_iters 2"; SLOT=""
    LIMIT="--max_queries 50 --device cpu --latency_devices cpu --no_reference"
    MEDIA_LIMIT="--limit 2000"; MINE_DEV="--device cpu"
    export TINY_EMBEDDER_CKPT=${TINY_EMBEDDER_CKPT:-/tmp/tiny-embedder-quick/checkpoints}
    mkdir -p "$DATA" "$SITE"; ln -sfn "$(pwd)/data/text" "$DATA/text"  # the real text data, read only
    cp docs/details.html "$SITE/details.html"; cp README.md "$OUT/README.md"  # filled like the real ones
else
    CKPT=checkpoints; LOGS=logs; SITE=docs; DATA=data
    BERT=${BERT:-../tiny-bert/checkpoints/pretrain.pt}
    TEXT_STEPS=${TEXT_STEPS:-10000}; IMAGE_STEPS=${IMAGE_STEPS:-10000}; AUDIO_STEPS=${AUDIO_STEPS:-6000}
    EVAL_EVERY=500; LIMIT=""; DEV=""; MEDIA_LIMIT=""; MINE_DEV=""
fi
mkdir -p "$CKPT" "$LOGS" "$SITE/assets/plots"
INIT=bert; [ "${NO_BERT:-0}" = "1" ] && INIT=scratch
steps() { echo "--max_iters $1 --lr_decay_iters $1 --eval_interval $EVAL_EVERY --out_dir $CKPT --data_dir $DATA --bert_ckpt $BERT $DEV"; }
stage() { echo; echo "== $(date +%H:%M) $*"; }
train() {  # train <name> <modality> <init> <steps> [flags...]
    local name=$1 modality=$2 init=$3 n=$4; shift 4
    [ -f "$CKPT/$name.pt.trained" ] && { echo "   $name already trained: kept (delete $CKPT/$name.pt.trained to retrain)"; return; }
    $SLOT $PY scripts/train.py --modality "$modality" --init_from "$init" $(steps "$n") --ckpt_name "$name.pt" "$@" \
        > "$LOGS/$name.log" 2>&1
    touch "$CKPT/$name.pt.trained"
}

stage "estimated time"
$PY scripts/estimate_time.py --ckpt_dir "$CKPT" --steps "$TEXT_STEPS,$IMAGE_STEPS,$AUDIO_STEPS"

stage "data"
[ -f data/text/gooaq/leak_filter.json ] || $PY scripts/prepare_data.py --modality text > "$LOGS/prepare_text.log" 2>&1
for m in image audio; do
    if [ -d "$EMB/data/$m" ]; then  # captions + media tables over tiny-embedder's files (kept when up to date)
        $PY scripts/prepare_data.py --modality $m --out "$DATA" $MEDIA_LIMIT > "$LOGS/prepare_$m.log" 2>&1
    fi
    if [ -f "${TINY_EMBEDDER_CKPT:-$EMB/checkpoints}/$m.DONE" ] && [ -f "$DATA/$m/test.npz" ]; then
        $PY -c "import numpy as np,sys; sys.exit('topk' in np.load('$DATA/$m/test.npz'))" && \
            $SLOT $PY scripts/prepare_data.py --modality $m --out "$DATA" --mine $MINE_DEV > "$LOGS/mine_$m.log" 2>&1
    fi
done
$PY scripts/prepare_data.py --summary --out "$DATA" > "$LOGS/data_summary.log" 2>&1

stage "text: tiny-bert init, then random init (listwise, 1 positive + 7 BM25 negatives)"
train text text $INIT $TEXT_STEPS
[ "$INIT" = scratch ] || train text_scratch text scratch $TEXT_STEPS
[ "${QUICK:-0}" = "1" ] || touch "$CKPT/text.DONE"

for m in image audio; do
    $PY -c "import numpy as np,sys; sys.exit('hard_negs' not in np.load('$DATA/$m/train.npz'))" 2>/dev/null \
        || { echo "   no $DATA/$m with tiny-embedder hard negatives yet: skipped"; continue; }
    S=$([ $m = image ] && echo $IMAGE_STEPS || echo $AUDIO_STEPS)
    # on top of tiny-embedder's finished model: its tower gives the media tokens, its similarity the base score, the
    # cross-encoder learns a correction (from scratch, the joint model stayed at chance). float32: bfloat16 stalled on MPS
    stage "$m: on tiny-embedder's $m model (1 positive + 7 tiny-embedder hard negatives)"
    train $m $m embedder $S --max_len 64 --dtype float32 --learning_rate 1e-4 --min_lr 1e-5
    [ "${QUICK:-0}" = "1" ] || touch "$CKPT/$m.DONE"
done
if [ "${QUICK:-0}" = "1" ]; then for n in text image audio; do [ -f "$CKPT/$n.pt" ] && touch "$CKPT/$n.DONE"; done; fi

stage "benchmark every model on the same held-out data"
$SLOT $PY scripts/evaluate_all.py --ckpt_dir "$CKPT" --data_dir "$DATA" $LIMIT --out "$SITE/assets/results.json" > "$LOGS/evaluate_all.log" 2>&1
$PY scripts/sanity_check.py > "$LOGS/sanity_check.log" 2>&1
$PY scripts/plot_metrics.py --ckpt_dir "$CKPT" --results "$SITE/assets/results.json" --out "$SITE/assets/plots" \
    --sources "$DATA/sources.json" --page "$SITE/details.html" --readme "$SITE/../README.md"
if [ "${QUICK:-0}" = "1" ]; then
    stage "website examples from the quick models (CPU, into $SITE)"
    $PY scripts/export_examples.py --ckpt_dir "$CKPT" --data_dir "$DATA" --docs "$SITE" > "$LOGS/export_examples.log" 2>&1
fi
stage "done"

# publish the finished checkpoints to the family's model store (~/.cache/tiny-models, or $TINY_MODELS),
# where tiny-nn-search and tiny-rag load them; RELEASE=1 also uploads them to this repo's GitHub release
if [ "${QUICK:-0}" != "1" ]; then
    stage "publish the finished checkpoints"
    $PY scripts/publish_models.py --checkpoints "$CKPT" $([ "${RELEASE:-0}" = "1" ] && echo --release)
    stage "website examples: the finished rerankers' order next to the first stage's (CPU)"
    $PY scripts/export_examples.py --ckpt_dir "$CKPT"
    $PY scripts/export_showcase.py --ckpt_dir "$CKPT"  # the website (docs/index.html) and the README examples
fi
