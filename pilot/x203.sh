#!/usr/bin/env bash
# Single-stage launcher. Run each stage in the same vendor environment.
set -euo pipefail
cd "$(dirname "$0")/.."
LAB=${LAB:-"$HOME/skill2-lab"}
SIZE=${SIZE:-4B}
TAG=${TAG:-pilot01}
BASE_PY=${BASE_PY:-python3}
DTYPE=${DTYPE:-bfloat16}
stage=${1:-help}
if [[ ! $SIZE =~ ^[24]B$ || ! $TAG =~ ^[A-Za-z0-9_-]+$ || $LAB != /* ]]; then
    echo 'Use SIZE=4B or 2B, a simple TAG, and an absolute LAB path.' >&2
    exit 2
fi
envdir="$LAB/venv"
py="$envdir/bin/python"
model="$LAB/models/Qwen3.5-$SIZE"
out="$LAB/runs/$TAG-$SIZE"
export HF_HOME="$LAB/hf-cache"
device=()
if [[ -n ${GPU_INDEX:-} ]]; then
    device=(--device "$GPU_INDEX")
fi

probe() {
    local file="$out/$2-$(date +%Y%m%d-%H%M%S)-$$.json"
    "$1" pilot/check_metax_env.py --ops "${device[@]}" --out "$file"
    "$1" - "$file" "$DTYPE" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["torch_probe"]
if r["status"] != "checks_finished" or r["matmul_backward"].get(sys.argv[2]) != "ok":
    raise SystemExit("Check probe status, GPU allocation and precision before continuing.")
PY
}

run_model() {
    local mode=$1
    shift
    HF_HUB_OFFLINE=1 "$py" -u pilot/run_permit.py "$mode" --model "$model" \
        --dtype "$DTYPE" "${device[@]}" "$@"
}

case "$stage" in
    help|-h|--help)
        echo 'Usage: bash pilot/x203.sh probe|setup|check|download|verify|smoke|baseline|sanity|train|eval|compare'
        echo 'For train or eval, append single, local or viable. See pilot/X203实验手册.md.'
        exit 0 ;;
esac
mkdir -p "$out"
case "$stage" in
    probe)
        "$BASE_PY" --version
        df -h "$LAB"
        probe "$BASE_PY" base ;;
    setup)
        probe "$BASE_PY" before
        "$BASE_PY" - <<'PY'
import sys, torch
if sys.version_info < (3, 10) or tuple(map(int, torch.__version__.split(".")[:2])) < (2, 4):
    raise SystemExit("Use a compatible vendor environment with Python >=3.10 and torch >=2.4")
PY
        if [[ ! -e "$envdir" ]]; then
            "$BASE_PY" -m venv --system-site-packages "$envdir"
        fi
        original=$("$BASE_PY" -c 'import torch; print(torch.__file__)' | tail -n 1)
        check_torch() {
            "$py" -c 'import sys, torch, os; sys.exit(0 if os.path.samefile(sys.argv[1], torch.__file__) else "Different torch")' "$original"
        }
        check_torch
        "$py" -m pip install -r pilot/model_requirements.txt
        "$py" -m pip install --no-deps 'accelerate==1.13.0' 'peft==0.19.1'
        check_torch
        LAB="$LAB" BASE_PY="$BASE_PY" SIZE="$SIZE" TAG="$TAG" DTYPE="$DTYPE" bash pilot/x203.sh check ;;
    check)
        "$py" -m pip check
        "$py" -c 'import torch, peft, accelerate, transformers; from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration; print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__)'
        "$py" -m pip list --format=freeze > "$out/packages-$(date +%Y%m%d-%H%M%S)-$$.txt"
        probe "$py" ready
        "$py" pilot/test_permit.py
        "$py" pilot/permit_tasks.py ;;
    download)
        HF_HUB_OFFLINE=0 "$py" pilot/qwen_snapshot.py --size "$SIZE" --dir "$model" ;;
    verify)
        "$BASE_PY" pilot/qwen_snapshot.py --size "$SIZE" --dir "$model" --check-only ;;
    smoke)
        run_model eval --split smoke --out "$out/smoke" ;;
    baseline)
        for style in direct checklist; do
            if [[ -f "$out/$style/summary.json" ]]; then
                echo "Keeping completed $style"
                continue
            fi
            run_model eval --split dev --style "$style" --out "$out/$style"
        done
        "$py" pilot/compare_permit.py "$out/direct" "$out/checklist" ;;
    sanity)
        for steps in 1 20; do
            if [[ ! -f "$out/sanity-$steps/summary.json" ]]; then
                run_model train --objective viable --steps "$steps" --accum 1 --out "$out/sanity-$steps"
            fi
        done
        run_model eval --split smoke --adapter "$out/sanity-20" --out "$out/reloaded" ;;
    train|eval)
        method=${2:-}
        case "$method" in
            single|local|viable) ;;
            *) echo 'Specify single, local or viable.' >&2; exit 2 ;;
        esac
        if [[ $stage == train ]]; then
            run_model train --objective "$method" --out "$out/train-$method"
        else
            run_model eval --split dev --adapter "$out/train-$method" --out "$out/eval-$method"
        fi ;;
    compare)
        for ref in direct checklist eval-single eval-local; do
            "$py" pilot/compare_permit.py "$out/$ref" "$out/eval-viable"
        done ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
