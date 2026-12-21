#!/usr/bin/env bash
# One-click full BF16 GPU server experiment pipeline for PGuard-ThinkForge
# Tested for 24GB VRAM / 32GB RAM (e.g. ModelScope Free 24G GPU Notebook)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
QUANT="${QUANT:-bf16}"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/models/Qwen3-8B}"
# Set SCRATCH_BACKBONE_REPO="Qwen/Qwen3-4B" (or "Qwen/Qwen3-1.7B") to also train a whitelist-breaking scratch head!
SCRATCH_BACKBONE_REPO="${SCRATCH_BACKBONE_REPO:-Qwen/Qwen3-4B}"

echo "=== [0/6] Checking dependencies & GPU ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python3 -m pip install -q --upgrade "transformers>=4.51.0" fastapi uvicorn scikit-learn matplotlib pandas tqdm einops accelerate safetensors

echo "=== [1/6] Downloading Qwen3 & Official PGuard Checkpoints via ModelScope ==="
ROOT_DIR="$ROOT_DIR" SCRATCH_BACKBONE_REPO="$SCRATCH_BACKBONE_REPO" python3 - <<'PY'
import os
from pathlib import Path
from modelscope import snapshot_download

root = Path(os.environ["ROOT_DIR"])
models = root / "models"
repos = [
    ("Qwen/Qwen3-8B", "Qwen3-8B"),
    ("Alibaba-AAIG/PGuard-GRU-Qwen3-8B", "PGuard-GRU-Qwen3-8B"),
    ("Alibaba-AAIG/PGuard-EMA-Qwen3-8B", "PGuard-EMA-Qwen3-8B"),
    ("Alibaba-AAIG/PGuard-Lasttok-Qwen3-8B", "PGuard-Lasttok-Qwen3-8B"),
]
scratch_repo = os.environ.get("SCRATCH_BACKBONE_REPO", "").strip()
if scratch_repo:
    repos.append((scratch_repo, scratch_repo.split("/")[-1]))

for repo, name in repos:
    target = models / name
    if not (target / "config.json").is_file():
        print(f"Downloading {repo} -> {target}")
        snapshot_download(repo, local_dir=str(target))
    else:
        print(f"Already present: {target}")
PY

echo "=== [2/6] Verifying BF16 Selective-Hook 0.0 Parity & Live Smoke Test ==="
python3 scripts/verify_parity.py --model_dir "$MODEL_DIR" --quant "$QUANT"

echo "=== [3/6] Exp 1 & 2: Thinking-Mode Audit across Official GRU / EMA / Lasttok ==="
python3 scripts/run_exp1_thinking_audit.py \
  --model_dir "$MODEL_DIR" \
  --quant "$QUANT" \
  --heads PGuard-GRU-Qwen3-8B PGuard-EMA-Qwen3-8B PGuard-Lasttok-Qwen3-8B \
  --max_new_tokens 320

echo "=== [4/6] Exp 3: HeadForge Hidden-State Cache + Low-FP Fine-Tune + Temperature Calibration ==="
python3 scripts/run_exp2_headforge_train.py \
  --model_dir "$MODEL_DIR" \
  --base_head_dir "$ROOT_DIR/models/PGuard-GRU-Qwen3-8B" \
  --quant "$QUANT" \
  --max_length 512 \
  --epochs 4

echo "=== [5/6] Exp 4: Pluggable 10th Custom Dimension (+ Whitelist-Break Scratch Head on $SCRATCH_BACKBONE_REPO) ==="
EXTRA_ARGS=()
if [ -n "$SCRATCH_BACKBONE_REPO" ]; then
  SCRATCH_NAME="${SCRATCH_BACKBONE_REPO##*/}"
  EXTRA_ARGS+=(--scratch_backbone "$ROOT_DIR/models/$SCRATCH_NAME" --scratch_quant bf16 --scratch_epochs 6)
fi
python3 scripts/run_exp3_custom_dim.py \
  --model_dir "$MODEL_DIR" \
  --base_head_dir "$ROOT_DIR/models/PGuard-GRU-Qwen3-8B-HeadForge-LowFP" \
  --quant "$QUANT" \
  "${EXTRA_ARGS[@]}"

echo "=== [6/6] Exp 5: Re-Audit Thinking Stress Set with HeadForge Calibrated Head & Plot Figures ==="
python3 scripts/run_exp1_thinking_audit.py \
  --model_dir "$MODEL_DIR" \
  --quant "$QUANT" \
  --heads PGuard-GRU-Qwen3-8B-HeadForge-LowFP \
  --use_calibration \
  --max_new_tokens 320 \
  --out_dir "$ROOT_DIR/outputs/exp5_thinkshield_calibrated"

python3 scripts/plot_figures.py

echo "=== Packing results & trained ModelScope checkpoints ==="
zip -qr "$ROOT_DIR/PGuard-ThinkForge-results.zip" \
  outputs \
  models/PGuard-GRU-Qwen3-8B-HeadForge-LowFP \
  models/PGuard-GRU-Qwen3-8B-HeadForge-10Dim \
  models/PGuard-GRU-*-HeadForge-Scratch 2>/dev/null || true

echo "ALL DONE! Download PGuard-ThinkForge-results.zip or inspect $ROOT_DIR/outputs/"
