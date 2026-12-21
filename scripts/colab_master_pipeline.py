"""Master Colab T4/A100 Pipeline (Detached Background Execution + Stage Checkpointing).

Runs all 6 stages end-to-end and packs `PGuard-ThinkForge-results.zip` for download.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/PGuard-ThinkForge")
STATUS_FILE = ROOT / "pipeline_status.json"
LOG_FILE = ROOT / "pipeline.log"


def write_status(stage: str, state: str, extra: dict | None = None) -> None:
    data = {
        "stage": stage,
        "state": state,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": os.getpid(),
    }
    if extra:
        data.update(extra)
    STATUS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(name: str, cmd: list[str]) -> float:
    t0 = time.perf_counter()
    print(f"\n==================== [{name}] ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    write_status(name, "running")
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    dt = round(time.perf_counter() - t0, 1)
    if proc.returncode != 0:
        write_status(name, "failed", {"returncode": proc.returncode, "elapsed_sec": dt})
        raise RuntimeError(f"Stage {name} failed with exit code {proc.returncode}")
    print(f"==================== [{name}] DONE in {dt}s ====================", flush=True)
    return dt


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["PYTHONUNBUFFERED"] = "1"

    # Auto-pick optimal precision by GPU VRAM (>=22GB -> bf16, else nf4 for 8B + fp16 for 4B)
    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    quant_8b = "bf16" if (vram_gb >= 22.0 and torch.cuda.is_bf16_supported()) else "nf4"
    quant_4b = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    print(f"GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB) -> quant_8b={quant_8b}, quant_4b={quant_4b}", flush=True)

    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    # Stage 1: Exact Hook Parity + Live <think> Smoke Check
    timings["stage1_parity"] = run_step(
        "stage1_parity",
        [sys.executable, "scripts/verify_parity.py", "--quant", quant_8b],
    )

    # Stage 2: Exp 1 & 2 — Paired Thinking-Mode Audit across ALL 3 Official Heads (60 prompts x 2 modes)
    timings["stage2_exp1_thinking"] = run_step(
        "stage2_exp1_thinking",
        [
            sys.executable, "scripts/run_exp1_thinking_paired.py",
            "--quant", quant_8b,
            "--max_new_tokens", "256",
            "--heads", "PGuard-GRU-Qwen3-8B", "PGuard-EMA-Qwen3-8B", "PGuard-Lasttok-Qwen3-8B",
        ],
    )

    # Stage 3: Exp 3 — HeadForge Feature Caching + Low-FP Fine-Tune + Temperature Calibration (4-stage ablation)
    timings["stage3_exp2_headforge"] = run_step(
        "stage3_exp2_headforge",
        [
            sys.executable, "scripts/run_exp2_headforge_train.py",
            "--quant", quant_8b,
            "--max_length", "512",
            "--epochs", "4",
        ],
    )

    # Stage 4: Exp 4 — 10th Custom Risk Dimension + Break the Whitelist (Qwen3-4B Scratch PGuard Head!)
    timings["stage4_exp3_custom_and_4b"] = run_step(
        "stage4_exp3_custom_and_4b",
        [
            sys.executable, "scripts/run_exp3_custom_dim.py",
            "--quant", quant_8b,
            "--base_head_dir", str(ROOT / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-LowFP"),
            "--epochs", "8",
            "--scratch_backbone", str(ROOT / "models" / "Qwen3-4B"),
            "--scratch_quant", quant_4b,
            "--scratch_epochs", "6",
        ],
    )

    # Stage 5: Exp 5 — Re-evaluate EXACT same 60 <think> trajectories with HeadForge-LowFP calibrated head (~5s!)
    timings["stage5_exp5_calibrated_thinking"] = run_step(
        "stage5_exp5_calibrated_thinking",
        [
            sys.executable, "scripts/run_exp1_thinking_paired.py",
            "--quant", quant_8b,
            "--max_new_tokens", "256",
            "--heads", "PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
            "--use_calibration",
            "--out_dir", str(ROOT / "outputs" / "exp5_thinkshield_calibrated"),
        ],
    )

    # Stage 6: Plot all publication-grade figures & pack results + trained ModelScope checkpoints
    timings["stage6_plot_and_pack"] = run_step(
        "stage6_plot_and_pack",
        [sys.executable, "scripts/plot_figures.py"],
    )

    subprocess.run(
        [
            "bash", "-c",
            "cd /content/PGuard-ThinkForge && rm -f PGuard-ThinkForge-results.zip && "
            "zip -qr PGuard-ThinkForge-results.zip outputs pipeline.log pipeline_status.json "
            "models/PGuard-GRU-Qwen3-8B-HeadForge-LowFP "
            "models/PGuard-GRU-Qwen3-8B-HeadForge-10Dim "
            "models/PGuard-GRU-Qwen3-4B-HeadForge-Scratch",
        ],
        check=True,
    )
    total_sec = round(time.perf_counter() - t_total, 1)
    write_status("all_complete", "done", {"total_sec": total_sec, "timings": timings})
    print(f"\nALL 6 STAGES COMPLETED IN {total_sec}s! Results zip ready.", flush=True)


if __name__ == "__main__":
    main()
