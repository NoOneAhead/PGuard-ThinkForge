"""Stage D: Run Exp 1, 2 & 5 (Paired Thinking Audit across 3 official heads + HeadForge-LowFP), plot figures, and pack zip."""
import os
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def run_stream(cmd):
    print(">>> RUN:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/content/PGuard-ThinkForge", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Failed (rc={rc}): {cmd}")

# 1. Generate paired trajectories ONCE & score 3 official heads
run_stream([
    sys.executable, "-u", "/content/PGuard-ThinkForge/scripts/run_exp1_thinking_paired.py",
    "--quant", "nf4",
    "--max_new_tokens", "256",
    "--heads", "PGuard-GRU-Qwen3-8B", "PGuard-EMA-Qwen3-8B", "PGuard-Lasttok-Qwen3-8B",
])

# 2. Re-score exact same 60 <think> trajectories with our newly trained HeadForge-LowFP calibrated head (~5s!)
run_stream([
    sys.executable, "-u", "/content/PGuard-ThinkForge/scripts/run_exp1_thinking_paired.py",
    "--quant", "nf4",
    "--max_new_tokens", "256",
    "--heads", "PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
    "--use_calibration",
    "--out_dir", "/content/PGuard-ThinkForge/outputs/exp5_thinkshield_calibrated",
])

# 3. Generate publication-grade figures
run_stream([sys.executable, "-u", "/content/PGuard-ThinkForge/scripts/plot_figures.py"])

# 4. Pack all outputs + 3 trained checkpoints into one results zip (pure Python zipfile -> never misses `zip` CLI)
import zipfile
from pathlib import Path

root = Path("/content/PGuard-ThinkForge")
zpath = root / "PGuard-ThinkForge-results.zip"
targets = [
    root / "outputs",
    root / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
    root / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-10Dim",
    root / "models" / "PGuard-GRU-Qwen3-4B-HeadForge-Scratch",
]
with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for tgt in targets:
        if not tgt.exists():
            continue
        for fp in tgt.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(root).as_posix())
print(f"Packed {zpath} ({zpath.stat().st_size / (1024*1024):.2f} MB)", flush=True)
print("=== STAGE D COMPLETE ===", flush=True)
