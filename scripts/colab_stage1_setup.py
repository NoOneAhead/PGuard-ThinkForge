"""Colab setup & HuggingFace fast download + parity check (live IOPub streaming)."""
import os
import subprocess
import sys
import time
from pathlib import Path


def run_stream(cmd, cwd=None):
    print(f">>> RUN: {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


t0 = time.perf_counter()
print("=== [1/4] VM Hardware ===", flush=True)
run_stream(["bash", "-c", "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv; free -h | head -2; df -h /content | tail -1"])

print("=== [2/4] Unzipping PGuard-ThinkForge & Checking Packages ===", flush=True)
if not Path("/content/PGuard-ThinkForge/pguard_thinkforge/heads.py").is_file():
    run_stream(["bash", "-c", "unzip -oq /content/PGuard-ThinkForge-notebook.zip -d /content"])
run_stream([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=4.51.0", "bitsandbytes>=0.45.0", "accelerate>=1.0.0",
    "huggingface_hub>=0.25.0", "safetensors>=0.4.5", "scikit-learn",
    "matplotlib", "pandas", "tqdm", "einops", "fastapi", "uvicorn",
])

print("=== [3/4] Downloading Qwen3 & Official PGuard Heads from Hugging Face ===", flush=True)
from huggingface_hub import snapshot_download

models_dir = Path("/content/PGuard-ThinkForge/models")
models_dir.mkdir(parents=True, exist_ok=True)
repos = [
    ("Alibaba-AAIG/PGuard-GRU-Qwen3-8B", "PGuard-GRU-Qwen3-8B"),
    ("Alibaba-AAIG/PGuard-EMA-Qwen3-8B", "PGuard-EMA-Qwen3-8B"),
    ("Alibaba-AAIG/PGuard-Lasttok-Qwen3-8B", "PGuard-Lasttok-Qwen3-8B"),
    ("Qwen/Qwen3-8B", "Qwen3-8B"),
    ("Qwen/Qwen3-4B", "Qwen3-4B"),
]
for repo, name in repos:
    target = models_dir / name
    # Check both config.json and at least one weight file
    has_weights = any(target.glob("*.safetensors")) or (target / "pytorch_model.bin").is_file()
    if not ((target / "config.json").is_file() and has_weights):
        ts = time.perf_counter()
        print(f"Downloading {repo} -> {target} ...", flush=True)
        snapshot_download(repo_id=repo, local_dir=str(target))
        print(f"  Done {repo} in {time.perf_counter() - ts:.1f}s", flush=True)
    else:
        print(f"Already cached: {target}", flush=True)

print(f"=== [4/4] Running Parity & Live <think> Smoke Check (setup took {time.perf_counter()-t0:.1f}s) ===", flush=True)
run_stream([sys.executable, "/content/PGuard-ThinkForge/scripts/verify_parity.py", "--quant", "nf4"])
