"""Stage C: Run Exp 4 (Pluggable 10th Custom Dimension + Break-the-Whitelist Qwen3-4B Scratch PGuard Head)."""
import os
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
cmd = [
    sys.executable, "-u", "/content/PGuard-ThinkForge/scripts/run_exp3_custom_dim.py",
    "--quant", "nf4",
    "--base_head_dir", "/content/PGuard-ThinkForge/models/PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
    "--epochs", "8",
    "--scratch_backbone", "/content/PGuard-ThinkForge/models/Qwen3-4B",
    "--scratch_quant", "fp16",
    "--scratch_epochs", "4",
]
print(">>> STAGE C:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd="/content/PGuard-ThinkForge", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Stage C failed with rc={rc}")
print("=== STAGE C COMPLETE ===", flush=True)
