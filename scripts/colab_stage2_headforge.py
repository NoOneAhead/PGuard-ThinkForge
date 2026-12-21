"""Stage B: Run Exp 3 (HeadForge Feature Caching + Low-FP Fine-Tune + Calibration) with live IOPub streaming."""
import os
import subprocess
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
cmd = [
    sys.executable, "-u", "/content/PGuard-ThinkForge/scripts/run_exp2_headforge_train.py",
    "--quant", "nf4",
    "--max_length", "512",
    "--epochs", "4",
]
print(">>> STAGE B:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, cwd="/content/PGuard-ThinkForge", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Stage B failed with rc={rc}")
print("=== STAGE B COMPLETE ===", flush=True)
