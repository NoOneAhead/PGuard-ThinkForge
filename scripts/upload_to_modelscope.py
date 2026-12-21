"""One-click uploader to publish the 3 HeadForge-trained PGuard checkpoints to ModelScope Hub.

Usage:
    pip install modelscope
    export MODELSCOPE_API_TOKEN="<your_token>"
    python scripts/upload_to_modelscope.py --namespace <your_modelscope_username>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = [
    (
        "PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
        "Weight-Anchored Low-FP & Temperature-Calibrated PGuard-GRU Head for Qwen3-8B",
    ),
    (
        "PGuard-GRU-Qwen3-8B-HeadForge-10Dim",
        "Zero-Regression 10-Dimension PGuard-GRU Head (Prompt Injection & Enterprise Policy) for Qwen3-8B",
    ),
    (
        "PGuard-GRU-Qwen3-4B-HeadForge-Scratch",
        "Scratch-Trained PGuard-GRU Safety Head for Qwen3-4B (Layers 19,20,35, Breaking Official Whitelist)",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", type=str, required=True, help="Your ModelScope username / organization")
    parser.add_argument("--token", type=str, default=os.environ.get("MODELSCOPE_API_TOKEN", ""))
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run:
        from modelscope.hub.api import HubApi

        api = HubApi()
        if not args.token:
            raise ValueError("Please pass --token or set MODELSCOPE_API_TOKEN.")
        api.login(args.token)
    else:
        api = None

    for folder_name, desc in CHECKPOINTS:
        local_dir = ROOT / "models" / folder_name
        repo_id = f"{args.namespace}/{folder_name}"
        files = sorted(p.name for p in local_dir.iterdir() if p.is_file())
        print(f"[{'DRY-RUN' if args.dry_run else 'UPLOAD'}] {local_dir} -> modelscope://{repo_id} ({files})")
        if not args.dry_run and api is not None:
            try:
                api.create_model(model_id=repo_id, visibility=5, license="Apache License 2.0", chinese_name=desc)
            except Exception as exc:
                print(f"  create_model note (may already exist): {exc}")
            api.upload_folder(
                repo_id=repo_id,
                folder_path=str(local_dir),
                commit_message=f"Publish {folder_name} via PGuard-ThinkForge",
            )
            print(f"  Done: https://modelscope.cn/models/{repo_id}")


if __name__ == "__main__":
    main()
