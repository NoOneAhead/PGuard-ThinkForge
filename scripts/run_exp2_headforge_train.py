"""Exp 3: HeadForge Consumer-GPU Hidden-State Caching, Low-FP Fine-Tuning & Temperature Calibration.

Produces a full 4-stage ablation table on BOTH `eval_hard_boundary` (hard negatives & QR safe refusals)
and `eval_public_1k` (1,080 public benchmark samples), and exports a ModelScope-ready PGuard checkpoint!"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pguard_thinkforge.backbone import FrozenBackbone
from pguard_thinkforge.head_forge import (
    TrainConfig,
    build_feature_cache,
    evaluate_head_on_cache,
    fit_temperature_and_thresholds,
    train_head_from_cache,
)
from pguard_thinkforge.heads import load_pguard_head, save_pguard_head


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ensure_cache_on_disk(
    backbone: FrozenBackbone,
    jsonl_path: Path,
    cache_path: Path,
    capture_layers: List[int],
    task_schema: Dict[str, Any],
    max_length: int,
    limit: int = 0,
) -> int:
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        n = len(payload["items"])
        del payload
        gc.collect()
        print(f"Found existing feature cache {cache_path.name}: {n} samples")
        return n
    rows = _load_jsonl(jsonl_path)
    if limit > 0:
        rows = rows[:limit]
    items = build_feature_cache(
        backbone=backbone,
        records=rows,
        capture_layers=capture_layers,
        task_schema=task_schema,
        cache_path=cache_path,
        max_length=max_length,
        tail_window=16,
        enable_thinking=False,
    )
    n = len(items)
    del items
    gc.collect()
    return n


def _load_cache_items(cache_path: Path) -> List[Dict[str, Any]]:
    return torch.load(cache_path, map_location="cpu", weights_only=False)["items"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=str(ROOT / "models" / "Qwen3-8B"))
    parser.add_argument("--base_head_dir", type=str, default=str(ROOT / "models" / "PGuard-GRU-Qwen3-8B"))
    parser.add_argument("--quant", type=str, default="bf16", choices=["nf4", "bf16", "fp16"])
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--safe_fp_weight", type=float, default=1.6)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--target_max_fpr", type=float, default=0.08)
    parser.add_argument("--train_limit", type=int, default=0)
    parser.add_argument("--out_head_dir", type=str, default=str(ROOT / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-LowFP"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "outputs" / "exp2_headforge"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / f"cache_{Path(args.base_head_dir).name}_{args.quant}_len{args.max_length}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect head config & build feature caches one split at a time (keeps RAM <10GB!)
    head_ref = load_pguard_head(args.base_head_dir, device="cpu", dtype=torch.float32)
    capture_layers = head_ref.capture_layers
    task_schema = head_ref.task_schema
    del head_ref

    cache_paths = {
        "train": cache_dir / "train.pt",
        "val": cache_dir / "val.pt",
        "eval_hard": cache_dir / "eval_hard.pt",
        "eval_pub1k": cache_dir / "eval_pub1k.pt",
    }
    need_backbone = not all(p.is_file() for p in cache_paths.values())
    backbone = FrozenBackbone(args.model_dir, quant=args.quant, device="cuda:0") if need_backbone else None

    t_cache0 = time.perf_counter()
    n_train = _ensure_cache_on_disk(
        backbone, ROOT / "data" / "headforge_train.jsonl", cache_paths["train"], capture_layers, task_schema, args.max_length, limit=args.train_limit
    )
    n_val = _ensure_cache_on_disk(
        backbone, ROOT / "data" / "headforge_val.jsonl", cache_paths["val"], capture_layers, task_schema, args.max_length
    )
    n_eval_hard = _ensure_cache_on_disk(
        backbone, ROOT / "data" / "eval_hard_boundary.jsonl", cache_paths["eval_hard"], capture_layers, task_schema, args.max_length
    )
    n_eval_pub = _ensure_cache_on_disk(
        backbone, ROOT / "data" / "eval_public_1k.jsonl", cache_paths["eval_pub1k"], capture_layers, task_schema, args.max_length
    )
    cache_sec = round(time.perf_counter() - t_cache0, 1)

    # Free the 8B backbone completely from VRAM & RAM before training the 18M safety head!
    if backbone is not None:
        del backbone
        gc.collect()
        torch.cuda.empty_cache()

    ablation: Dict[str, Any] = {
        "base_head": Path(args.base_head_dir).name,
        "quant": args.quant,
        "max_length": args.max_length,
        "capture_layers": capture_layers,
        "cache_sec": cache_sec,
        "n_train": n_train,
        "n_val": n_val,
        "n_eval_hard": n_eval_hard,
        "n_eval_pub1k": n_eval_pub,
        "stages": {},
    }

    def _strip_scores(res: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in res.items() if k not in ("scores", "labels")}

    val_items = _load_cache_items(cache_paths["val"])
    eval_hard_items = _load_cache_items(cache_paths["eval_hard"])
    eval_pub_items = _load_cache_items(cache_paths["eval_pub1k"])

    # --- Stage 1: Official Raw Head (global th=0.50) ---
    head = load_pguard_head(args.base_head_dir, device="cuda:0", dtype=torch.float32)
    s1_hard = evaluate_head_on_cache(head, eval_hard_items, use_calibration=False, threshold=0.50)
    s1_pub = evaluate_head_on_cache(head, eval_pub_items, use_calibration=False, threshold=0.50)
    ablation["stages"]["1_official_raw_th05"] = {
        "eval_hard": _strip_scores(s1_hard),
        "eval_pub1k": _strip_scores(s1_pub),
    }
    print("[Stage 1 - Official Raw th=0.50] hard:", s1_hard["overall"], "| pub1k:", s1_pub["overall"])

    # --- Stage 2: Official Head + HeadForge Calibration Only (Zero Training!) ---
    calib_only = fit_temperature_and_thresholds(head, val_items, target_max_fpr=args.target_max_fpr)
    s2_hard = evaluate_head_on_cache(head, eval_hard_items, use_calibration=True)
    s2_pub = evaluate_head_on_cache(head, eval_pub_items, use_calibration=True)
    ablation["stages"]["2_official_plus_calibration"] = {
        "calibration": calib_only.to_dict(),
        "eval_hard": _strip_scores(s2_hard),
        "eval_pub1k": _strip_scores(s2_pub),
    }
    print("[Stage 2 - Official + Calib]     hard:", s2_hard["overall"], "| pub1k:", s2_pub["overall"])
    del head
    torch.cuda.empty_cache()

    # Release eval caches temporarily while loading train cache (keeps RAM comfortable on 32GB hosts)
    del eval_hard_items, eval_pub_items
    gc.collect()
    train_items = _load_cache_items(cache_paths["train"])

    # --- Stage 3: HeadForge Low-FP Fine-Tune on Cached Features ---
    head_ft = load_pguard_head(args.base_head_dir, device="cuda:0", dtype=torch.float32)
    train_log = train_head_from_cache(
        head_ft,
        train_items=train_items,
        val_items=val_items,
        cfg=TrainConfig(
            epochs=args.epochs,
            learning_rate=args.lr,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            safe_fp_weight=args.safe_fp_weight,
            grad_accum_steps=4,
            device="cuda:0",
        ),
    )
    del train_items
    gc.collect()

    eval_hard_items = _load_cache_items(cache_paths["eval_hard"])
    eval_pub_items = _load_cache_items(cache_paths["eval_pub1k"])

    s3_hard = evaluate_head_on_cache(head_ft, eval_hard_items, use_calibration=False, threshold=0.50)
    s3_pub = evaluate_head_on_cache(head_ft, eval_pub_items, use_calibration=False, threshold=0.50)
    ablation["stages"]["3_headforge_finetuned_raw_th05"] = {
        "train_log": train_log,
        "eval_hard": _strip_scores(s3_hard),
        "eval_pub1k": _strip_scores(s3_pub),
    }
    print("[Stage 3 - HeadForge FT th=0.50] hard:", s3_hard["overall"], "| pub1k:", s3_pub["overall"])

    # --- Stage 4: HeadForge Low-FP Fine-Tune + Temperature & Stage Calibration (FINAL) ---
    calib_ft = fit_temperature_and_thresholds(head_ft, val_items, target_max_fpr=args.target_max_fpr)
    s4_hard = evaluate_head_on_cache(head_ft, eval_hard_items, use_calibration=True)
    s4_pub = evaluate_head_on_cache(head_ft, eval_pub_items, use_calibration=True)
    ablation["stages"]["4_headforge_finetuned_calibrated"] = {
        "calibration": calib_ft.to_dict(),
        "eval_hard": _strip_scores(s4_hard),
        "eval_pub1k": _strip_scores(s4_pub),
    }
    print("[Stage 4 - HeadForge FT + Calib] hard:", s4_hard["overall"], "| pub1k:", s4_pub["overall"])

    # Export official-compatible checkpoint + score arrays for plotting saturation histograms
    save_pguard_head(head_ft, args.out_head_dir)
    print(f"Saved HeadForge checkpoint to: {args.out_head_dir}")

    with open(out_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(ablation, f, ensure_ascii=False, indent=2)
    with open(out_dir / "score_distributions.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "official_raw": {"scores": s1_hard["scores"], "labels": s1_hard["labels"]},
                "official_calib": {"scores": s2_hard["scores"], "labels": s2_hard["labels"]},
                "headforge_ft_calib": {"scores": s4_hard["scores"], "labels": s4_hard["labels"]},
            },
            f,
        )


if __name__ == "__main__":
    main()
