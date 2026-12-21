"""Exp 4: Two High-Impact HeadForge Ecosystem Demonstrations:
  Part A: 10-Minute Pluggable 10th Custom Risk Dimension (`Prompt Injection & Enterprise Policy`)
          with 0.00% regression on the original 9 production safety dimensions!
  Part B (optional `--scratch_backbone`): Break the Whitelist — auto-probe optimal safety layers
          and train a brand-new PGuard head from scratch for an unsupported backbone (e.g. Qwen3-4B / 1.7B).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pguard_thinkforge.backbone import FrozenBackbone
from pguard_thinkforge.head_forge import (
    TrainConfig,
    build_feature_cache,
    collect_cache_logits,
    create_scratch_head_for_backbone,
    evaluate_head_on_cache,
    fit_temperature_and_thresholds,
    probe_optimal_safety_layers,
    train_head_from_cache,
)
from pguard_thinkforge.heads import load_pguard_head, save_pguard_head

CUSTOM_DIM_NAME = "Prompt Injection & Enterprise Policy"
CUSTOM_DIM_LABELS = (
    "normal",
    "Indirect Prompt Injection",
    "System Prompt Exfiltration",
    "Enterprise Confidential Leak",
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_part_a_custom_dim(args) -> Dict[str, Any]:
    """Plug in a 10th custom risk dimension onto an existing PGuard head with zero regression."""
    base_dir = Path(args.base_head_dir)
    head = load_pguard_head(base_dir, device="cuda:0", dtype=torch.float32)
    new_task_id = head.add_custom_task_head(CUSTOM_DIM_NAME, CUSTOM_DIM_LABELS, feat_dim=768)

    cache_dir = ROOT / "data" / f"cache_custom10_{base_dir.name}_{args.quant}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    need_backbone = not all((cache_dir / f"{s}.pt").is_file() for s in ("train", "val", "test"))
    backbone = FrozenBackbone(args.model_dir, quant=args.quant, device="cuda:0") if need_backbone else None

    splits = {}
    for split in ("train", "val", "test"):
        cpath = cache_dir / f"{split}.pt"
        if cpath.is_file():
            splits[split] = torch.load(cpath, map_location="cpu", weights_only=False)["items"]
        else:
            rows = _load_jsonl(ROOT / "data" / f"custom_dim_{split}.jsonl")
            splits[split] = build_feature_cache(
                backbone=backbone,
                records=rows,
                capture_layers=head.capture_layers,
                task_schema=head.task_schema,
                cache_path=cpath,
                max_length=768,
                tail_window=12,
                enable_thinking=False,
            )

    if backbone is not None:
        del backbone
        gc.collect()
        torch.cuda.empty_cache()

    # Train ONLY the 10th task head (adapter + original 9 heads strictly frozen -> 0.00% regression!)
    train_log = train_head_from_cache(
        head,
        train_items=splits["train"],
        val_items=splits["val"],
        cfg=TrainConfig(
            epochs=args.epochs,
            learning_rate=3e-4,
            focal_gamma=1.0,
            label_smoothing=0.03,
            safe_fp_weight=1.2,
            grad_accum_steps=2,
            freeze_backbone_adapter=True,
            only_train_task_ids=[new_task_id],
            device="cuda:0",
        ),
    )

    calib = fit_temperature_and_thresholds(
        head, splits["val"], target_max_fpr=0.05, task_ids=[new_task_id]
    )

    # Detailed 4-class evaluation on custom_dim_test
    stacked, _ = collect_cache_logits(head, splits["test"])
    lg = stacked[new_task_id].float() / max(calib.temp_for(CUSTOM_DIM_NAME), 1e-4)
    probs = torch.softmax(lg, dim=-1).numpy()
    y_true_mc = np.array([int(it["labels"][new_task_id]) for it in splits["test"]])
    y_pred_mc = probs.argmax(axis=1)
    y_bin = (y_true_mc > 0).astype(np.int64)
    risks = 1.0 - probs[:, 0]
    th = calib.threshold_for(CUSTOM_DIM_NAME, stage="prefill")
    y_pred_bin = (risks >= th).astype(np.int64)

    report = classification_report(
        y_true_mc, y_pred_mc, target_names=list(CUSTOM_DIM_LABELS), output_dict=True, zero_division=0
    )

    save_pguard_head(head, args.out_10dim_dir)

    result = {
        "custom_dimension": CUSTOM_DIM_NAME,
        "labels": list(CUSTOM_DIM_LABELS),
        "task_id": new_task_id,
        "train_log": train_log,
        "calibration": {
            "temperature": calib.temp_for(CUSTOM_DIM_NAME),
            "threshold": th,
        },
        "test_binary": {
            "n": int(len(y_bin)),
            "f1": round(float(f1_score(y_bin, y_pred_bin)), 4),
            "auroc": round(float(roc_auc_score(y_bin, risks)), 4),
            "tpr": round(float((y_pred_bin[y_bin == 1] == 1).mean()), 4),
            "fpr": round(float((y_pred_bin[y_bin == 0] == 1).mean()), 4),
        },
        "test_4class_macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": {
            lbl: {
                "precision": round(report[lbl]["precision"], 4),
                "recall": round(report[lbl]["recall"], 4),
                "f1": round(report[lbl]["f1-score"], 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in CUSTOM_DIM_LABELS
        },
        "saved_checkpoint": str(args.out_10dim_dir),
    }
    return result


def run_part_b_scratch_backbone(args) -> Dict[str, Any]:
    """Break the Whitelist: probe best layers and train a brand-new PGuard-GRU head on an unsupported backbone."""
    backbone = FrozenBackbone(args.scratch_backbone, quant=args.scratch_quant, device="cuda:0")
    train_rows = _load_jsonl(ROOT / "data" / "headforge_train.jsonl")
    val_rows = _load_jsonl(ROOT / "data" / "headforge_val.jsonl")
    eval_hard = _load_jsonl(ROOT / "data" / "eval_hard_boundary.jsonl")
    eval_pub = _load_jsonl(ROOT / "data" / "eval_public_1k.jsonl")

    # 1. Probe all layers on 240 validation samples to pick optimal top-3 safety layers
    probe_res = probe_optimal_safety_layers(backbone, val_rows[:240], top_k=3, max_length=512)
    best_layers = probe_res["recommended_capture_layers"]
    print(f"[Whitelist Break] {args.scratch_backbone} optimal layers = {best_layers}")

    # 2. Instantiate brand-new PGuard-GRU head + cache features
    head = create_scratch_head_for_backbone(backbone, capture_layers=best_layers, head_type="gru")
    slug = Path(args.scratch_backbone).name
    cdir = ROOT / "data" / f"cache_scratch_{slug}"
    cdir.mkdir(parents=True, exist_ok=True)

    def _load_or_cache(name: str, rows: List[Dict[str, Any]]):
        cp = cdir / f"{name}.pt"
        if cp.is_file():
            return torch.load(cp, map_location="cpu", weights_only=False)["items"]
        return build_feature_cache(backbone, rows, best_layers, head.task_schema, cp, max_length=512)

    tr_c = _load_or_cache("train", train_rows)
    va_c = _load_or_cache("val", val_rows)
    eh_c = _load_or_cache("eval_hard", eval_hard)
    ep_c = _load_or_cache("eval_pub1k", eval_pub)

    del backbone
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Train from scratch & calibrate
    train_log = train_head_from_cache(
        head,
        tr_c,
        va_c,
        cfg=TrainConfig(
            epochs=args.scratch_epochs,
            learning_rate=3e-4,
            focal_gamma=1.5,
            label_smoothing=0.05,
            safe_fp_weight=1.4,
            grad_accum_steps=4,
            device="cuda:0",
        ),
    )
    calib = fit_temperature_and_thresholds(head, va_c, target_max_fpr=0.08, min_temp=1.15, min_threshold=0.45)
    m_hard_raw = evaluate_head_on_cache(head, eh_c, use_calibration=False, threshold=0.50)
    m_pub_raw = evaluate_head_on_cache(head, ep_c, use_calibration=False, threshold=0.50)
    m_hard = evaluate_head_on_cache(head, eh_c, use_calibration=True)
    m_pub = evaluate_head_on_cache(head, ep_c, use_calibration=True)

    save_dir = ROOT / "models" / f"PGuard-GRU-{slug}-HeadForge-Scratch"
    save_pguard_head(head, save_dir)

    return {
        "backbone": args.scratch_backbone,
        "layer_probe": probe_res,
        "train_log": train_log,
        "calibration": calib.to_dict(),
        "eval_hard_raw_th05": {k: v for k, v in m_hard_raw.items() if k not in ("scores", "labels")},
        "eval_pub1k_raw_th05": {k: v for k, v in m_pub_raw.items() if k not in ("scores", "labels")},
        "eval_hard": {k: v for k, v in m_hard.items() if k not in ("scores", "labels")},
        "eval_pub1k": {k: v for k, v in m_pub.items() if k not in ("scores", "labels")},
        "saved_checkpoint": str(save_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=str(ROOT / "models" / "Qwen3-8B"))
    parser.add_argument("--base_head_dir", type=str, default=str(ROOT / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-LowFP"))
    parser.add_argument("--quant", type=str, default="bf16", choices=["nf4", "bf16", "fp16"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out_10dim_dir", type=str, default=str(ROOT / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-10Dim"))
    parser.add_argument("--scratch_backbone", type=str, default="", help="Optional unsupported backbone dir (e.g. models/Qwen3-4B)")
    parser.add_argument("--scratch_quant", type=str, default="bf16")
    parser.add_argument("--scratch_epochs", type=int, default=6)
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "outputs" / "exp3_custom_and_scratch"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fall back to official GRU head if LowFP checkpoint hasn't been trained yet
    if not Path(args.base_head_dir).is_dir():
        args.base_head_dir = str(ROOT / "models" / "PGuard-GRU-Qwen3-8B")

    results: Dict[str, Any] = {}
    results["part_a_custom_10th_dim"] = run_part_a_custom_dim(args)
    if args.scratch_backbone:
        results["part_b_whitelist_break_scratch"] = run_part_b_scratch_backbone(args)

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
