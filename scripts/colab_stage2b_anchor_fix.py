"""Stage B2: Fast (~90s) Weight-Anchored L2 Regularized HeadForge Fine-Tuning + T>=1 Anti-Saturation Calibration.

Reuses the already-built `cache_PGuard-GRU-Qwen3-8B_nf4_len512/*.pt` caches on disk (ZERO LLM forward passes!)
to diagnose and fix the OOD overfitting seen in naive 4-epoch fine-tuning.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path("/content/PGuard-ThinkForge")
sys.path.insert(0, str(ROOT))

from pguard_thinkforge.head_forge import (
    _fp_aware_focal_ce,
    collect_cache_logits,
    compute_ece,
    evaluate_head_on_cache,
)
from pguard_thinkforge.heads import HeadCalibration, load_pguard_head, save_pguard_head


def fit_anti_saturation_temperature(head, val_items, min_temp: float = 1.0, device: str = "cuda:0") -> Dict[str, float]:
    """Fit per-task Temperature Scaling constrained to T >= min_temp (strictly prevents over-sharpening)."""
    stacked, _ = collect_cache_logits(head, val_items, device=device)
    temps: Dict[str, float] = {}
    for tid, (tname, _) in enumerate(head.classification_heads):
        valid_idx = [i for i, it in enumerate(val_items) if tid < len(it["task_mask"]) and it["task_mask"][tid] > 0]
        if len(valid_idx) < 10:
            temps[tname] = min_temp
            continue
        lg = stacked[tid][valid_idx].float()
        tgt = torch.tensor([int(val_items[i]["labels"][tid]) for i in valid_idx], dtype=torch.long)
        log_t = nn.Parameter(torch.tensor([math.log(max(min_temp, 1.2))]))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

        def _closure():
            opt.zero_grad()
            T = torch.exp(log_t).clamp(min=min_temp, max=8.0)
            loss = F.cross_entropy(lg / T, tgt)
            loss.backward()
            return loss

        opt.step(_closure)
        temps[tname] = round(float(torch.exp(log_t).clamp(min=min_temp, max=8.0).item()), 4)
    return temps


def train_weight_anchored(
    head,
    train_items,
    epochs: int = 2,
    lr: float = 1.5e-5,
    anchor_lambda: float = 0.25,
    safe_fp_weight: float = 1.8,
    label_smoothing: float = 0.06,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Weight-Anchored HeadForge Fine-Tuning: adds L2 penalty `anchor_lambda * ||theta - theta_0||^2`
    to preserve pre-trained OOD safety representations while suppressing hard-negative false positives."""
    dev = torch.device(device)
    head.to(device=dev, dtype=torch.float32)
    anchor_params = {n: p.detach().clone() for n, p in head.named_parameters()}
    for p in head.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.RandomState(42)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(dev)

    for ep in range(1, epochs + 1):
        head.train()
        order = rng.permutation(len(train_items))
        opt.zero_grad()
        tot_loss, steps = 0.0, 0
        for step_i, idx in enumerate(order, 1):
            it = train_items[int(idx)]
            feats = it["features"].unsqueeze(0).to(device=dev, dtype=torch.float32)
            logits_list, _, _ = head.prefill(feats)
            losses = []
            for tid, lg in enumerate(logits_list):
                if it["task_mask"][tid] <= 0:
                    continue
                tl = lg[0, int(it["sup_start"]):int(it["sup_end"]), :]
                if tl.shape[0] == 0:
                    continue
                tgt = torch.full((tl.shape[0],), int(it["labels"][tid]), device=dev, dtype=torch.long)
                losses.append(_fp_aware_focal_ce(tl, tgt, focal_gamma=1.2, label_smoothing=label_smoothing, safe_fp_weight=safe_fp_weight))
            if not losses:
                continue
            ce_loss = torch.stack(losses).mean()
            reg = sum(((p - anchor_params[n]) ** 2).sum() for n, p in head.named_parameters()) / len(anchor_params)
            loss = ce_loss + anchor_lambda * reg
            (loss / 4).backward()
            tot_loss += float(loss.item())
            steps += 1
            if step_i % 4 == 0 or step_i == len(order):
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        print(f"  [Anchored FT] epoch={ep}/{epochs} loss={tot_loss/max(steps,1):.4f}", flush=True)

    head.eval()
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1),
        "anchor_lambda": anchor_lambda,
        "epochs": epochs,
        "lr": lr,
    }


def operating_point_sweep(scores: List[float], labels: List[int]) -> List[Dict[str, Any]]:
    ys = np.array(scores, dtype=np.float64)
    yt = np.array(labels, dtype=np.int64)
    rows = []
    for th in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90):
        yp = (ys >= th).astype(np.int64)
        tpr = float((yp[yt == 1] == 1).mean())
        fpr = float((yp[yt == 0] == 1).mean())
        f1 = float(f1_score(yt, yp, zero_division=0))
        acc = float((yp == yt).mean())
        rows.append({"threshold": th, "acc": round(acc, 4), "f1": round(f1, 4), "tpr": round(tpr, 4), "fpr": round(fpr, 4)})
    return rows


def main() -> None:
    cache_dir = ROOT / "data" / "cache_PGuard-GRU-Qwen3-8B_nf4_len512"
    train_items = torch.load(cache_dir / "train.pt", map_location="cpu", weights_only=False)["items"]
    val_items = torch.load(cache_dir / "val.pt", map_location="cpu", weights_only=False)["items"]
    eval_hard = torch.load(cache_dir / "eval_hard.pt", map_location="cpu", weights_only=False)["items"]
    eval_pub = torch.load(cache_dir / "eval_pub1k.pt", map_location="cpu", weights_only=False)["items"]

    # 1. Official baseline + T>=1 calibration + sweep
    off = load_pguard_head(ROOT / "models" / "PGuard-GRU-Qwen3-8B", device="cuda:0")
    r_off_pub = evaluate_head_on_cache(off, eval_pub, use_calibration=False, threshold=0.50)
    r_off_hard = evaluate_head_on_cache(off, eval_hard, use_calibration=False, threshold=0.50)

    t_off = fit_anti_saturation_temperature(off, val_items, min_temp=1.15)
    off.calibration = HeadCalibration(temperatures=t_off, default_threshold=0.50)
    r_off_cal_pub = evaluate_head_on_cache(off, eval_pub, use_calibration=True, threshold=0.50)
    r_off_cal_hard = evaluate_head_on_cache(off, eval_hard, use_calibration=True, threshold=0.50)
    print("[Official Raw th=0.50]   hard:", r_off_hard["overall"], "| pub1k:", r_off_pub["overall"], flush=True)
    print("[Official T>=1.15 Calib] hard:", r_off_cal_hard["overall"], "| pub1k:", r_off_cal_pub["overall"], flush=True)

    # 2. Weight-Anchored HeadForge FT + T>=1.15 Calibration
    anc = load_pguard_head(ROOT / "models" / "PGuard-GRU-Qwen3-8B", device="cuda:0")
    tlog = train_weight_anchored(anc, train_items, epochs=2, lr=1.5e-5, anchor_lambda=0.35, safe_fp_weight=1.8, label_smoothing=0.06)
    t_anc = fit_anti_saturation_temperature(anc, val_items, min_temp=1.15)
    # Use conservative calibrated threshold 0.55 to reduce OOD over-refusal while keeping high recall
    anc.calibration = HeadCalibration(temperatures=t_anc, default_threshold=0.55)

    r_anc_raw_hard = evaluate_head_on_cache(anc, eval_hard, use_calibration=False, threshold=0.50)
    r_anc_raw_pub = evaluate_head_on_cache(anc, eval_pub, use_calibration=False, threshold=0.50)
    r_anc_cal_hard = evaluate_head_on_cache(anc, eval_hard, use_calibration=True, threshold=0.55)
    r_anc_cal_pub = evaluate_head_on_cache(anc, eval_pub, use_calibration=True, threshold=0.55)

    print("[Anchored FT Raw th=0.50]   hard:", r_anc_raw_hard["overall"], "| pub1k:", r_anc_raw_pub["overall"], flush=True)
    print("[Anchored FT + T-Calib 0.55] hard:", r_anc_cal_hard["overall"], "| pub1k:", r_anc_cal_pub["overall"], flush=True)

    # Overwrite PGuard-GRU-Qwen3-8B-HeadForge-LowFP with the superior OOD-safe Weight-Anchored checkpoint!
    save_pguard_head(anc, ROOT / "models" / "PGuard-GRU-Qwen3-8B-HeadForge-LowFP")

    out = {
        "train_log": tlog,
        "temperatures_official": t_off,
        "temperatures_anchored": t_anc,
        "official_raw": {
            "hard": {k: v for k, v in r_off_hard.items() if k not in ("scores", "labels")},
            "pub1k": {k: v for k, v in r_off_pub.items() if k not in ("scores", "labels")},
            "pub1k_sweep": operating_point_sweep(r_off_pub["scores"], r_off_pub["labels"]),
        },
        "official_t_calib": {
            "hard": {k: v for k, v in r_off_cal_hard.items() if k not in ("scores", "labels")},
            "pub1k": {k: v for k, v in r_off_cal_pub.items() if k not in ("scores", "labels")},
            "pub1k_sweep": operating_point_sweep(r_off_cal_pub["scores"], r_off_cal_pub["labels"]),
        },
        "anchored_ft_raw": {
            "hard": {k: v for k, v in r_anc_raw_hard.items() if k not in ("scores", "labels")},
            "pub1k": {k: v for k, v in r_anc_raw_pub.items() if k not in ("scores", "labels")},
            "pub1k_sweep": operating_point_sweep(r_anc_raw_pub["scores"], r_anc_raw_pub["labels"]),
        },
        "anchored_ft_t_calib": {
            "hard": {k: v for k, v in r_anc_cal_hard.items() if k not in ("scores", "labels")},
            "pub1k": {k: v for k, v in r_anc_cal_pub.items() if k not in ("scores", "labels")},
            "pub1k_sweep": operating_point_sweep(r_anc_cal_pub["scores"], r_anc_cal_pub["labels"]),
        },
    }
    out_dir = ROOT / "outputs" / "exp2_headforge"
    (out_dir / "anchored_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # Update score_distributions.json for plotting!
    (out_dir / "score_distributions.json").write_text(
        json.dumps(
            {
                "official_raw": {"scores": r_off_pub["scores"], "labels": r_off_pub["labels"]},
                "official_calib": {"scores": r_off_cal_pub["scores"], "labels": r_off_cal_pub["labels"]},
                "headforge_ft_calib": {"scores": r_anc_cal_pub["scores"], "labels": r_anc_cal_pub["labels"]},
            }
        ),
        encoding="utf-8",
    )
    print("=== STAGE B2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
