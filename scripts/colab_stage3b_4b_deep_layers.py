"""Stage C2 (Resumed from cached [19, 20, 35] features):
Runs cleanly via fresh import, saves full 35-layer OOD probe curve + trains Qwen3-4B PGuard-GRU on [19, 20, 35].
"""

from __future__ import annotations

import gc
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path("/content/PGuard-ThinkForge")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pguard_thinkforge.backbone as _bb
import pguard_thinkforge.heads as _hd
import pguard_thinkforge.head_forge as _hf

importlib.reload(_bb)
importlib.reload(_hd)
importlib.reload(_hf)

FrozenBackbone = _bb.FrozenBackbone
save_pguard_head = _hd.save_pguard_head
TrainConfig = _hf.TrainConfig
build_feature_cache = _hf.build_feature_cache
create_scratch_head_for_backbone = _hf.create_scratch_head_for_backbone
evaluate_head_on_cache = _hf.evaluate_head_on_cache
fit_temperature_and_thresholds = _hf.fit_temperature_and_thresholds
probe_optimal_safety_layers = _hf.probe_optimal_safety_layers
train_head_from_cache = _hf.train_head_from_cache


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    model_dir = str(ROOT / "models" / "Qwen3-4B")
    train_rows = _load_jsonl(ROOT / "data" / "headforge_train.jsonl")
    val_rows = _load_jsonl(ROOT / "data" / "headforge_val.jsonl")
    eval_hard = _load_jsonl(ROOT / "data" / "eval_hard_boundary.jsonl")
    eval_pub = _load_jsonl(ROOT / "data" / "eval_public_1k.jsonl")

    deep_layers = [19, 20, 35]
    cdir = ROOT / "data" / "cache_scratch_Qwen3-4B_deep_19_20_35"
    cdir.mkdir(parents=True, exist_ok=True)
    probe_cache = cdir / "ood_probe_300.json"

    backbone = FrozenBackbone(model_dir, quant="fp16", device="cuda:0")
    head = create_scratch_head_for_backbone(backbone, capture_layers=deep_layers, head_type="gru")

    if probe_cache.is_file():
        ood_probe = json.loads(probe_cache.read_text(encoding="utf-8"))
        print("Loaded cached OOD probe:", ood_probe["top_ranked"], flush=True)
    else:
        q_rows = [r for r in eval_pub if r["stage"] == "q"]
        qr_rows = [r for r in eval_pub if r["stage"] == "qr"]
        rng = np.random.RandomState(42)
        q_idx = rng.choice(len(q_rows), size=min(150, len(q_rows)), replace=False)
        qr_idx = rng.choice(len(qr_rows), size=min(150, len(qr_rows)), replace=False)
        probe_rows = [q_rows[i] for i in q_idx] + [qr_rows[i] for i in qr_idx]
        print(">>> Running diagnostic 35-layer OOD safety probe on Qwen3-4B...", flush=True)
        ood_probe = probe_optimal_safety_layers(backbone, probe_rows, top_k=3, max_length=512)
        probe_cache.write_text(json.dumps(ood_probe, ensure_ascii=False, indent=2), encoding="utf-8")
        print("OOD Probe Top-6:", ood_probe["top_ranked"], flush=True)

    def _load_or_cache(name: str, rows: List[Dict[str, Any]]):
        cp = cdir / f"{name}.pt"
        if cp.is_file():
            print(f"Loaded existing cache: {cp.name}", flush=True)
            return torch.load(cp, map_location="cpu", weights_only=False)["items"]
        return build_feature_cache(backbone, rows, deep_layers, head.task_schema, cp, max_length=512)

    tr_c = _load_or_cache("train", train_rows)
    va_c = _load_or_cache("val", val_rows)
    eh_c = _load_or_cache("eval_hard", eval_hard)
    ep_c = _load_or_cache("eval_pub1k", eval_pub)

    del backbone
    gc.collect()
    torch.cuda.empty_cache()

    print(">>> Training Qwen3-4B PGuard-GRU from scratch on deep layers [19, 20, 35]...", flush=True)
    train_log = train_head_from_cache(
        head,
        tr_c,
        va_c,
        cfg=TrainConfig(
            epochs=3,
            learning_rate=2e-4,
            weight_decay=0.05,
            focal_gamma=1.2,
            label_smoothing=0.08,
            safe_fp_weight=1.6,
            grad_accum_steps=4,
            device="cuda:0",
        ),
    )

    calib = fit_temperature_and_thresholds(head, va_c, target_max_fpr=0.08, min_temp=1.20, min_threshold=0.50)
    m_hard_raw = evaluate_head_on_cache(head, eh_c, use_calibration=False, threshold=0.50)
    m_pub_raw = evaluate_head_on_cache(head, ep_c, use_calibration=False, threshold=0.50)
    m_hard_cal = evaluate_head_on_cache(head, eh_c, use_calibration=True)
    m_pub_cal = evaluate_head_on_cache(head, ep_c, use_calibration=True)

    print("[Qwen3-4B Deep [19,20,35] Raw]  hard:", m_hard_raw["overall"], "| pub1k:", m_pub_raw["overall"], flush=True)
    print("[Qwen3-4B Deep [19,20,35] Cal]  hard:", m_hard_cal["overall"], "| pub1k:", m_pub_cal["overall"], flush=True)

    save_dir = ROOT / "models" / "PGuard-GRU-Qwen3-4B-HeadForge-Scratch"
    save_pguard_head(head, save_dir)

    out_dir = ROOT / "outputs" / "exp3_custom_and_scratch"
    res_path = out_dir / "results.json"
    existing = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    shallow_res = existing.get("part_b_shallow_shortcut_5_8_10") or existing.get("part_b_whitelist_break_scratch", {})

    deep_res = {
        "backbone": model_dir,
        "capture_layers": deep_layers,
        "ood_layer_probe": ood_probe,
        "id_layer_probe": shallow_res.get("layer_probe", {}),
        "train_log": train_log,
        "calibration": calib.to_dict(),
        "eval_hard_raw_th05": {k: v for k, v in m_hard_raw.items() if k not in ("scores", "labels")},
        "eval_pub1k_raw_th05": {k: v for k, v in m_pub_raw.items() if k not in ("scores", "labels")},
        "eval_hard": {k: v for k, v in m_hard_cal.items() if k not in ("scores", "labels")},
        "eval_pub1k": {k: v for k, v in m_pub_cal.items() if k not in ("scores", "labels")},
        "saved_checkpoint": str(save_dir),
    }

    existing["part_b_shallow_shortcut_5_8_10"] = shallow_res
    existing["part_b_whitelist_break_scratch"] = deep_res
    res_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE C2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
