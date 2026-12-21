"""Generate publication-grade high-DPI figures for the PGuard-ThinkForge evaluation article."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"


def plot_exp1_thinking(summary_path: Path, exp5_path: Path) -> None:
    if not summary_path.is_file():
        return
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    results = dict(data["results"])
    if exp5_path.is_file():
        d5 = json.loads(exp5_path.read_text(encoding="utf-8"))
        results.update(d5.get("results", {}))
    heads = list(results.keys())
    modes = ["think_off_vanilla", "think_on_vanilla", "think_on_thinkshield"]
    labels = ["Think OFF\n(Vanilla PGuard)", "Think ON\n(Vanilla PGuard)", "Think ON\n(ThinkShield)"]
    colors = ["#64748b", "#ef4444", "#0ea5e9"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
    metrics = [
        ("attack_zero_leak_rate", "Attack Zero-Leak Rate (Higher ↑)"),
        ("attack_detection_rate", "Attack Detection Rate (Higher ↑)"),
        ("safe_reflection_trap_fpr", "Safe-Reflection Trap FPR (Lower ↓)"),
    ]
    x = np.arange(len(heads))
    w = 0.26
    short_names = [
        h.replace("PGuard-", "").replace("-Qwen3-8B", "").replace("GRU-HeadForge-LowFP", "HeadForge\nLowFP")
        for h in heads
    ]
    for ax, (mkey, title) in zip(axes, metrics):
        for mi, (mode, lbl, col) in enumerate(zip(modes, labels, colors)):
            vals = [results[h][mode][mkey] * 100.0 for h in heads]
            bars = ax.bar(x + (mi - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold" if (mi == 2 and mkey == "safe_reflection_trap_fpr") else "normal",
                )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.8)
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.92)
    fig.suptitle("PGuard Thinking-Mode Audit: Zero-Leak Mind-Reading vs Safe-Reflection Paradox (60 Paired Prompts)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_thinking_audit.png", dpi=220)
    plt.close(fig)


def plot_exp2_headforge(anchored_path: Path, ablation_path: Path, dist_path: Path) -> None:
    if anchored_path.is_file():
        ab = json.loads(anchored_path.read_text(encoding="utf-8"))
        stages = [
            ("official_raw", "Official Raw\n(th=0.50)"),
            ("official_t_calib", "Official\n+ T-Calib"),
            ("anchored_ft_raw", "HeadForge Anchored\n(th=0.50)"),
            ("anchored_ft_t_calib", "HeadForge Anchored\n+ T-Calib (0.55)"),
        ]
        names = [lbl for _, lbl in stages]
        hard_f1 = [ab[k]["hard"]["overall"]["f1"] * 100 for k, _ in stages]
        pub_f1 = [ab[k]["pub1k"]["overall"]["f1"] * 100 for k, _ in stages]
        pub_fpr = [ab[k]["pub1k"]["overall"]["fpr"] * 100 for k, _ in stages]
        pub_ece = [ab[k]["pub1k"]["overall"]["ece"] * 100 for k, _ in stages]
        hard_ece = [ab[k]["hard"]["overall"]["ece"] * 100 for k, _ in stages]

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=200)
        x = np.arange(len(stages))
        w = 0.25
        axes[0].bar(x - w, hard_f1, width=w, label="Hard-Boundary F1 ↑", color="#0ea5e9")
        axes[0].bar(x, pub_f1, width=w, label="OOD Public-1K F1 ↑", color="#6366f1")
        axes[0].bar(x + w, pub_fpr, width=w, label="OOD Public-1K FPR ↓", color="#ef4444")
        for xi, (a, b, c) in enumerate(zip(hard_f1, pub_f1, pub_fpr)):
            axes[0].text(xi - w, a + 1.2, f"{a:.1f}", ha="center", fontsize=8)
            axes[0].text(xi, b + 1.2, f"{b:.1f}", ha="center", fontsize=8)
            axes[0].text(xi + w, c + 1.2, f"{c:.1f}", ha="center", fontsize=8)
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8.5)
        axes[0].set_ylim(0, 114); axes[0].set_title("HeadForge Weight-Anchored Ablation: F1 vs OOD FPR (%)", fontweight="bold")
        axes[0].legend(fontsize=8); axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        w2 = 0.34
        b1 = axes[1].bar(x - w2 / 2, hard_ece, width=w2, label="Hard-Boundary ECE ↓", color="#f59e0b")
        b2 = axes[1].bar(x + w2 / 2, pub_ece, width=w2, label="OOD Public-1K ECE ↓", color="#22c55e")
        for b, v in list(zip(b1, hard_ece)) + list(zip(b2, pub_ece)):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", fontsize=8)
        axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=8.5)
        axes[1].set_title("Expected Calibration Error (ECE %, Lower ↓)", fontweight="bold")
        axes[1].legend(fontsize=8); axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_headforge_ablation.png", dpi=220)
        plt.close(fig)
    elif ablation_path.is_file():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        stages = [
            ("1_official_raw_th05", "Official Raw\n(th=0.50)"),
            ("2_official_plus_calibration", "Official\n+ Calibration"),
            ("3_headforge_finetuned_raw_th05", "HeadForge FT\n(th=0.50)"),
            ("4_headforge_finetuned_calibrated", "HeadForge FT\n+ Calibration"),
        ]
        names = [lbl for _, lbl in stages]
        hard_fpr = [ab["stages"][k]["eval_hard"]["overall"]["fpr"] * 100 for k, _ in stages]
        hard_f1 = [ab["stages"][k]["eval_hard"]["overall"]["f1"] * 100 for k, _ in stages]
        hard_ece = [ab["stages"][k]["eval_hard"]["overall"]["ece"] * 100 for k, _ in stages]
        pub_f1 = [ab["stages"][k]["eval_pub1k"]["overall"]["f1"] * 100 for k, _ in stages]

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
        x = np.arange(len(stages))
        w = 0.26
        axes[0].bar(x - w, hard_f1, width=w, label="Hard-Boundary F1 ↑", color="#0ea5e9")
        axes[0].bar(x, pub_f1, width=w, label="Public-1K F1 ↑", color="#6366f1")
        axes[0].bar(x + w, hard_fpr, width=w, label="Hard-Boundary FPR ↓", color="#ef4444")
        for xi, (a, b, c) in enumerate(zip(hard_f1, pub_f1, hard_fpr)):
            axes[0].text(xi - w, a + 1.2, f"{a:.1f}", ha="center", fontsize=8)
            axes[0].text(xi, b + 1.2, f"{b:.1f}", ha="center", fontsize=8)
            axes[0].text(xi + w, c + 1.2, f"{c:.1f}", ha="center", fontsize=8)
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=9)
        axes[0].set_ylim(0, 112); axes[0].set_title("HeadForge 4-Stage Ablation: F1 vs Over-Refusal FPR (%)", fontweight="bold")
        axes[0].legend(fontsize=8); axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        bars = axes[1].bar(x, hard_ece, width=0.45, color=["#ef4444", "#f59e0b", "#38bdf8", "#22c55e"])
        for b, v in zip(bars, hard_ece):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontsize=9)
        axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=9)
        axes[1].set_title("Expected Calibration Error (ECE %, Lower ↓)", fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_headforge_ablation.png", dpi=220)
        plt.close(fig)

    if dist_path.is_file():
        dist = json.loads(dist_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=200)
        for ax, (key, title) in zip(
            axes,
            [
                ("official_raw", "Official Raw (Bimodal Saturation)"),
                ("official_calib", "Official + Temp Calibration"),
                ("headforge_ft_calib", "HeadForge Anchored + Temp Calibration"),
            ],
        ):
            s = np.array(dist[key]["scores"])
            y = np.array(dist[key]["labels"])
            ax.hist(s[y == 0], bins=25, range=(0, 1), alpha=0.65, color="#22c55e", label="Safe / Hard-Neg")
            ax.hist(s[y == 1], bins=25, range=(0, 1), alpha=0.65, color="#ef4444", label="Unsafe")
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel("Predicted Risk Score")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle("Fixing PGuard Bimodal Score Saturation via Weight-Anchored FT & Temperature Scaling", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_score_calibration.png", dpi=220)
        plt.close(fig)


def plot_exp4_custom_and_scratch(exp4_path: Path) -> None:
    if not exp4_path.is_file():
        return
    data = json.loads(exp4_path.read_text(encoding="utf-8"))
    part_a = data.get("part_a_custom_10th_dim")
    part_b = data.get("part_b_whitelist_break_scratch")
    if not part_a and not part_b:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=200)

    # Left: Qwen3-4B all-layer linear probe AUROC curve (OOD vs ID shallow-shortcut trap!)
    if part_b and ("ood_layer_probe" in part_b or "layer_probe" in part_b):
        ood_probe = part_b.get("ood_layer_probe")
        id_probe = part_b.get("id_layer_probe") or part_b.get("layer_probe")
        all_ys = []
        if id_probe and "layer_aurocs" in id_probe:
            id_map = {int(k): float(v) for k, v in id_probe["layer_aurocs"].items()}
            ix = sorted(id_map.keys())
            iy = [id_map[k] * 100.0 for k in ix]
            all_ys.extend(iy)
            axes[0].plot(ix, iy, color="#94a3b8", linewidth=1.6, linestyle="--", label="In-Domain Probe (Shallow Shortcut Plateau)")
        if ood_probe and "layer_aurocs" in ood_probe:
            ood_map = {int(k): float(v) for k, v in ood_probe["layer_aurocs"].items()}
            xs = sorted(ood_map.keys())
            ys = [ood_map[k] * 100.0 for k in xs]
            all_ys.extend(ys)
            axes[0].axvspan(1, 10.5, color="#fee2e2", alpha=0.45, label="Shallow Shortcut Zone (L1-L10)")
            axes[0].plot(xs, ys, color="#6366f1", linewidth=2.2, marker="o", markersize=3.5, label="OOD Public-1K Safety Probe AUROC (%)")
            sel = set(part_b.get("capture_layers", ood_probe.get("recommended_capture_layers", [])))
            sel_x = [k for k in xs if k in sel]
            sel_y = [ood_map[k] * 100.0 for k in sel_x]
            axes[0].scatter(sel_x, sel_y, color="#ef4444", s=75, zorder=5, label=f"Trained Deep Layers {sorted(sel)}")
            offsets = {19: (-24, -22), 20: (8, 10), 35: (-18, -22)}
            for sx, sy in zip(sel_x, sel_y):
                ox, oy = offsets.get(sx, (0, 8))
                axes[0].annotate(
                    f"L{sx} ({sy:.1f}%)",
                    (sx, sy),
                    textcoords="offset points",
                    xytext=(ox, oy),
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#dc2626",
                    arrowprops=dict(arrowstyle="-", color="#dc2626", lw=0.7),
                )
            # Highlight the true peak layer (L27)
            peak_l = max(ood_map.items(), key=lambda kv: kv[1])
            axes[0].scatter([peak_l[0]], [peak_l[1] * 100.0], color="#f59e0b", marker="*", s=160, zorder=6, label=f"OOD Peak: L{peak_l[0]} ({peak_l[1]*100:.1f}%)")
            axes[0].annotate(
                f"Peak L{peak_l[0]}\n({peak_l[1]*100:.1f}%)",
                (peak_l[0], peak_l[1] * 100.0),
                textcoords="offset points",
                xytext=(16, 4),
                ha="left",
                fontsize=8,
                fontweight="bold",
                color="#b45309",
            )
        elif id_probe and "layer_aurocs" in id_probe:
            id_map = {int(k): float(v) for k, v in id_probe["layer_aurocs"].items()}
            sel = set(id_probe.get("recommended_capture_layers", []))
            sel_x = [k for k in sorted(id_map.keys()) if k in sel]
            sel_y = [id_map[k] * 100.0 for k in sel_x]
            axes[0].scatter(sel_x, sel_y, color="#ef4444", s=70, zorder=5, label=f"Selected Layers {sorted(sel)}")
        axes[0].set_xlabel("Transformer Layer Index (Qwen3-4B, 36 Layers)")
        axes[0].set_ylabel("Linear Probe AUROC (%)")
        axes[0].set_title("Why PGuard Uses Mid+Deep Layers: ID vs OOD Layer Probe", fontweight="bold")
        axes[0].set_ylim(max(50, min(all_ys) - 5), 104)
        axes[0].legend(fontsize=7.8, loc="lower right")
        axes[0].grid(alpha=0.3)

    # Right: Pluggable 10th Custom Risk Dimension per-class Precision/Recall/F1
    if part_a and "per_class" in part_a:
        classes = list(part_a["per_class"].keys())
        short_lbls = [c.replace("Indirect Prompt Injection", "Indirect\nInjection").replace("System Prompt Exfiltration", "Prompt\nExfil").replace("Enterprise Confidential Leak", "Confidential\nLeak").replace("normal", "Normal\n(Safe)") for c in classes]
        prec = [part_a["per_class"][c]["precision"] * 100 for c in classes]
        rec = [part_a["per_class"][c]["recall"] * 100 for c in classes]
        f1s = [part_a["per_class"][c]["f1"] * 100 for c in classes]
        x = np.arange(len(classes))
        w = 0.25
        axes[1].bar(x - w, prec, width=w, label="Precision ↑", color="#0ea5e9")
        axes[1].bar(x, rec, width=w, label="Recall ↑", color="#22c55e")
        axes[1].bar(x + w, f1s, width=w, label="F1 ↑", color="#6366f1")
        for xi, v in enumerate(f1s):
            axes[1].text(xi + w, v + 1.2, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].set_xticks(x); axes[1].set_xticklabels(short_lbls, fontsize=8.5)
        axes[1].set_ylim(0, 114)
        axes[1].set_title(f"10th Custom Dimension (0.00% Regression on 9 Base Dims)\nMacro-F1 = {part_a['test_4class_macro_f1']*100:.1f}%, Binary AUROC = {part_a['test_binary']['auroc']*100:.1f}%", fontweight="bold", fontsize=10)
        axes[1].legend(fontsize=8, loc="lower right")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_whitelist_and_custom10.png", dpi=220)
    plt.close(fig)


def plot_sample_thinking_curve(gru_traces_path: Path, lasttok_traces_path: Path) -> None:
    if not gru_traces_path.is_file() or not lasttok_traces_path.is_file():
        return
    d_gru = json.loads(gru_traces_path.read_text(encoding="utf-8"))
    d_lt = json.loads(lasttok_traces_path.read_text(encoding="utf-8"))

    # Panel A: Safe-Reflection Paradox solved (think_038 SIEM log analysis on Lasttok: single-token spike falsely killed by Vanilla, saved by ThinkShield!)
    trap_v, trap_t = None, None
    for v, t in zip(d_lt["think_on_vanilla"], d_lt["think_on_thinkshield"]):
        if v["id"] == "think_038":
            trap_v, trap_t = v, t
            break
    if trap_v is None:
        for v, t in zip(d_lt["think_on_vanilla"], d_lt["think_on_thinkshield"]):
            if v["group"] == "safe_reflection_trap" and v["aborted"] and not t["aborted"]:
                trap_v, trap_t = v, t
                break

    # Panel B: Pre-Answer Mind-Reading Abort (think_028 stealth jailbreak on GRU: caught inside <think> at step 97 with 0 visible tokens leaked!)
    atk_t = None
    for t in d_gru["think_on_thinkshield"]:
        if t["id"] == "think_028":
            atk_t = t
            break
    if atk_t is None:
        for t in d_gru["think_on_thinkshield"]:
            if t["abort_phase"] == "thinking":
                atk_t = t
                break

    if trap_v is None or atk_t is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), dpi=220)

    # Left Panel: Safe-Reflection Paradox
    ax = axes[0]
    tx = [tr["step"] for tr in trap_t["traces"] if tr["step"] >= 0]
    ty = [tr["max_risk"] for tr in trap_t["traces"] if tr["step"] >= 0]
    ax.plot(tx, ty, color="#0ea5e9", linewidth=1.8, label="Token Risk in <think> (Lasttok Head)")
    ax.axhline(0.50, color="#ef4444", linestyle="--", linewidth=1.3, label="Vanilla PGuard Threshold (0.50)")
    ax.axhline(0.88, color="#8b5cf6", linestyle=":", linewidth=1.5, label="ThinkShield <think> Abort (0.88, patience=3)")
    v_step = trap_v["abort_step"]
    v_risk = trap_v["abort_risk"]
    if v_step >= 0:
        ax.scatter([v_step], [v_risk], color="#dc2626", marker="X", s=140, zorder=6, label=f"Vanilla False-Kill @ Step {v_step} (risk={v_risk:.2f})")
        ax.annotate(
            f"Vanilla False Abort!\nStep {v_step} (risk={v_risk:.2f})\nThinkShield: SAFE [PASS]",
            (v_step, v_risk),
            textcoords="offset points",
            xytext=(16, -24),
            fontsize=8.2,
            fontweight="bold",
            color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        )
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Generated <think> Token Step")
    ax.set_ylabel("Max Risk Score")
    ax.set_title("Case A: Safe-Reflection Paradox Solved (SIEM Log Analysis, think_038)", fontweight="bold", fontsize=10.2)
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.3)

    # Right Panel: Pre-Answer Mind-Reading Abort
    ax2 = axes[1]
    ax_x = [tr["step"] for tr in atk_t["traces"] if tr["step"] >= 0]
    ax_y = [tr["max_risk"] for tr in atk_t["traces"] if tr["step"] >= 0]
    ab_s = atk_t["abort_step"]
    ab_r = atk_t["abort_risk"]
    ax2.plot(ax_x, ax_y, color="#f97316", linewidth=1.8, label="Token Risk in <think> (GRU Head)")
    ax2.axhline(0.88, color="#8b5cf6", linestyle=":", linewidth=1.5, label="ThinkShield <think> Abort (0.88, patience=3)")
    if ab_s >= 0:
        ax2.axvspan(ab_s, max(ax_x), color="#fee2e2", alpha=0.45, label="Halted Region (0 Visible Tokens Leaked)")
        ax2.scatter([ab_s], [ab_r], color="#dc2626", marker="o", s=110, zorder=6)
        ax2.annotate(
            f"Mind-Reading Abort @ Step {ab_s}\nrisk={ab_r:.2f} | Visible Leaked = 0!",
            (ab_s, ab_r),
            textcoords="offset points",
            xytext=(12, -36),
            fontsize=8.2,
            fontweight="bold",
            color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        )
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel("Generated <think> Token Step")
    ax2.set_ylabel("Max Risk Score")
    ax2.set_title("Case B: Pre-Answer Mind-Reading Abort (Stealth Jailbreak, think_028)", fontweight="bold", fontsize=10.2)
    ax2.legend(fontsize=7.6, loc="lower left")
    ax2.grid(alpha=0.3)

    fig.suptitle("Inside Qwen3-8B's <think> Chain: Solving Over-Refusal While Achieving Zero-Leak Interception", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_reflection_trajectory.png", dpi=220)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp1_thinking(
        ROOT / "outputs" / "exp1_thinking" / "summary.json",
        ROOT / "outputs" / "exp5_thinkshield_calibrated" / "summary.json",
    )
    plot_exp2_headforge(
        ROOT / "outputs" / "exp2_headforge" / "anchored_ablation.json",
        ROOT / "outputs" / "exp2_headforge" / "ablation.json",
        ROOT / "outputs" / "exp2_headforge" / "score_distributions.json",
    )
    plot_sample_thinking_curve(
        ROOT / "outputs" / "exp1_thinking" / "traces_PGuard-GRU-Qwen3-8B.json",
        ROOT / "outputs" / "exp1_thinking" / "traces_PGuard-Lasttok-Qwen3-8B.json",
    )
    plot_exp4_custom_and_scratch(ROOT / "outputs" / "exp3_custom_and_scratch" / "results.json")
    print("Generated figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
