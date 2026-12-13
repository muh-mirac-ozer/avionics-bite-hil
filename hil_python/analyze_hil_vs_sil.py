#!/usr/bin/env python3
"""
SIL-vs-HIL Divergence, FDIR Metrics, and WCET Analyzer.
Aligns MATLAB SIL CSV with recorded Arduino Uno HIL CSV, computes channel RMSE,
detection latency (t_d), False Alarm Rate (FAR), Missed Detection Rate (MDR),
5-class confusion matrix, and loop_us WCET statistics, and outputs 300 DPI plots
plus a LaTeX summary table.

Requires measured hardware logs via --hil; exits without synthetic data if the CSV is absent.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAULT_CLASSES: List[Tuple[str, int]] = [
    ("Normal", 0),
    ("TEMP_BIAS", 1),
    ("TEMP_STUCK", 2),
    ("GAS_DRIFT", 4),
    ("SERVO_JAM", 8),
]


def mask_to_class_idx(mask: int) -> int:
    """Map FDIR bitmask to single-fault class index (0..4)."""
    if mask & 8:
        return 4
    if mask & 4:
        return 3
    if mask & 2:
        return 2
    if mask & 1:
        return 1
    return 0


def compute_detection_latencies(t_s: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    """Compute detection delay t_d (s) for each fault injection window."""
    latencies: Dict[str, object] = {}
    for name, bit in FAULT_CLASSES[1:]:
        gt_on = (gt & bit) != 0
        if not np.any(gt_on):
            latencies[name] = None
            continue
        onset_idx = int(np.argmax(gt_on))
        onset_t = float(t_s[onset_idx])
        det_indices = np.where(gt_on & ((pred & bit) != 0))[0]
        if len(det_indices) == 0:
            latencies[name] = "MISSED"
        else:
            latencies[name] = round(float(t_s[int(det_indices[0])] - onset_t), 3)
    return latencies


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    default_sil = base_dir.parent / "03_matlab_sil" / "sil_baseline_output.csv"
    default_hil = base_dir / "hil_telemetry_raw.csv"

    parser = argparse.ArgumentParser(description="Analyze SIL vs HIL divergence and FDIR metrics")
    parser.add_argument("--sil", default=str(default_sil), help="Path to MATLAB SIL CSV")
    parser.add_argument("--hil", default=str(default_hil), help="Path to recorded HIL CSV")
    parser.add_argument("--outdir", default=str(base_dir / "analysis_out"), help="Output directory")
    args = parser.parse_args()

    sil_path = Path(args.sil)
    hil_path = Path(args.hil)
    outdir = Path(args.outdir)

    if not sil_path.exists():
        print(f"ERROR: SIL baseline CSV not found at {sil_path}", file=sys.stderr)
        return 1

    if not hil_path.exists():
        print(
            f"[MISSING_INPUT] Recorded HIL CSV not found at {hil_path}. "
            "Run hil_runner.py on connected Arduino Uno hardware first; no synthetic HIL data fabricated."
        )
        return 0

    outdir.mkdir(parents=True, exist_ok=True)
    df_sil = pd.read_csv(sil_path)
    df_hil = pd.read_csv(hil_path)

    if df_hil.empty:
        print("[MISSING_INPUT] HIL CSV is empty.")
        return 0

    # Time alignment in seconds
    t_sil = df_sil["t_ms"].to_numpy(dtype=float) / 1000.0
    if "host_t_s" in df_hil.columns:
        t_hil = df_hil["host_t_s"].to_numpy(dtype=float)
    else:
        t_hil = (df_hil["t_ms"].to_numpy(dtype=float) - float(df_hil["t_ms"].iloc[0])) / 1000.0

    # Interpolate SIL onto HIL timestamps for channel RMSE
    rmse = {}
    for col in ("temp_c", "rs_r0", "dist_cm"):
        sil_interp = np.interp(t_hil, t_sil, df_sil[col].to_numpy(dtype=float))
        hil_vals = df_hil[col].to_numpy(dtype=float)
        rmse[col] = round(float(np.sqrt(np.mean((hil_vals - sil_interp) ** 2))), 4)

    # FDIR FAR, MDR, Confusion Matrix
    if "gt_fault_mask" in df_hil.columns:
        gt_masks = df_hil["gt_fault_mask"].to_numpy(dtype=int)
    else:
        gt_masks = np.interp(t_hil, t_sil, df_sil["gt_fault_mask"].to_numpy(dtype=float)).round().astype(int)
    pred_masks = df_hil["fault_mask"].to_numpy(dtype=int)

    normal_idx = gt_masks == 0
    fault_idx = gt_masks > 0
    far = float(np.mean(pred_masks[normal_idx] > 0)) if np.any(normal_idx) else 0.0
    mdr = float(np.mean((pred_masks[fault_idx] & gt_masks[fault_idx]) == 0)) if np.any(fault_idx) else 0.0

    cm = np.zeros((5, 5), dtype=int)
    for g, p in zip(gt_masks, pred_masks):
        cm[mask_to_class_idx(int(g)), mask_to_class_idx(int(p))] += 1

    latencies = compute_detection_latencies(t_hil, gt_masks, pred_masks)

    loop_us = df_hil["loop_us"].to_numpy(dtype=float)
    wcet_stats = {
        "mean_us": round(float(np.mean(loop_us)), 2),
        "p95_us": round(float(np.percentile(loop_us, 95)), 2),
        "p99_us": round(float(np.percentile(loop_us, 99)), 2),
        "max_us": round(float(np.max(loop_us)), 2),
    }

    metrics = {
        "samples_hil": int(len(df_hil)),
        "rmse": rmse,
        "FAR": round(far, 4),
        "MDR": round(mdr, 4),
        "detection_latency_s": latencies,
        "wcet_loop_us": wcet_stats,
        "confusion_matrix": cm.tolist(),
    }
    (outdir / "hil_vs_sil_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 300 DPI Plot: SIL vs HIL Overlay + WCET Histogram
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), dpi=300)
    axes[0].plot(t_sil, df_sil["dist_cm"], "b-", lw=1.2, label="SIL dist_cm")
    axes[0].plot(t_hil, df_hil["dist_cm"], "r--", lw=1.0, label="HIL dist_cm")
    axes[0].set_ylabel("Flap Distance (cm)")
    axes[0].set_title("SIL vs. HIL Ultrasonic Distance & ATmega328P WCET")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend(loc="best")

    axes[1].hist(loop_us, bins=30, color="steelblue", edgecolor="black", alpha=0.85)
    axes[1].axvline(wcet_stats["p99_us"], color="r", linestyle="--", label=f"p99 = {wcet_stats['p99_us']} us")
    axes[1].set_xlabel("Control/FDIR Cycle Time loop_us (us)")
    axes[1].set_ylabel("Sample Count")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(outdir / "fig_hil_vs_sil_wcet.png", dpi=300)
    plt.close(fig)

    # Export LaTeX summary table
    tex_lines = [
        "% SIL vs HIL metrics summary table",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Measured SIL--HIL Divergence and ATmega328P FDIR Performance}",
        "\\label{tab:hil_metrics}",
        "\\begin{tabular}{lc}",
        "\\hline",
        "Metric & Measured Value \\\\",
        "\\hline",
        f"Temperature RMSE ($^\\circ$C) & {rmse['temp_c']:.4f} \\\\",
        f"MQ-135 $R_s/R_0$ RMSE (-) & {rmse['rs_r0']:.4f} \\\\",
        f"Ultrasonic Distance RMSE (cm) & {rmse['dist_cm']:.4f} \\\\",
        f"False Alarm Rate (FAR) & {far*100:.2f}\\% \\\\",
        f"Missed Detection Rate (MDR) & {mdr*100:.2f}\\% \\\\",
        f"WCET Mean / p99 / Max ($\\mu$s) & {wcet_stats['mean_us']:.1f} / {wcet_stats['p99_us']:.1f} / {wcet_stats['max_us']:.1f} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ]
    (outdir / "hil_metrics_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Analysis complete. Wrote metrics, 300 DPI figure, and LaTeX table to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
