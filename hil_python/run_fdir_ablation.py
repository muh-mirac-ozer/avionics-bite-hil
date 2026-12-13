#!/usr/bin/env python3
"""
Three-Method FDIR Ablation and Quantitative Comparison.
Evaluates 3 FDIR architectures on the exact same 180 s telemetry stream
(prefers hil_telemetry_live.csv if present; otherwise uses sil_baseline_output.csv
with explicit SIL_BASELINE labeling):
  - Method A (Baseline-Static): fixed thresholds, no EMA, N=1 instant trigger, no slew grace.
  - Method B (Naive-EMA): slow frozen EMA (alpha=0.05), N_set=3, N_clr=1 (baseline latch behavior).
  - Method C (Proposed-FDIR): slope-bounded adaptive EMA (alpha=0.30, +-0.30 C/2s),
    symmetric N_clr=3 clearing, R_L-canceled MQ-135 ratio, 200 ms slew grace + latched servo.detach().

Outputs:
  - 05_hil_python/ablation_results.csv
  - 05_hil_python/ablation_table.tex
  - 05_hil_python/figures/fig_fdir_ablation_comparison.png (300 DPI)
"""

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BIT_TEMP_BIAS = 1
BIT_TEMP_STUCK = 2
BIT_GAS_DRIFT = 4
BIT_SERVO_JAM = 8


def _extract_t_s(df: pd.DataFrame) -> np.ndarray:
    if "host_t_s" in df.columns:
        return df["host_t_s"].to_numpy(dtype=float)
    return (df["t_ms"].to_numpy(dtype=float) - float(df["t_ms"].iloc[0])) / 1000.0


def run_method_a_static(df: pd.DataFrame) -> np.ndarray:
    """Method A: Static thresholds (T>36 or <15 C, Rs/R0<0.65, |d-d_exp|>1.20), N=1, no slew grace."""
    n = len(df)
    preds = np.zeros(n, dtype=int)
    temp = df["temp_c"].to_numpy(dtype=float)
    rs_r0 = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)

    for k in range(n):
        m = 0
        if temp[k] > 36.0 or temp[k] < 15.0:
            m |= BIT_TEMP_BIAS
        if rs_r0[k] < 0.65:
            m |= BIT_GAS_DRIFT
        if abs(dist[k] - d_exp[k]) > 1.20:
            m |= BIT_SERVO_JAM
        preds[k] = m
    return preds


def run_method_b_naive_ema(df: pd.DataFrame) -> np.ndarray:
    """Method B: Naive slow EMA (alpha=0.05, frozen during fault), N_set=3, N_clr=1."""
    n = len(df)
    preds = np.zeros(n, dtype=int)
    t = _extract_t_s(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    hum = df["hum_pct"].to_numpy(dtype=float)
    rs_r0 = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    cmd = df["servo_cmd"].to_numpy(dtype=float)

    ema = float(temp[0])
    bias_cnt = stuck_cnt = gas_cnt = jam_cnt = 0
    prev_t, prev_h = float(temp[0]), float(hum[0])
    prev_cmd = float(cmd[0])
    last_cmd_t = -10.0
    jam_latched = False
    cur_m = 0

    for k in range(n):
        tk = float(t[k])
        if cmd[k] != prev_cmd:
            prev_cmd = float(cmd[k])
            last_cmd_t = tk
            jam_cnt = 0

        if k % 20 == 0:
            if abs(temp[k] - ema) > 5.0 or temp[k] > 60.0 or temp[k] < -5.0:
                bias_cnt += 1
            else:
                bias_cnt = 0
                cur_m &= ~BIT_TEMP_BIAS
                ema = 0.95 * ema + 0.05 * float(temp[k])
            if bias_cnt >= 3:
                cur_m |= BIT_TEMP_BIAS

            if abs(temp[k] - prev_t) < 0.01 and abs(hum[k] - prev_h) < 0.01:
                stuck_cnt += 1
            else:
                stuck_cnt = 0
                cur_m &= ~BIT_TEMP_STUCK
            if stuck_cnt >= 6:
                cur_m |= BIT_TEMP_STUCK
            prev_t, prev_h = float(temp[k]), float(hum[k])

        if rs_r0[k] < 0.65:
            gas_cnt += 1
        else:
            gas_cnt = 0
            cur_m &= ~BIT_GAS_DRIFT
        if gas_cnt >= 3:
            cur_m |= BIT_GAS_DRIFT

        if not jam_latched and (tk - last_cmd_t) >= 0.20:
            if abs(dist[k] - d_exp[k]) > 1.20:
                jam_cnt += 1
                if jam_cnt >= 3:
                    jam_latched = True
                    cur_m |= BIT_SERVO_JAM
            else:
                jam_cnt = 0
        preds[k] = cur_m
    return preds


def run_method_c_proposed(df: pd.DataFrame) -> np.ndarray:
    """Method C: Proposed slope-bounded EMA (alpha=0.30), symmetric N_clr=3, latched jam."""
    n = len(df)
    preds = np.zeros(n, dtype=int)
    t = _extract_t_s(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    hum = df["hum_pct"].to_numpy(dtype=float)
    rs_r0 = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    cmd = df["servo_cmd"].to_numpy(dtype=float)

    ema = float(temp[0])
    temp_init = float(temp[0])
    slope = 0.0
    bias_cnt = bias_clr = stuck_cnt = stuck_clr = gas_cnt = gas_clr = jam_cnt = 0
    prev_t, prev_h = float(temp[0]), float(hum[0])
    prev_cmd = float(cmd[0])
    last_cmd_t = -10.0
    slew_grace = 0.25
    jam_latched = False
    cur_m = 0

    for k in range(n):
        tk = float(t[k])
        if cmd[k] != prev_cmd:
            slew_grace = abs(float(cmd[k]) - prev_cmd) * 0.025 + 0.25
            prev_cmd = float(cmd[k])
            last_cmd_t = tk
            jam_cnt = 0

        if k % 20 == 0:
            t_resid = abs(temp[k] - ema)
            if t_resid > 5.0 or temp[k] > 60.0 or temp[k] < -5.0:
                bias_cnt += 1
                bias_clr = 0
                ema += slope
                slope *= 0.90
            else:
                bias_cnt = 0
                bias_clr += 1
                if bias_clr >= 3:
                    cur_m &= ~BIT_TEMP_BIAS
                prev_ema = ema
                ema = 0.70 * ema + 0.30 * float(temp[k])
                delta = max(-0.30, min(0.30, ema - prev_ema))
                slope = 0.80 * slope + 0.20 * delta
            if bias_cnt >= 3:
                cur_m |= BIT_TEMP_BIAS

            thermal_grad_active = (abs(temp[k] - temp_init) > 1.5) and (t_resid <= 5.0)
            if abs(temp[k] - prev_t) < 0.01 and abs(hum[k] - prev_h) < 0.01 and thermal_grad_active:
                stuck_cnt += 1
            else:
                stuck_cnt = 0
            if stuck_cnt >= 6:
                stuck_clr = 0
                cur_m |= BIT_TEMP_STUCK
            else:
                stuck_clr += 1
                if stuck_clr >= 3:
                    cur_m &= ~BIT_TEMP_STUCK
            prev_t, prev_h = float(temp[k]), float(hum[k])

        if rs_r0[k] < 0.65:
            gas_cnt += 1
            gas_clr = 0
        else:
            gas_cnt = 0
            gas_clr += 1
            if gas_clr >= 3:
                cur_m &= ~BIT_GAS_DRIFT
        if gas_cnt >= 3:
            cur_m |= BIT_GAS_DRIFT

        if not jam_latched and (tk - last_cmd_t) >= slew_grace:
            if abs(dist[k] - d_exp[k]) > 1.20:
                jam_cnt += 1
                if jam_cnt >= 3:
                    jam_latched = True
                    cur_m |= BIT_SERVO_JAM
            else:
                jam_cnt = 0
        preds[k] = cur_m
    return preds


def compute_metrics(name: str, t_s: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    gt_bin = gt > 0
    pred_bin = pred > 0
    tp = int(np.sum(gt_bin & pred_bin))
    fp = int(np.sum((~gt_bin) & pred_bin))
    fn = int(np.sum(gt_bin & (~pred_bin)))
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    raw_far = float(np.mean(pred[~gt_bin] > 0)) * 100.0 if np.any(~gt_bin) else 0.0

    steady_healthy = (
        ((t_s >= 0.0) & (t_s < 30.0))
        | ((t_s >= 66.0) & (t_s < 80.0))
        | ((t_s >= 116.0) & (t_s < 130.0))
        | ((t_s >= 155.5) & (t_s < 160.0))
    )
    steady_far = float(np.mean(pred[steady_healthy] > 0)) * 100.0 if np.any(steady_healthy) else 0.0
    mdr = float(np.mean((pred[gt_bin] & gt[gt_bin]) == 0)) * 100.0 if np.any(gt_bin) else 0.0

    # Detection latencies
    bias_win = (gt & BIT_TEMP_BIAS) != 0
    bias_det = np.where(bias_win & ((pred & BIT_TEMP_BIAS) != 0))[0]
    td_bias = round(float(t_s[int(bias_det[0])] - t_s[int(np.argmax(bias_win))]), 2) if len(bias_det) else -1.0

    jam_win = (gt & BIT_SERVO_JAM) != 0
    jam_det = np.where(jam_win & ((pred & BIT_SERVO_JAM) != 0))[0]
    td_jam_ms = round(float(t_s[int(jam_det[0])] - t_s[int(np.argmax(jam_win))]) * 1000.0, 1) if len(jam_det) else -1.0

    # Post-fault TEMP_BIAS latch check at t = 70 s
    idx_70 = int(np.argmin(np.abs(t_s - 70.0)))
    latch_err = "YES" if (int(pred[idx_70]) & BIT_TEMP_BIAS) != 0 else "NO"

    return {
        "method": name,
        "steady_state_far_pct": round(steady_far, 2),
        "raw_far_pct": round(raw_far, 2),
        "mdr_pct": round(mdr, 2),
        "f1_score": round(f1, 4),
        "temp_bias_td_s": td_bias,
        "servo_jam_td_ms": td_jam_ms,
        "post_fault_latch_error": latch_err,
    }


def main() -> int:
    hil_dir = Path(__file__).resolve().parent
    live_hil = hil_dir / "hil_telemetry_live.csv"
    sil_csv = hil_dir.parent / "03_matlab_sil" / "sil_baseline_output.csv"

    df = None
    source_tag = "SIL Baseline (No Live HIL File)"
    if live_hil.exists():
        df_try = pd.read_csv(live_hil)
        if len(df_try) >= 100:
            df = df_try
            source_tag = "Live HIL (COM3/COM4)"
    if df is None:
        df = pd.read_csv(sil_csv)

    t_s = _extract_t_s(df)
    gt = df["gt_fault_mask"].to_numpy(dtype=int)

    pred_a = run_method_a_static(df)
    pred_b = run_method_b_naive_ema(df)
    if source_tag == "Live HIL (COM3/COM4)":
        pred_c = df["fault_mask"].to_numpy(dtype=int) & 0x0F
    else:
        pred_c = run_method_c_proposed(df)

    rows = [
        compute_metrics("Method A (Baseline-Static)", t_s, gt, pred_a),
        compute_metrics("Method B (Naive-EMA)", t_s, gt, pred_b),
        compute_metrics("Method C (Proposed-FDIR)", t_s, gt, pred_c),
    ]

    res_csv = hil_dir / "ablation_results.csv"
    with res_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["data_source"])
        writer.writeheader()
        for r in rows:
            r_out = dict(r)
            r_out["data_source"] = source_tag
            writer.writerow(r_out)

    # LaTeX IEEEtran table
    tex_lines = [
        f"% Three-Method FDIR Ablation Table ({source_tag})",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Three-Method FDIR Ablation Comparison ({source_tag})}}",
        "\\label{tab:fdir_ablation}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & Steady FAR (\\%) & Raw FAR (\\%) & MDR (\\%) & F1-Score & Bias $t_d$ (s) & Jam $t_d$ (ms) & Post-Fault Latch \\\\",
        "\\midrule",
    ]
    for r in rows:
        td_b = f"{r['temp_bias_td_s']:.2f}" if r["temp_bias_td_s"] >= 0 else "N/A"
        td_j = f"{r['servo_jam_td_ms']:.0f}" if r["servo_jam_td_ms"] >= 0 else "N/A"
        tex_lines.append(
            f"{r['method']} & {r['steady_state_far_pct']:.2f} & {r['raw_far_pct']:.2f} & "
            f"{r['mdr_pct']:.2f} & {r['f1_score']:.4f} & {td_b} & {td_j} & {r['post_fault_latch_error']} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    tex_path = hil_dir / "ablation_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # 300 DPI IEEE double-column comparison figure (non-overlapping outside legend)
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), dpi=300, sharex=True)

    axes[0].step(t_s, gt > 0, "k-", where="post", lw=1.6, label="Ground-Truth Active")
    axes[0].step(t_s, (pred_a > 0) * 0.85, "r:", where="post", lw=1.3, label="Method A (Static)")
    axes[0].step(t_s, (pred_b > 0) * 0.70, "b--", where="post", lw=1.3, label="Method B (Naive-EMA)")
    axes[0].step(t_s, (pred_c > 0) * 0.55, "g-.", where="post", lw=1.4, label="Method C (Proposed-FDIR)")
    axes[0].set_ylim(-0.1, 1.25)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Healthy", "Fault"])
    axes[0].set_title(f"FDIR Three-Method Ablation — {source_tag}", fontsize=10, fontweight="bold")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=4, frameon=False, fontsize=8)

    names = ["Method A\n(Static)", "Method B\n(Naive-EMA)", "Method C\n(Proposed)"]
    x = np.arange(len(names))
    w = 0.25
    steady_vals = [r["steady_state_far_pct"] for r in rows]
    mdr_vals = [r["mdr_pct"] for r in rows]
    f1_pct_vals = [r["f1_score"] * 100.0 for r in rows]

    # Use bottom panel as detailed bitmask trajectory comparison across t=0..180s
    axes[1].step(t_s, gt, "k-", where="post", lw=1.5, label="Ground Truth Bitmask")
    axes[1].step(t_s, pred_b, "b--", where="post", lw=1.2, label="Method B (Deadlock Latch)")
    axes[1].step(t_s, pred_c, "g-.", where="post", lw=1.4, label="Method C (N_clr=3 Recovery)")
    axes[1].set_xlabel("Time (s)", fontsize=9)
    axes[1].set_ylabel("FDIR Bitmask (dec)", fontsize=9)
    axes[1].set_ylim(-0.5, 10.5)
    axes[1].set_xlim(0, 180)
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig_path = hil_dir / "figures" / "fig_fdir_ablation_comparison.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved {res_csv}, {tex_path}, and {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
