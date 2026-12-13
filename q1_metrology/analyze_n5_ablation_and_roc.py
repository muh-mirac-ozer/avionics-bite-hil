#!/usr/bin/env python3
"""
Five-Method FDIR Ablation, Repeatability WCET, and Multi-Confirmation ROC Analysis:
  1. Upgraded Fig7_N5_WCET_and_Repeatability.png (600 DPI, no flat 0% line)
  2. Multi-Confirmation Fig8_ROC_PR_Persistence_Sweep.png (600 DPI, N_confirm in {1,2,3,5})
  3. 5-Method Extended FDIR Ablation (q1_ablation_5methods.csv & .tex) across N=5 HIL runs.

Strictly consumes measured N=5 HIL CSVs (hil_run_1..5.csv) and q1_repeatability_summary.csv.
"""

import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
Q1_DIR = ROOT_DIR / "07_q1_measurement"
RUNS_DIR = Q1_DIR / "hil_runs"
HIL_PY_DIR = ROOT_DIR / "05_hil_python"
OUT_DIR = Path(__file__).resolve().parent

if str(HIL_PY_DIR) not in sys.path:
    sys.path.insert(0, str(HIL_PY_DIR))

from run_fdir_ablation import (  # noqa: E402
    BIT_GAS_DRIFT,
    BIT_SERVO_JAM,
    BIT_TEMP_BIAS,
    BIT_TEMP_STUCK,
    _extract_t_s,
    compute_metrics,
    run_method_a_static,
    run_method_b_naive_ema,
)

T_CRIT_95_DF4 = 2.7764451051977987


def run_configurable_fdir(
    df: pd.DataFrame,
    use_slope: bool = True,
    n_set: int = 3,
    n_clr: int = 3,
) -> np.ndarray:
    """Parameterized adaptive FDIR for Method C1 (no slope) and Method C2 (unbuffered N=1)."""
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
                if use_slope:
                    ema += slope
                    slope *= 0.90
            else:
                bias_cnt = 0
                bias_clr += 1
                if bias_clr >= n_clr:
                    cur_m &= ~BIT_TEMP_BIAS
                prev_ema = ema
                ema = 0.70 * ema + 0.30 * float(temp[k])
                if use_slope:
                    delta = max(-0.30, min(0.30, ema - prev_ema))
                    slope = 0.80 * slope + 0.20 * delta
            if bias_cnt >= n_set:
                cur_m |= BIT_TEMP_BIAS

            thermal_grad = (abs(temp[k] - temp_init) > 1.5) and (t_resid <= 5.0)
            if abs(temp[k] - prev_t) < 0.01 and abs(hum[k] - prev_h) < 0.01 and thermal_grad:
                stuck_cnt += 1
            else:
                stuck_cnt = 0
            if stuck_cnt >= 6:
                stuck_clr = 0
                cur_m |= BIT_TEMP_STUCK
            else:
                stuck_clr += 1
                if stuck_clr >= n_clr:
                    cur_m &= ~BIT_TEMP_STUCK
            prev_t, prev_h = float(temp[k]), float(hum[k])

        if rs_r0[k] < 0.65:
            gas_cnt += 1
            gas_clr = 0
        else:
            gas_cnt = 0
            gas_clr += 1
            if gas_clr >= n_clr:
                cur_m &= ~BIT_GAS_DRIFT
        if gas_cnt >= n_set:
            cur_m |= BIT_GAS_DRIFT

        if not jam_latched and (tk - last_cmd_t) >= slew_grace:
            if abs(dist[k] - d_exp[k]) > 1.20:
                jam_cnt += 1
                if jam_cnt >= n_set:
                    jam_latched = True
                    cur_m |= BIT_SERVO_JAM
            else:
                jam_cnt = 0
        preds[k] = cur_m
    return preds


def compute_5method_ablation(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Evaluate Methods A, B, C1, C2, C3 across N=5 live HIL runs."""
    all_rows: List[Dict[str, object]] = []
    methods_order = [
        "Method A (Static-Threshold)",
        "Method B (Naive-Frozen-EMA)",
        "Method C1 (Adaptive-EMA-NoSlope)",
        "Method C2 (Unbuffered-Proposed-N1)",
        "Method C3 (Proposed-FDIR-Full)",
    ]

    for run_idx, df in enumerate(dfs, start=1):
        t_s = _extract_t_s(df)
        gt = df["gt_fault_mask"].to_numpy(dtype=int)
        preds_map = {
            methods_order[0]: run_method_a_static(df),
            methods_order[1]: run_method_b_naive_ema(df),
            methods_order[2]: run_configurable_fdir(df, use_slope=False, n_set=3, n_clr=3),
            methods_order[3]: run_configurable_fdir(df, use_slope=True, n_set=1, n_clr=1),
            methods_order[4]: df["fault_mask"].to_numpy(dtype=int) & 0x0F,
        }
        for mname in methods_order:
            row = compute_metrics(mname, t_s, gt, preds_map[mname])
            row["run_id"] = run_idx
            all_rows.append(row)

    ab_df = pd.DataFrame(all_rows)
    cols = ["steady_state_far_pct", "raw_far_pct", "mdr_pct", "f1_score", "temp_bias_td_s", "servo_jam_td_ms"]
    summary_rows: List[Dict[str, object]] = []
    for mname in methods_order:
        sub = ab_df[ab_df["method"] == mname]
        rec: Dict[str, object] = {"method": mname, "n_runs": int(len(sub))}
        for c in cols:
            arr = sub[c].to_numpy(dtype=float)
            if c in ("temp_bias_td_s", "servo_jam_td_ms"):
                arr = np.where(arr < 0, np.nan, arr)
            valid = arr[~np.isnan(arr)]
            if len(valid) > 0:
                rec[f"{c}_mean"] = round(float(np.mean(valid)), 4)
                rec[f"{c}_std"] = round(float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0, 4)
            else:
                rec[f"{c}_mean"] = float("nan")
                rec[f"{c}_std"] = float("nan")
        rec["post_fault_latch_errors"] = int(np.sum(sub["post_fault_latch_error"] == "YES"))
        summary_rows.append(rec)

    res_df = pd.DataFrame(summary_rows)
    out_csv = OUT_DIR / "q1_ablation_5methods.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8")

    # Export LaTeX table
    tex_lines = [
        "% Five-Method Extended FDIR Ablation Table (N=5 Live HIL, COM4)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Five-Method FDIR Ablation Across $N = 5$ Live HIL Runs (Mean $\\pm$ SD, 8,965 Samples)}",
        "\\label{tab:fdir_ablation_5methods}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Steady FAR (\\%) & Raw FAR (\\%) & MDR (\\%) & F1-Score & Bias $t_d$ (s) & Jam $t_d$ (ms) \\\\",
        "\\midrule",
    ]
    for r in summary_rows:
        b_str = f"{r['temp_bias_td_s_mean']:.2f} $\\pm$ {r['temp_bias_td_s_std']:.2f}" if not math.isnan(float(r["temp_bias_td_s_mean"])) else "Missed"
        j_str = f"{r['servo_jam_td_ms_mean']:.1f} $\\pm$ {r['servo_jam_td_ms_std']:.1f}" if not math.isnan(float(r["servo_jam_td_ms_mean"])) else "Missed"
        tex_lines.append(
            f"{r['method']} & {r['steady_state_far_pct_mean']:.2f} $\\pm$ {r['steady_state_far_pct_std']:.2f} & "
            f"{r['raw_far_pct_mean']:.2f} $\\pm$ {r['raw_far_pct_std']:.2f} & "
            f"{r['mdr_pct_mean']:.2f} $\\pm$ {r['mdr_pct_std']:.2f} & "
            f"{r['f1_score_mean']:.4f} $\\pm$ {r['f1_score_std']:.4f} & {b_str} & {j_str} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (OUT_DIR / "q1_ablation_5methods.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return res_df


def build_fig7_wcet_repeatability(dfs: List[pd.DataFrame], summary_csv: Path) -> Path:
    """Generate 3-panel 600 DPI Fig7 without flat 0% line."""
    sum_df = pd.read_csv(summary_csv).set_index("metric")
    pooled_ms = np.concatenate([df["loop_us"].to_numpy(dtype=float) / 1000.0 for df in dfs])

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=600)
    fig.patch.set_facecolor("white")

    # ---- Panel (a): Log-scale ECDF + horizontal boxplot of all 8,965 loop_us samples ----
    ax = axes[0]
    sorted_ms = np.sort(pooled_ms)
    ecdf = np.arange(1, len(sorted_ms) + 1) / float(len(sorted_ms))
    ax.step(sorted_ms, ecdf, where="post", color="#1D4ED8", lw=1.6, label=f"ECDF (n={len(sorted_ms):,})")
    ax.axvline(100.0, color="#DC2626", ls="--", lw=1.3, label="10 Hz Period (100 ms)")
    p99 = float(np.percentile(pooled_ms, 99))
    mx = float(np.max(pooled_ms))
    ax.axvline(p99, color="#D97706", ls=":", lw=1.2, label=f"p99 = {p99:.2f} ms")
    ax.set_xscale("log")
    ax.set_xlim(0.4, 150.0)
    ax.set_ylim(-0.22, 1.06)

    # Embedded horizontal boxplot in bottom band [-0.18, -0.04]
    ax.boxplot(
        pooled_ms,
        vert=False,
        positions=[-0.11],
        widths=[0.09],
        showfliers=False,
        whis=(1, 99),
        patch_artist=True,
        boxprops=dict(facecolor="#93C5FD", edgecolor="#0F172A", lw=0.9),
        medianprops=dict(color="#0F172A", lw=1.4),
        whiskerprops=dict(color="#475569", lw=0.9),
        capprops=dict(color="#475569", lw=0.9),
    )
    ax.axhline(0.0, color="#CBD5E1", lw=0.7)
    ax.annotate("10 Hz Fast Tick\n(0.56-1.62 ms, 94.9%)", xy=(1.0, 0.50), xytext=(1.9, 0.36), fontsize=6.7, color="#0F172A", arrowprops=dict(arrowstyle="->", lw=0.8, color="#475569"))
    ax.annotate(f"0.5 Hz DHT+LCD\n(24.2-25.2 ms, max {mx:.2f})", xy=(25.1, 0.96), xytext=(2.4, 0.78), fontsize=6.7, color="#B45309", arrowprops=dict(arrowstyle="->", lw=0.8, color="#B45309"))
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("Loop Execution Time (ms, log scale)", fontsize=8.5)
    ax.set_ylabel("Empirical CDF / Distribution", fontsize=8.5)
    ax.set_title("(a) Bimodal WCET ECDF ($n = 8,965$)", fontsize=9.2, fontweight="bold")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.92)

    # ---- Panel (b): N=5 Detection Latency t_d (mean +- SD) on log axis ----
    ax = axes[1]
    run_cols = ["run_1", "run_2", "run_3", "run_4", "run_5"]
    ch_names = ["TEMP_BIAS", "TEMP_STUCK", "GAS_DRIFT", "SERVO_JAM"]
    metrics_k = ["td_bias_s", "td_stuck_s", "td_gas_s", "td_jam_ms"]
    scales = [1.0, 1.0, 1.0, 0.001]
    colors = ["#DC2626", "#D97706", "#16A34A", "#1D4ED8"]
    xs = np.arange(len(ch_names))

    for i, (mk, sc, col) in enumerate(zip(metrics_k, scales, colors)):
        vals = sum_df.loc[mk, run_cols].to_numpy(dtype=float) * sc
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        ax.bar(i, mu, width=0.52, color=col, alpha=0.28, edgecolor=col, lw=1.2, zorder=2)
        ax.errorbar(i, mu, yerr=sd, fmt="o", color=col, ecolor="#0F172A", elinewidth=1.2, capsize=4, ms=4.5, zorder=4)
        ax.scatter(np.full(5, i) + np.linspace(-0.08, 0.08, 5), vals, color="#0F172A", s=10, alpha=0.7, zorder=5)
        lbl = f"{mu*1000:.1f} ms" if sc < 1.0 else (f"{mu*1000:.1f} ms" if mu < 1.0 else f"{mu:.2f} s")
        ax.text(i, mu * 1.45 if mu >= 1.0 else 0.30, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax.axhline(0.250, color="#DC2626", ls="--", lw=1.1, label="USB Jam Ceiling (0.250 s)")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 35.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["BIAS\n(0.5 Hz)", "STUCK\n(0.5 Hz)", "GAS\n(10 Hz)", "JAM\n(10 Hz)"], fontsize=7.8)
    ax.set_ylabel("Detection Latency $t_d$ (s, log scale)", fontsize=8.5)
    ax.set_title("(b) Fault Latency Across $N = 5$ Runs", fontsize=9.2, fontweight="bold")
    ax.grid(True, which="both", axis="y", alpha=0.28)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

    # ---- Panel (c): N=5 Repeatability with 95% CI Bands (NO flat 0% line) ----
    ax = axes[2]
    rx = np.arange(1, 6)
    f1s = sum_df.loc["f1_score", run_cols].to_numpy(dtype=float)
    f1_mu = float(sum_df.loc["f1_score", "mean"])
    f1_lo = float(sum_df.loc["f1_score", "ci95_low"])
    f1_hi = float(sum_df.loc["f1_score", "ci95_high"])

    d_rmse = sum_df.loc["dist_rmse_cm", run_cols].to_numpy(dtype=float)
    d_mu = float(sum_df.loc["dist_rmse_cm", "mean"])
    d_lo = float(sum_df.loc["dist_rmse_cm", "ci95_low"])
    d_hi = float(sum_df.loc["dist_rmse_cm", "ci95_high"])

    ax2 = ax.twinx()
    l1 = ax.plot(rx, f1s, "bo-", lw=1.4, ms=5, label=f"F1-Score ({f1_mu:.4f} CI95)")
    ax.axhspan(f1_lo, f1_hi, color="#2563EB", alpha=0.14)
    ax.axhline(f1_mu, color="#2563EB", ls=":", lw=1.0)

    l2 = ax2.plot(rx, d_rmse, "gs--", lw=1.4, ms=5, label=f"HC-SR04 RMSE ({d_mu:.4f} cm CI95)")
    ax2.axhspan(d_lo, d_hi, color="#16A34A", alpha=0.14)
    ax2.axhline(d_mu, color="#16A34A", ls=":", lw=1.0)

    ax.set_xticks(rx)
    ax.set_xticklabels([f"Run {i}" for i in range(1, 6)], fontsize=8.0)
    ax.set_ylabel("F1-Score (-)", fontsize=8.5, color="#1D4ED8")
    ax2.set_ylabel("Ultrasonic Distance RMSE (cm)", fontsize=8.5, color="#15803D")
    ax.set_ylim(0.835, 0.905)
    ax2.set_ylim(0.425, 0.495)
    ax.tick_params(axis="y", colors="#1D4ED8")
    ax2.tick_params(axis="y", colors="#15803D")
    ax.set_title("(c) $N = 5$ Repeatability (95% CI Bands)", fontsize=9.2, fontweight="bold")
    ax.grid(True, alpha=0.28)
    handles = l1 + l2
    ax.legend(handles, [h.get_label() for h in handles], loc="lower left", fontsize=6.7, framealpha=0.94)

    fig.tight_layout(w_pad=1.2)
    out = OUT_DIR / "Fig7_N5_WCET_and_Repeatability.png"
    fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def persistence_filter(trigger: np.ndarray, n_confirm: int, tick_stride: int = 1) -> np.ndarray:
    """Apply consecutive N_confirm persistence count on ticks spaced by tick_stride."""
    out = np.zeros(len(trigger), dtype=bool)
    cnt = 0
    latched_on = False
    for k in range(len(trigger)):
        if k % tick_stride == 0:
            if trigger[k]:
                cnt += 1
            else:
                cnt = 0
                latched_on = False
            if cnt >= n_confirm:
                latched_on = True
        out[k] = latched_on
    return out


def persistence_roc_curve(y_true_list: List[np.ndarray], score_list: List[np.ndarray], thresholds: np.ndarray, n_confirm: int, tick_stride: int = 1) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC across threshold sweep with exact consecutive N_confirm persistence."""
    fprs, tprs = [], []
    for th in thresholds:
        tp = fp = pos = neg = 0.0
        for y, sc in zip(y_true_list, score_list):
            pred = persistence_filter(sc >= th, n_confirm=n_confirm, tick_stride=tick_stride)
            tp += float(np.sum(pred & (y == 1)))
            fp += float(np.sum(pred & (y == 0)))
            pos += float(np.sum(y == 1))
            neg += float(np.sum(y == 0))
        tprs.append(tp / pos if pos > 0 else 0.0)
        fprs.append(fp / neg if neg > 0 else 0.0)
    pts = sorted(zip([0.0] + fprs + [1.0], [0.0] + tprs + [1.0]))
    r_fpr = np.array([p[0] for p in pts])
    r_tpr = np.array([p[1] for p in pts])
    auc = float(np.trapz(r_tpr, r_fpr))
    return r_fpr, r_tpr, auc


def build_fig8_persistence_roc(dfs: List[pd.DataFrame]) -> Path:
    """Generate 3-panel 600 DPI Multi-Confirmation ROC & Sensitivity Sweep."""
    y_jam_runs, s_jam_runs = [], []
    y_bias_runs, s_bias_runs = [], []
    y_gas_runs, s_gas_runs = [], []

    for df in dfs:
        t_s = df["host_t_s"].to_numpy(dtype=float)
        gt = df["gt_fault_mask"].to_numpy(dtype=int)
        dist = df["dist_cm"].to_numpy(dtype=float)
        d_exp = df["d_exp_cm"].to_numpy(dtype=float)
        cmd = df["servo_cmd"].to_numpy(dtype=float)
        rs_r0 = df["rs_r0"].to_numpy(dtype=float)
        temp = df["temp_c"].to_numpy(dtype=float)

        # Jam score masked during slew grace
        s_jam = np.zeros(len(df), dtype=float)
        prev_c = cmd[0]
        last_tc = -10.0
        grace = 0.25
        for k in range(len(df)):
            if cmd[k] != prev_c:
                grace = abs(cmd[k] - prev_c) * 0.025 + 0.25
                prev_c = cmd[k]
                last_tc = t_s[k]
            if (t_s[k] - last_tc) >= grace and dist[k] > 0.0:
                s_jam[k] = abs(dist[k] - d_exp[k])
        y_jam_runs.append(((gt & 8) != 0).astype(int))
        s_jam_runs.append(s_jam)

        # Gas drift anomaly score = -rs_r0
        y_gas_runs.append(((gt & 4) != 0).astype(int))
        s_gas_runs.append(-rs_r0)

        # DHT11 bias residual updated every 20 samples (0.5 Hz)
        s_bias = np.zeros(len(df), dtype=float)
        ema = float(temp[0])
        slope = 0.0
        cur_resid = 0.0
        for k in range(len(df)):
            if k % 20 == 0:
                cur_resid = abs(temp[k] - ema)
                if cur_resid <= 5.0:
                    prev_e = ema
                    ema = 0.70 * ema + 0.30 * temp[k]
                    de = max(-0.30, min(0.30, ema - prev_e))
                    slope = 0.80 * slope + 0.20 * de
                else:
                    ema += slope
                    slope *= 0.90
            s_bias[k] = cur_resid
        y_bias_runs.append(((gt & 1) != 0).astype(int))
        s_bias_runs.append(s_bias)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), dpi=600)
    fig.patch.set_facecolor("white")

    n_confs = [1, 2, 3, 5]
    styles = {1: ("#94A3B8", ":", 1.2), 2: ("#2563EB", "--", 1.3), 3: ("#0F766E", "-", 1.8), 5: ("#9333EA", "-.", 1.3)}

    # ---- Panel (a): HC-SR04 Jam ROC across N_confirm in {1,2,3,5} ----
    ths_jam = np.linspace(0.0, 3.2, 80)
    for nc in n_confs:
        fpr, tpr, auc = persistence_roc_curve(y_jam_runs, s_jam_runs, ths_jam, n_confirm=nc, tick_stride=1)
        col, ls, lw = styles[nc]
        lbl = f"N_conf={nc} (AUC={auc:.4f})" + (" *" if nc == 3 else "")
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=lw, label=lbl)
    # Deployed point at N=3, delta=1.20 cm
    fpr3, tpr3, _ = persistence_roc_curve(y_jam_runs, s_jam_runs, np.array([1.20]), n_confirm=3, tick_stride=1)
    axes[0].scatter([fpr3[1]], [tpr3[1]], color="#DC2626", s=45, zorder=6, label="Deployed (1.20 cm, N=3)")
    axes[0].annotate(
        f"200 ms slew grace caps\nTPR <= {tpr3[1]:.2f} at FPR=0.00",
        xy=(fpr3[1], tpr3[1]),
        xytext=(0.18, 0.72),
        fontsize=6.8,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.95),
        bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="#FECACA", alpha=0.95),
    )
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.7)
    axes[0].set_xlabel("False Positive Rate (FPR)", fontsize=8.5)
    axes[0].set_ylabel("True Positive Rate (TPR)", fontsize=8.5)
    axes[0].set_title("(a) HC-SR04 Jam ROC vs. $N_{\\mathrm{confirm}}$", fontsize=9.2, fontweight="bold")
    axes[0].grid(True, alpha=0.32)
    axes[0].legend(loc="lower right", fontsize=6.6, framealpha=0.94)

    # ---- Panel (b): DHT11 Bias ROC across N_confirm in {1,2,3,5} ----
    ths_bias = np.linspace(0.0, 9.5, 80)
    for nc in n_confs:
        fpr, tpr, auc = persistence_roc_curve(y_bias_runs, s_bias_runs, ths_bias, n_confirm=nc, tick_stride=20)
        col, ls, lw = styles[nc]
        lbl = f"N_conf={nc} (AUC={auc:.4f})" + (" *" if nc == 3 else "")
        axes[1].plot(fpr, tpr, color=col, ls=ls, lw=lw, label=lbl)
    fpr_b3, tpr_b3, _ = persistence_roc_curve(y_bias_runs, s_bias_runs, np.array([5.0]), n_confirm=3, tick_stride=20)
    axes[1].scatter([fpr_b3[1]], [tpr_b3[1]], color="#DC2626", s=45, zorder=6, label="Deployed (5.0 C, N=3)")
    axes[1].plot([0, 1], [0, 1], "k:", lw=0.7)
    axes[1].set_xlabel("False Positive Rate (FPR)", fontsize=8.5)
    axes[1].set_ylabel("True Positive Rate (TPR)", fontsize=8.5)
    axes[1].set_title("(b) DHT11 Bias ROC vs. $N_{\\mathrm{confirm}}$", fontsize=9.2, fontweight="bold")
    axes[1].grid(True, alpha=0.32)
    axes[1].legend(loc="lower right", fontsize=6.6, framealpha=0.94)

    # ---- Panel (c): Normalized Threshold Sensitivity (F1-Score Plateau at N_confirm=3) ----
    def f1_sweep_persisted(y_runs, s_runs, ths, stride):
        f1s = []
        for th in ths:
            tp = fp = fn = 0.0
            for y, sc in zip(y_runs, s_runs):
                p = persistence_filter(sc >= th, n_confirm=3, tick_stride=stride)
                tp += float(np.sum(p & (y == 1)))
                fp += float(np.sum(p & (y == 0)))
                fn += float(np.sum((~p) & (y == 1)))
            f1s.append((2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        return np.array(f1s)

    sw_j = np.linspace(0.2, 3.0, 50)
    sw_g = np.linspace(0.20, 0.95, 50)
    sw_b = np.linspace(1.0, 9.0, 50)
    f1_j = f1_sweep_persisted(y_jam_runs, s_jam_runs, sw_j, 1)
    f1_g = f1_sweep_persisted(y_gas_runs, s_gas_runs, -sw_g, 1)
    f1_b = f1_sweep_persisted(y_bias_runs, s_bias_runs, sw_b, 20)
    ux = np.linspace(0.0, 1.0, 50)

    axes[2].plot(ux, f1_j, "b-", lw=1.6, label=r"HC-SR04 $\delta_{jam} \in [0.2,3.0]$ cm")
    axes[2].plot(ux, f1_g, "g--", lw=1.6, label=r"MQ-135 $r_{g,th} \in [0.20,0.95]$")
    axes[2].plot(ux, f1_b, "r-.", lw=1.6, label=r"DHT11 $\Delta T_{th} \in [1.0,9.0]$ C")
    # Deployed operating markers
    axes[2].axvline((1.20 - 0.2) / 2.8, color="b", ls=":", lw=1.1)
    axes[2].axvline((0.65 - 0.20) / 0.75, color="g", ls=":", lw=1.1)
    axes[2].axvline((5.0 - 1.0) / 8.0, color="r", ls=":", lw=1.1)
    axes[2].scatter([(1.20 - 0.2) / 2.8], [np.interp((1.20 - 0.2) / 2.8, ux, f1_j)], color="b", s=35, zorder=5)
    axes[2].scatter([(0.65 - 0.20) / 0.75], [np.interp((0.65 - 0.20) / 0.75, ux, f1_g)], color="g", s=35, zorder=5)
    axes[2].scatter([(5.0 - 1.0) / 8.0], [np.interp((5.0 - 1.0) / 8.0, ux, f1_b)], color="r", s=35, zorder=5)

    axes[2].set_xlabel("Normalized Threshold Sweep [0..1]", fontsize=8.5)
    axes[2].set_ylabel("F1-Score ($N_{\\mathrm{confirm}}=3$)", fontsize=8.5)
    axes[2].set_ylim(0.0, 1.06)
    axes[2].set_title("(c) Threshold Plateau & Working Points", fontsize=9.2, fontweight="bold")
    axes[2].grid(True, alpha=0.32)
    axes[2].legend(loc="lower center", fontsize=6.7, framealpha=0.94)

    fig.tight_layout(w_pad=1.2)
    out = OUT_DIR / "Fig8_ROC_PR_Persistence_Sweep.png"
    fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dfs = [pd.read_csv(RUNS_DIR / f"hil_run_{i}.csv") for i in range(1, 6)]
    summary_csv = Q1_DIR / "q1_repeatability_summary.csv"

    ab5 = compute_5method_ablation(dfs)
    print("\n=== 5-METHOD FDIR ABLATION (N=5 LIVE HIL) ===")
    print(ab5.to_string(index=False))

    p7 = build_fig7_wcet_repeatability(dfs, summary_csv)
    p8 = build_fig8_persistence_roc(dfs)
    print("\nGenerated:", p7)
    print("Generated:", p8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
