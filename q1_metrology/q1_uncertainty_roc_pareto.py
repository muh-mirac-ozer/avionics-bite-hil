#!/usr/bin/env python3
"""
JCGM 100:2008 GUM Uncertainty Propagation, ROC/PR Sensitivity,
OpenFOAM CHT Dimensionless Pareto Analysis (Nu, Eu, eta_th), and N=5 WCET Plots.

Consumes strictly measured N=5 HIL data (07_q1_measurement/hil_runs/hil_run_1..5.csv)
and verified OpenFOAM CHT outputs (02_cad_ansys/simscale_openfoam/simscale_thermal_results.csv).
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
Q1_DIR = Path(__file__).resolve().parent
FIG_DIR = Q1_DIR / "figures"

D_H_M = 0.048
K_AIR_W_MK = 0.0262
RHO_AIR_KG_M3 = 1.184
V_IN_M_S = 1.5
T_INF_C = 25.0
Q_LRU_W = 15.0
K_COVERAGE = 2.0  # ~95% confidence under GUM


def compute_gum_budget(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Compute JCGM 100:2008 combined standard uncertainty u_c and expanded U (k=2)."""
    # 1. Pool Type-A experimental standard deviations on clean steady-state windows
    t_stds: List[Tuple[int, float]] = []
    rg_stds: List[Tuple[int, float]] = []
    d_stds: List[Tuple[int, float]] = []
    t_means: List[float] = []
    d_means: List[float] = []
    adc0_means: List[float] = []

    for df in dfs:
        t_s = df["host_t_s"].to_numpy(dtype=float)
        # Clean initial 0..30s window (before any fault injection) for T and r_g
        w_init = (t_s >= 2.0) & (t_s < 30.0) & (df["gt_fault_mask"] == 0)
        if np.sum(w_init) > 5:
            t_vals = df.loc[w_init, "temp_c"].to_numpy(dtype=float)
            rg_vals = df.loc[w_init, "rs_r0"].to_numpy(dtype=float)
            adc_vals = df.loc[w_init, "mq_adc"].to_numpy(dtype=float)
            t_stds.append((len(t_vals) - 1, float(np.std(t_vals, ddof=1))))
            rg_stds.append((len(rg_vals) - 1, float(np.std(rg_vals, ddof=1))))
            t_means.append(float(np.mean(t_vals)))
            # Clean-air baseline ADC_0 where rs_r0 ~ 1.000
            clean_adc = adc_vals[np.abs(rg_vals - 1.0) <= 0.15]
            if len(clean_adc) > 0:
                adc0_means.append(float(np.mean(clean_adc)))

        # Settled healthy windows grouped by servo_cmd for HC-SR04 Type-A repeatability
        cmd = df["servo_cmd"].to_numpy(dtype=float)
        t_change = np.zeros(len(df), dtype=float)
        prev_c = cmd[0]
        last_tc = -10.0
        for idx in range(len(df)):
            if cmd[idx] != prev_c:
                last_tc = t_s[idx]
                prev_c = cmd[idx]
            t_change[idx] = t_s[idx] - last_tc
        w_dist = (df["gt_fault_mask"] == 0) & (t_change >= 1.5) & (df["dist_cm"] > 0.0)
        for ang in np.unique(cmd[w_dist]):
            dv = df.loc[w_dist & (cmd == ang), "dist_cm"].to_numpy(dtype=float)
            if len(dv) >= 5:
                d_stds.append((len(dv) - 1, float(np.std(dv, ddof=1))))
                d_means.append(float(np.mean(dv)))

    def pooled_std(items: List[Tuple[int, float]]) -> Tuple[float, int]:
        dof = sum(n for n, _ in items)
        ss = sum(n * (s ** 2) for n, s in items)
        return (math.sqrt(ss / dof) if dof > 0 else 0.0), dof

    u_a_t, dof_t = pooled_std(t_stds)
    u_a_rg, dof_rg = pooled_std(rg_stds)
    u_a_d, dof_d = pooled_std(d_stds)

    mean_t_c = float(np.mean(t_means)) if t_means else 23.0
    mean_d_cm = float(np.mean(d_means)) if d_means else 6.0
    mean_adc0 = float(np.mean(adc0_means)) if adc0_means else 65.0

    # --- Channel 1: HC-SR04 Ultrasonic Distance d (cm) ---
    c_sound_m_s = 331.3 + 0.606 * mean_t_c
    dd_timer_cm = c_sound_m_s * 4.0e-6 * 0.5 * 100.0  # 4 us @ 8 MHz micros(), round-trip /2
    u_b_timer_cm = dd_timer_cm / math.sqrt(12.0)
    u_b_temp_k = 2.0 / math.sqrt(3.0)
    dd_dT_cm_k = mean_d_cm * (0.606 / c_sound_m_s)
    u_b_sound_cm = abs(dd_dT_cm_k) * u_b_temp_k
    u_b_d_total = math.sqrt(u_b_timer_cm ** 2 + u_b_sound_cm ** 2)
    u_c_d = math.sqrt(u_a_d ** 2 + u_b_d_total ** 2)
    U_d = K_COVERAGE * u_c_d

    # --- Channel 2: MQ-135 Ratio r_g = (1023/ADC - 1) / (1023/ADC0 - 1) ---
    # Evaluate analytical sensitivity at clean-air mean ADC0 (r_g = 1.0)
    u_b_adc = 0.5 / math.sqrt(3.0)  # +-0.5 LSB rectangular
    denom0 = (1023.0 / mean_adc0) - 1.0
    drg_dadc = (-1023.0 / (mean_adc0 ** 2)) / denom0
    drg_dadc0 = ((1023.0 / mean_adc0 - 1.0) * (1023.0 / (mean_adc0 ** 2))) / (denom0 ** 2)
    u_b_rg_clean = math.sqrt((drg_dadc * u_b_adc) ** 2 + (drg_dadc0 * u_b_adc) ** 2)
    u_c_rg_clean = math.sqrt(u_a_rg ** 2 + u_b_rg_clean ** 2)
    U_rg_clean = K_COVERAGE * u_c_rg_clean

    # Also evaluate partial derivatives at fault threshold r_g = 0.65 (higher ADC)
    adc_th = 1023.0 / (0.65 * denom0 + 1.0)
    drg_dadc_th = (-1023.0 / (adc_th ** 2)) / denom0
    drg_dadc0_th = ((1023.0 / adc_th - 1.0) * (1023.0 / (mean_adc0 ** 2))) / (denom0 ** 2)
    u_b_rg_th = math.sqrt((drg_dadc_th * u_b_adc) ** 2 + (drg_dadc0_th * u_b_adc) ** 2)
    u_c_rg_th = math.sqrt(u_a_rg ** 2 + u_b_rg_th ** 2)
    U_rg_th = K_COVERAGE * u_c_rg_th

    # --- Channel 3: DHT11 Temperature T (degC) ---
    u_b_t_quant = 1.0 / math.sqrt(12.0)
    u_b_t_acc = 2.0 / math.sqrt(3.0)
    u_b_t_total = math.sqrt(u_b_t_quant ** 2 + u_b_t_acc ** 2)
    u_c_t = math.sqrt(u_a_t ** 2 + u_b_t_total ** 2)
    U_t = K_COVERAGE * u_c_t

    rows = [
        {
            "channel": "HC-SR04 Distance d",
            "unit": "cm",
            "operating_point": f"d_mean={mean_d_cm:.2f} cm, T_mean={mean_t_c:.2f} C",
            "type_a_std_uA": round(u_a_d, 5),
            "dof_uA": dof_d,
            "type_b_components": f"timer_4us={u_b_timer_cm:.5f}; c_sound_T={u_b_sound_cm:.5f}",
            "type_b_combined_uB": round(u_b_d_total, 5),
            "combined_u_c": round(u_c_d, 5),
            "coverage_k": K_COVERAGE,
            "expanded_U_95": round(U_d, 4),
        },
        {
            "channel": "MQ-135 Ratio r_g (clean air)",
            "unit": "-",
            "operating_point": f"ADC=ADC0={mean_adc0:.1f} LSB (r_g=1.00)",
            "type_a_std_uA": round(u_a_rg, 5),
            "dof_uA": dof_rg,
            "type_b_components": f"10bit_ADC=0.2887 LSB; d_rg/d_ADC={drg_dadc:.5f}; d_rg/d_ADC0={drg_dadc0:.5f}",
            "type_b_combined_uB": round(u_b_rg_clean, 5),
            "combined_u_c": round(u_c_rg_clean, 5),
            "coverage_k": K_COVERAGE,
            "expanded_U_95": round(U_rg_clean, 4),
        },
        {
            "channel": "MQ-135 Ratio r_g (threshold)",
            "unit": "-",
            "operating_point": f"ADC={adc_th:.1f}, ADC0={mean_adc0:.1f} LSB (r_g=0.65)",
            "type_a_std_uA": round(u_a_rg, 5),
            "dof_uA": dof_rg,
            "type_b_components": f"10bit_ADC=0.2887 LSB; d_rg/d_ADC={drg_dadc_th:.5f}; d_rg/d_ADC0={drg_dadc0_th:.5f}",
            "type_b_combined_uB": round(u_b_rg_th, 5),
            "combined_u_c": round(u_c_rg_th, 5),
            "coverage_k": K_COVERAGE,
            "expanded_U_95": round(U_rg_th, 4),
        },
        {
            "channel": "DHT11 Temperature T",
            "unit": "degC",
            "operating_point": f"T_mean={mean_t_c:.2f} C",
            "type_a_std_uA": round(u_a_t, 5),
            "dof_uA": dof_t,
            "type_b_components": f"quant_1C={u_b_t_quant:.5f}; datasheet_2C={u_b_t_acc:.5f}",
            "type_b_combined_uB": round(u_b_t_total, 5),
            "combined_u_c": round(u_c_t, 5),
            "coverage_k": K_COVERAGE,
            "expanded_U_95": round(U_t, 4),
        },
    ]
    return pd.DataFrame(rows)


def roc_pr_from_scores(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute exact threshold-sorted ROC (FPR, TPR) and step-wise PR (Recall, Precision)."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Group ties at distinct score thresholds
    distinct_idx = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct_idx].astype(float)
    fps = (1 + distinct_idx - tps).astype(float)

    pos = float(np.sum(y_true == 1))
    neg = float(np.sum(y_true == 0))
    tprs = tps / pos if pos > 0 else np.zeros_like(tps)
    fprs = fps / neg if neg > 0 else np.zeros_like(fps)
    precisions = tps / (tps + fps)
    recalls = tprs

    r_fpr = np.r_[0.0, fprs, 1.0]
    r_tpr = np.r_[0.0, tprs, 1.0]
    auc_roc = float(np.trapz(r_tpr, r_fpr))

    p_rec = np.r_[0.0, recalls]
    p_pre = np.r_[1.0, precisions]
    # Exact Average Precision (AP = sum (R_n - R_{n-1}) * P_n) matching scikit-learn
    auc_pr = float(np.sum(np.diff(p_rec) * precisions))
    return r_fpr, r_tpr, p_rec, p_pre, auc_roc, auc_pr


def compute_roc_and_sensitivity(dfs: List[pd.DataFrame]) -> Dict[str, object]:
    """Pool N=5 runs and run threshold sensitivity + ROC/PR on 3 continuous fault channels."""
    # Extract scores matched to firmware residual definitions across all 5 runs
    y_jam_list, s_jam_list = [], []
    y_gas_list, s_gas_list = [], []
    y_bias_list, s_bias_list = [], []

    for df in dfs:
        t_s = df["host_t_s"].to_numpy(dtype=float)
        gt = df["gt_fault_mask"].to_numpy(dtype=int)
        dist = df["dist_cm"].to_numpy(dtype=float)
        d_exp = df["d_exp_cm"].to_numpy(dtype=float)
        cmd = df["servo_cmd"].to_numpy(dtype=float)
        rs_r0 = df["rs_r0"].to_numpy(dtype=float)
        temp = df["temp_c"].to_numpy(dtype=float)

        # 1. Ultrasonic jam residual |d - d_exp| (masked to 0 during active servo slew grace)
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
        y_jam_list.append(((gt & 8) != 0).astype(int))
        s_jam_list.append(s_jam)

        # 2. MQ-135 gas drift score: anomaly when r_g < threshold <=> -r_g >= -threshold
        y_gas_list.append(((gt & 4) != 0).astype(int))
        s_gas_list.append(-rs_r0)

        # 3. DHT11 bias residual |T - T_EMA| updated at 0.5 Hz cadence with slope-bounded EMA
        s_bias = np.zeros(len(df), dtype=float)
        ema = float(temp[0])
        slope = 0.0
        last_upd_t = -10.0
        cur_resid = 0.0
        for k in range(len(df)):
            if (t_s[k] - last_upd_t) >= 2.0 or k == 0:
                last_upd_t = t_s[k]
                cur_resid = abs(temp[k] - ema)
                if cur_resid <= 5.0:
                    prev_e = ema
                    ema = 0.70 * ema + 0.30 * temp[k]
                    d_e = max(-0.30, min(0.30, ema - prev_e))
                    slope = 0.80 * slope + 0.20 * d_e
                else:
                    ema += slope
                    slope *= 0.90
            s_bias[k] = cur_resid
        y_bias_list.append(((gt & 1) != 0).astype(int))
        s_bias_list.append(s_bias)

    y_jam = np.concatenate(y_jam_list)
    s_jam = np.concatenate(s_jam_list)
    y_gas = np.concatenate(y_gas_list)
    s_gas = np.concatenate(s_gas_list)
    y_bias = np.concatenate(y_bias_list)
    s_bias = np.concatenate(s_bias_list)

    roc_j = roc_pr_from_scores(y_jam, s_jam)
    roc_g = roc_pr_from_scores(y_gas, s_gas)
    roc_b = roc_pr_from_scores(y_bias, s_bias)

    # Deployed threshold operating points
    def pt_at(y: np.ndarray, s: np.ndarray, th: float) -> Dict[str, float]:
        pred = s >= th
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum((~pred) & (y == 1)))
        tn = float(np.sum((~pred) & (y == 0)))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        return {"tpr": round(tpr, 4), "fpr": round(fpr, 4), "precision": round(prec, 4)}

    pt_jam = pt_at(y_jam, s_jam, 1.20)
    pt_gas = pt_at(y_gas, s_gas, -0.65)
    pt_bias = pt_at(y_bias, s_bias, 5.00)

    # Requested sweep bands for F1/TPR/FPR sensitivity curves
    sweep_jam = np.linspace(0.2, 3.0, 60)
    sweep_gas = np.linspace(0.20, 0.95, 60)
    sweep_bias = np.linspace(1.0, 9.0, 60)

    def f1_curve(y: np.ndarray, s: np.ndarray, ths: np.ndarray) -> np.ndarray:
        out = []
        for th in ths:
            p = s >= th
            tp = float(np.sum(p & (y == 1)))
            fp = float(np.sum(p & (y == 0)))
            fn = float(np.sum((~p) & (y == 1)))
            out.append((2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        return np.array(out)

    # 300 DPI Figure: ROC (left), PR (middle), Threshold F1 Sensitivity (right)
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=300)

    # Panel 1: ROC
    axes[0].plot(roc_j[0], roc_j[1], "b-", lw=1.6, label=f"HC-SR04 Jam (AUC={roc_j[4]:.4f})")
    axes[0].plot(roc_g[0], roc_g[1], "g--", lw=1.6, label=f"MQ-135 Gas (AUC={roc_g[4]:.4f})")
    axes[0].plot(roc_b[0], roc_b[1], "r-.", lw=1.6, label=f"DHT11 Bias (AUC={roc_b[4]:.4f})")
    axes[0].plot(pt_jam["fpr"], pt_jam["tpr"], "bo", ms=6)
    axes[0].plot(pt_gas["fpr"], pt_gas["tpr"], "gs", ms=6)
    axes[0].plot(pt_bias["fpr"], pt_bias["tpr"], "r^", ms=6)
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR)")
    axes[0].set_title("(a) ROC Curves (N=5 Pooled)")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=7.5)

    # Panel 2: Precision-Recall
    axes[1].plot(roc_j[2], roc_j[3], "b-", lw=1.6, label=f"HC-SR04 Jam (AP={roc_j[5]:.4f})")
    axes[1].plot(roc_g[2], roc_g[3], "g--", lw=1.6, label=f"MQ-135 Gas (AP={roc_g[5]:.4f})")
    axes[1].plot(roc_b[2], roc_b[3], "r-.", lw=1.6, label=f"DHT11 Bias (AP={roc_b[5]:.4f})")
    axes[1].plot(pt_jam["tpr"], pt_jam["precision"], "bo", ms=6)
    axes[1].plot(pt_gas["tpr"], pt_gas["precision"], "gs", ms=6)
    axes[1].plot(pt_bias["tpr"], pt_bias["precision"], "r^", ms=6)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision-Recall Curves")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.5)

    # Panel 3: Normalized Threshold Sensitivity (F1 vs Normalized Threshold)
    f1_j = f1_curve(y_jam, s_jam, sweep_jam)
    f1_g = f1_curve(y_gas, s_gas, -sweep_gas)
    f1_b = f1_curve(y_bias, s_bias, sweep_bias)
    u_x = np.linspace(0.0, 1.0, 60)
    axes[2].plot(u_x, f1_j, "b-", lw=1.5, label=r"$\delta_{jam} \in [0.2,3.0]$ cm (1.20)")
    axes[2].plot(u_x, f1_g, "g--", lw=1.5, label=r"$r_{g,th} \in [0.20,0.95]$ (0.65)")
    axes[2].plot(u_x, f1_b, "r-.", lw=1.5, label=r"$\Delta T_{th} \in [1.0,9.0]$ C (5.0)")
    axes[2].axvline((1.20 - 0.2) / 2.8, color="b", ls=":", lw=1.0)
    axes[2].axvline((0.65 - 0.20) / 0.75, color="g", ls=":", lw=1.0)
    axes[2].axvline((5.0 - 1.0) / 8.0, color="r", ls=":", lw=1.0)
    axes[2].set_xlabel("Normalized Threshold Sweep [0..1]")
    axes[2].set_ylabel("Sample-Level F1-Score")
    axes[2].set_title("(c) Threshold Sensitivity (F1)")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(True, alpha=0.35)
    axes[2].legend(loc="lower center", fontsize=7.0)

    fig.tight_layout()
    fig_path = FIG_DIR / "fig_q1_roc_sensitivity.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "pooled_samples": int(len(y_jam)),
        "channels": {
            "hcsr04_servo_jam": {
                "deployed_threshold_cm": 1.20,
                "auc_roc": round(roc_j[4], 4),
                "auc_pr": round(roc_j[5], 4),
                "deployed_point": pt_jam,
            },
            "mq135_gas_drift": {
                "deployed_threshold_rs_r0": 0.65,
                "auc_roc": round(roc_g[4], 4),
                "auc_pr": round(roc_g[5], 4),
                "deployed_point": pt_gas,
            },
            "dht11_temp_bias": {
                "deployed_threshold_C": 5.0,
                "auc_roc": round(roc_b[4], 4),
                "auc_pr": round(roc_b[5], 4),
                "deployed_point": pt_bias,
            },
        },
        "figure_path": str(fig_path),
    }
    return summary


def compute_cht_dimensionless() -> pd.DataFrame:
    """Compute Nu, Eu, R_th, and thermal-hydraulic Pareto index eta_th from OpenFOAM CHT CSV."""
    cht_csv = ROOT_DIR / "02_cad_ansys" / "simscale_openfoam" / "simscale_thermal_results.csv"
    df = pd.read_csv(cht_csv)

    q_dyn = 0.5 * RHO_AIR_KG_M3 * (V_IN_M_S ** 2)
    delta_t_0 = float(df.loc[df["flap_angle_deg"] == 0, "T_max_lru_C"].iloc[0]) - T_INF_C
    dp_90 = float(df.loc[df["flap_angle_deg"] == 90, "pressure_drop_Pa"].iloc[0])

    out_rows: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        ang = int(row["flap_angle_deg"])
        tmax = float(row["T_max_lru_C"])
        dp = float(row["pressure_drop_Pa"])
        h_eff = float(row["h_eff_W_m2K"])
        delta_t = tmax - T_INF_C
        r_th = delta_t / Q_LRU_W
        nu = (h_eff * D_H_M) / K_AIR_W_MK
        if ang == 0:
            eu = float("nan")
            eta_th = float("nan")
        else:
            eu = dp / q_dyn
            eta_th = (delta_t_0 / delta_t) / ((dp / dp_90) ** (1.0 / 3.0))

        out_rows.append({
            "flap_angle_deg": ang,
            "T_max_lru_C": tmax,
            "delta_T_lru_K": round(delta_t, 2),
            "R_th_K_W": round(r_th, 4),
            "pressure_drop_Pa": dp,
            "h_eff_W_m2K": h_eff,
            "Nu_dh": round(nu, 2),
            "Eu": round(eu, 4) if not math.isnan(eu) else float("nan"),
            "eta_th_pareto": round(eta_th, 4) if not math.isnan(eta_th) else float("nan"),
            "mesh_cells": int(row["mesh_cells"]),
        })

    out_df = pd.DataFrame(out_rows)
    out_csv = Q1_DIR / "q1_cht_dimensionless.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    # 300 DPI Figure: Pareto Front (delta_T vs delta_P) + Dimensionless Nu/Eu/eta_th
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), dpi=300)

    # Panel A: Thermal-Hydraulic Pareto Front
    forced = out_df[out_df["flap_angle_deg"] > 0]
    axes[0].plot(out_df["pressure_drop_Pa"], out_df["delta_T_lru_K"], "k--", lw=1.0, alpha=0.6)
    sc = axes[0].scatter(
        out_df["pressure_drop_Pa"],
        out_df["delta_T_lru_K"],
        c=[0, 30, 60, 90],
        cmap="viridis",
        s=90,
        edgecolors="black",
        zorder=4,
    )
    offsets = {0: (0.28, -0.35), 30: (0.20, 0.85), 60: (-0.10, -0.95), 90: (0.20, 0.65)}
    aligns = {0: "left", 30: "right", 60: "center", 90: "left"}
    for _, r in out_df.iterrows():
        ang = int(r["flap_angle_deg"])
        dx, dy = offsets[ang]
        lbl = f"{ang}° ({r['delta_T_lru_K']:.2f} K, {r['pressure_drop_Pa']:.2f} Pa)"
        axes[0].annotate(lbl, (r["pressure_drop_Pa"] + dx, r["delta_T_lru_K"] + dy), fontsize=8, ha=aligns[ang])
    axes[0].set_xlabel(r"Compartment Pressure Drop $\Delta P$ (Pa)")
    axes[0].set_ylabel(r"LRU Temperature Rise $\Delta T_{\max}$ (K)")
    axes[0].set_title("(a) OpenFOAM CHT Thermal-Hydraulic Pareto Front")
    axes[0].set_xlim(-0.5, 8.2)
    axes[0].set_ylim(8.4, 19.5)
    axes[0].grid(True, alpha=0.35)

    # Panel B: Nu, Eu, and eta_th vs Flap Angle (Forced Convection 30, 60, 90 deg)
    x = np.arange(len(forced))
    w = 0.28
    b1 = axes[1].bar(x - w / 2, forced["Nu_dh"], width=w, color="steelblue", edgecolor="black", label=r"Nusselt $\mathrm{Nu}$ (-)")
    ax2 = axes[1].twinx()
    b2 = ax2.bar(x + w / 2, forced["Eu"], width=w, color="darkorange", edgecolor="black", label=r"Euler $\mathrm{Eu}$ (-)")
    l3 = ax2.plot(x, forced["eta_th_pareto"], "go-", lw=1.8, ms=7, label=r"Pareto Index $\eta_{th}$")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{int(a)}°" for a in forced["flap_angle_deg"]])
    axes[1].set_xlabel("Intake Flap Angle (deg)")
    axes[1].set_ylabel(r"Nusselt Number $\mathrm{Nu}$ (-)")
    ax2.set_ylabel(r"Euler Number $\mathrm{Eu}$ & $\eta_{th}$ (-)")
    axes[1].set_ylim(0, 460)
    ax2.set_ylim(0, 6.2)
    axes[1].set_title(r"(b) Dimensionless $\mathrm{Nu}$, $\mathrm{Eu}$, and $\eta_{th}$")
    axes[1].grid(True, axis="y", alpha=0.35)

    handles = [b1, b2, l3[0]]
    labels = [h.get_label() for h in handles]
    axes[1].legend(handles, labels, loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    fig_path = FIG_DIR / "fig_q1_pareto_dimensionless.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_df


def plot_wcet_repeatability(dfs: List[pd.DataFrame], summary_csv: Path) -> None:
    """Plot 300 DPI N=5 loop_us WCET boxplot + per-run repeatability metrics."""
    sum_df = pd.read_csv(summary_csv).set_index("metric")
    loop_arrays = [df["loop_us"].to_numpy(dtype=float) / 1000.0 for df in dfs]  # ms

    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=300)

    # Panel A: Per-run loop_us (ms) boxplot + p99/max markers
    bp = axes[0].boxplot(
        loop_arrays,
        positions=np.arange(1, len(dfs) + 1),
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor="#cfe2f3", color="black"),
        medianprops=dict(color="navy", lw=1.5),
    )
    p99s = [float(np.percentile(arr, 99)) for arr in loop_arrays]
    maxs = [float(np.max(arr)) for arr in loop_arrays]
    axes[0].plot(np.arange(1, 6), p99s, "r^--", ms=6, lw=1.1, label="p99 (ms)")
    axes[0].plot(np.arange(1, 6), maxs, "ks-", ms=5, lw=1.1, label="Max WCET (ms)")
    axes[0].axhline(100.0, color="gray", ls=":", lw=1.0, label="10 Hz Period (100 ms)")
    axes[0].set_xticks(np.arange(1, 6))
    axes[0].set_xticklabels([f"Run {i}" for i in range(1, 6)])
    axes[0].set_ylabel("Control/FDIR Cycle Time (ms)")
    axes[0].set_title(r"(a) N=5 ATmega328P (8 MHz) Cycle Timing")
    axes[0].set_ylim(0, 32)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=7.8)

    # Panel B: Per-run F1, dist_rmse, and Steady FAR repeatability
    run_cols = ["run_1", "run_2", "run_3", "run_4", "run_5"]
    x = np.arange(1, 6)
    f1s = sum_df.loc["f1_score", run_cols].to_numpy(dtype=float)
    dists = sum_df.loc["dist_rmse_cm", run_cols].to_numpy(dtype=float)
    fars = sum_df.loc["steady_far_pct", run_cols].to_numpy(dtype=float)

    l1 = axes[1].plot(x, f1s, "bo-", lw=1.5, ms=6, label="F1-Score (-)")
    l2 = axes[1].plot(x, dists, "gs--", lw=1.5, ms=6, label="Ultrasonic RMSE (cm)")
    ax2 = axes[1].twinx()
    l3 = ax2.plot(x, fars, "r^:", lw=1.5, ms=6, label="Steady FAR (%)")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Run {i}" for i in range(1, 6)])
    axes[1].set_ylabel("F1-Score / Distance RMSE (cm)")
    ax2.set_ylabel("Steady-State FAR (%)")
    axes[1].set_ylim(0.0, 1.12)
    ax2.set_ylim(-0.5, 5.0)
    axes[1].set_title("(b) N=5 Repeatability Stability")
    axes[1].grid(True, alpha=0.35)
    handles = l1 + l2 + l3
    axes[1].legend(
        handles,
        [h.get_label() for h in handles],
        loc="center",
        bbox_to_anchor=(0.50, 0.65),
        fontsize=7.8,
        framealpha=0.95,
    )

    fig.tight_layout()
    fig_path = FIG_DIR / "fig_q1_wcet_repeatability.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs_dir = Q1_DIR / "hil_runs"
    run_files = [runs_dir / f"hil_run_{i}.csv" for i in range(1, 6)]
    for p in run_files:
        if not p.exists():
            raise FileNotFoundError(f"Missing live HIL run file: {p}")

    dfs = [pd.read_csv(p) for p in run_files]
    print(f"Loaded {len(dfs)} live HIL runs (total rows = {sum(len(d) for d in dfs)}).")

    gum_df = compute_gum_budget(dfs)
    gum_csv = Q1_DIR / "q1_gum_uncertainty.csv"
    gum_df.to_csv(gum_csv, index=False, encoding="utf-8")
    print("\n=== GUM (JCGM 100:2008) UNCERTAINTY BUDGET ===")
    print(gum_df[["channel", "type_a_std_uA", "type_b_combined_uB", "combined_u_c", "expanded_U_95"]].to_string(index=False))

    roc_summary = compute_roc_and_sensitivity(dfs)
    (Q1_DIR / "q1_roc_pr_summary.json").write_text(json.dumps(roc_summary, indent=2), encoding="utf-8")
    print("\n=== ROC / PR SENSITIVITY SUMMARY ===")
    print(json.dumps(roc_summary["channels"], indent=2))

    cht_df = compute_cht_dimensionless()
    print("\n=== OPENFOAM CHT DIMENSIONLESS & PARETO TABLE ===")
    print(cht_df.to_string(index=False))

    summary_csv = Q1_DIR / "q1_repeatability_summary.csv"
    plot_wcet_repeatability(dfs, summary_csv)
    print(f"\nSaved all Q1 CSVs, JSONs, and 300 DPI figures in {Q1_DIR} and {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
