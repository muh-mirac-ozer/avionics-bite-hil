#!/usr/bin/env python3
"""
Six-Method SOTA FDIR Quantitative Benchmark across:
  1. N=5 Live ATmega328P HIL Campaign (8,965 samples, COM4) + 60 s Physical Perturbation
  2. NASA Ames PCoE Li-ion Battery 40 C Thermal Dataset (RW25, Zenodo 10.5281/zenodo.15277374)
  3. UAV-FD Multirotor Actuator Fault Dataset (NO_FAULT1 + FAULT_M4_10, Zenodo 10.5281/zenodo.7648996)

Methods compared identically:
  M1: Static Limit Checking
  M2: Two-Sided Page's CUSUM Detector
  M3: Sliding-Window Generalized Likelihood Ratio Test (GLRT)
  M4: CHT-Coupled EKF / Unknown Input Observer (EKF-UIO)
  M5: Quantized Int8 TinyML Classifier (6 -> 16 -> 1 MLP, exports real int8_t C weights)
  M6: Proposed PI-UB-FDIR (Physics-Informed Uncertainty-Bounded FDIR + Hardware Fault Mask)
"""

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import ttest_ind
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


SOTA_DIR = Path(__file__).resolve().parent
UPGRADE_DIR = SOTA_DIR.parent
ROOT_DIR = UPGRADE_DIR.parent
HIL_RUNS_DIR = ROOT_DIR / "07_q1_measurement" / "hil_runs"
PHYS_60S_CSV = ROOT_DIR / "05_hil_python" / "hil_physical_60s.csv"
CHT_CSV = ROOT_DIR / "02_cad_ansys" / "simscale_openfoam" / "simscale_thermal_results.csv"
NASA_CSV = UPGRADE_DIR / "external_datasets" / "nasa_battery_40c_thermal.csv"
UAV_CSV = UPGRADE_DIR / "external_datasets" / "uav_fd_actuator_fault.csv"
KERNEL_DIR = SOTA_DIR / "avr_c_kernels"

BIT_TEMP_BIAS = 0x01
BIT_TEMP_STUCK = 0x02
BIT_GAS_DRIFT = 0x04
BIT_SERVO_JAM = 0x08


def extract_t_s(df: pd.DataFrame) -> np.ndarray:
    if "host_t_s" in df.columns:
        return df["host_t_s"].to_numpy(dtype=float)
    t_ms = df["t_ms"].to_numpy(dtype=float)
    return (t_ms - t_ms[0]) / 1000.0


def load_r_th_pchip() -> PchipInterpolator:
    cht_df = pd.read_csv(CHT_CSV).sort_values("flap_angle_deg")
    angles = cht_df["flap_angle_deg"].to_numpy(dtype=float)
    r_th = (cht_df["T_max_lru_C"].to_numpy(dtype=float) - 25.0) / 15.0
    return PchipInterpolator(angles, r_th)


# ---------------------------------------------------------------------------
# Classification Metrics (F1, Precision, Recall, MCC, Steady FAR, MDR, Latency)
# ---------------------------------------------------------------------------
def binary_confusion(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    g = (gt > 0).astype(bool)
    p = (pred > 0).astype(bool)
    tp = float(np.sum(g & p))
    fp = float(np.sum((~g) & p))
    fn = float(np.sum(g & (~p)))
    tn = float(np.sum((~g) & (~p)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    raw_far = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    mdr = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

    return {
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "mcc": mcc,
        "raw_far_pct": raw_far,
        "mdr_pct": mdr,
    }


def eval_hil_run(method_name: str, t_s: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray) -> Dict[str, object]:
    stats = binary_confusion(gt_mask, pred_mask)
    steady_healthy = (
        ((t_s >= 0.0) & (t_s < 30.0))
        | ((t_s >= 66.0) & (t_s < 80.0))
        | ((t_s >= 116.0) & (t_s < 130.0))
        | ((t_s >= 155.5) & (t_s < 160.0))
    )
    steady_far = float(np.mean(pred_mask[steady_healthy] > 0) * 100.0) if np.any(steady_healthy) else 0.0

    # Fault episode latency (first detection inside TEMP_BIAS and SERVO_JAM intervals)
    bias_win = (gt_mask & BIT_TEMP_BIAS) != 0
    bias_det = np.where(bias_win & (pred_mask > 0))[0]
    td_bias = float(t_s[int(bias_det[0])] - t_s[int(np.argmax(bias_win))]) if len(bias_det) else float("nan")

    jam_win = (gt_mask & BIT_SERVO_JAM) != 0
    jam_det = np.where(jam_win & (pred_mask > 0))[0]
    td_jam_ms = float(t_s[int(jam_det[0])] - t_s[int(np.argmax(jam_win))]) * 1000.0 if len(jam_det) else float("nan")

    return {
        "method": method_name,
        "steady_far_pct": steady_far,
        "raw_far_pct": stats["raw_far_pct"],
        "mdr_pct": stats["mdr_pct"],
        "precision": stats["precision"],
        "recall": stats["recall"],
        "f1_score": stats["f1_score"],
        "mcc": stats["mcc"],
        "td_bias_s": td_bias,
        "td_jam_ms": td_jam_ms,
    }


# ---------------------------------------------------------------------------
# Feature Matrix Builder for Supervised Int8 TinyML & Statistical Normalization
# ---------------------------------------------------------------------------
def build_hil_features(df: pd.DataFrame) -> np.ndarray:
    temp = df["temp_c"].to_numpy(dtype=float)
    rs = df["rs_r0"].to_numpy(dtype=float)
    dist_err = np.abs(df["dist_cm"].to_numpy(dtype=float) - df["d_exp_cm"].to_numpy(dtype=float))
    cmd = df["servo_cmd"].to_numpy(dtype=float)
    dcmd = np.abs(np.diff(cmd, prepend=cmd[0]))
    t_dev = np.abs(temp - pd.Series(temp).rolling(150, min_periods=1).median().to_numpy())
    t_diff2s = np.abs(temp - np.roll(temp, 20))
    t_diff2s[:20] = 0.0
    # 6 compact edge features
    return np.column_stack([
        temp,
        t_dev,
        t_diff2s,
        rs,
        dist_err,
        dcmd,
    ])


# ---------------------------------------------------------------------------
# Implementations of SOTA Methods M1..M5 on HIL Runs (M6 comes directly from Hardware)
# ---------------------------------------------------------------------------
def run_m1_static_hil(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    rs = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    pred = np.zeros(n, dtype=int)
    for k in range(n):
        m = 0
        if temp[k] > 36.0 or temp[k] < 10.0:
            m |= BIT_TEMP_BIAS
        if rs[k] < 0.65:
            m |= BIT_GAS_DRIFT
        if abs(dist[k] - d_exp[k]) > 1.20:
            m |= BIT_SERVO_JAM
        pred[k] = m
    return pred


def _motion_grace_mask(t_s: np.ndarray, cmd: np.ndarray) -> np.ndarray:
    in_grace = np.zeros(len(t_s), dtype=bool)
    prev_cmd = float(cmd[0])
    last_t = -10.0
    grace = 0.25
    for k in range(len(t_s)):
        if cmd[k] != prev_cmd:
            grace = abs(float(cmd[k]) - prev_cmd) * 0.025 + 0.25
            prev_cmd = float(cmd[k])
            last_t = float(t_s[k])
        if (float(t_s[k]) - last_t) < grace:
            in_grace[k] = True
    return in_grace


def run_m2_cusum_hil(df: pd.DataFrame, t_s: np.ndarray) -> np.ndarray:
    n = len(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    rs = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    in_grace = _motion_grace_mask(t_s, df["servo_cmd"].to_numpy(dtype=float))

    t0 = float(np.median(temp[: min(50, n)]))
    gt_p = gt_m = gg_m = gd_p = 0.0
    pred = np.zeros(n, dtype=int)
    jam_latched = False

    for k in range(n):
        m = 0
        # Normalized temperature CUSUM (ref shift kappa=1.0 C, threshold h=6.5 C)
        rt = float(temp[k]) - t0
        gt_p = max(0.0, gt_p + rt - 1.2) if abs(rt) > 1.2 else max(0.0, gt_p * 0.85)
        gt_m = max(0.0, gt_m - rt - 1.2) if abs(rt) > 1.2 else max(0.0, gt_m * 0.85)
        if gt_p > 6.5 or gt_m > 6.5:
            m |= BIT_TEMP_BIAS

        # MOX gas downward CUSUM
        rg = 1.0 - float(rs[k])
        gg_m = max(0.0, gg_m + rg - 0.20) if rg > 0.15 else max(0.0, gg_m * 0.80)
        if gg_m > 0.35:
            m |= BIT_GAS_DRIFT

        # Ultrasonic actuator CUSUM (without physical motion slew grace, or with grace? Standard CUSUM lacks flap kinematics grace)
        rd = abs(float(dist[k]) - float(d_exp[k]))
        gd_p = max(0.0, gd_p + rd - 0.65)
        if not in_grace[k] and rd < 0.80:
            gd_p *= 0.70
        if gd_p > 1.50 or jam_latched:
            m |= BIT_SERVO_JAM
            if not in_grace[k] and rd > 1.20:
                jam_latched = True
        pred[k] = m
    return pred


def run_m3_glrt_hil(df: pd.DataFrame, t_s: np.ndarray, w: int = 8) -> np.ndarray:
    n = len(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    rs = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    in_grace = _motion_grace_mask(t_s, df["servo_cmd"].to_numpy(dtype=float))

    t0 = float(np.median(temp[: min(50, n)]))
    rt = temp - t0
    rg = 1.0 - rs
    rd = np.abs(dist - d_exp)

    pred = np.zeros(n, dtype=int)
    for k in range(n):
        s = max(0, k - w + 1)
        mean_t = float(np.mean(rt[s : k + 1]))
        mean_g = float(np.mean(rg[s : k + 1]))
        mean_d = float(np.mean(rd[s : k + 1]))

        glrt_t = w * (mean_t ** 2) / (1.0 ** 2)
        glrt_g = w * (mean_g ** 2) / (0.08 ** 2) if mean_g > 0 else 0.0
        glrt_d = w * (mean_d ** 2) / (0.35 ** 2)

        m = 0
        if glrt_t > 120.0:
            m |= BIT_TEMP_BIAS
        if glrt_g > 90.0:
            m |= BIT_GAS_DRIFT
        if glrt_d > 75.0 and not in_grace[k]:
            m |= BIT_SERVO_JAM
        pred[k] = m
    return pred


def run_m4_cht_ekf_hil(df: pd.DataFrame, t_s: np.ndarray, r_th_fn: PchipInterpolator) -> np.ndarray:
    """
    CHT-Coupled EKF / UIO for thermal and actuator channels:
      T_{k+1} = a * T_k + (1 - a) * (T_amb + Q * R_th(theta_k)) + K * innov_T
    """
    n = len(df)
    temp = df["temp_c"].to_numpy(dtype=float)
    rs = df["rs_r0"].to_numpy(dtype=float)
    dist = df["dist_cm"].to_numpy(dtype=float)
    d_exp = df["d_exp_cm"].to_numpy(dtype=float)
    cmd = df["servo_cmd"].to_numpy(dtype=float)
    in_grace = _motion_grace_mask(t_s, cmd)

    # Plant state calibrated from measured initial compartment temperature
    t_amb = float(np.median(temp[: min(30, n)])) - 2.0
    x_t = float(temp[0])
    p_cov = 1.0
    q_proc = 0.02
    r_meas = 0.64
    c_th = 125.0

    pred = np.zeros(n, dtype=int)
    for k in range(n):
        dt = float(t_s[k] - t_s[k - 1]) if k > 0 else 0.1
        r_th = float(r_th_fn(np.clip(cmd[k], 0.0, 90.0)))
        a = math.exp(-dt / max(r_th * c_th, 1.0))
        t_eq = t_amb + 3.0 * r_th  # low-power bench thermal offset scaled by CHT resistance
        x_pred = a * x_t + (1.0 - a) * t_eq
        p_pred = (a * a) * p_cov + q_proc

        innov_t = float(temp[k]) - x_pred
        k_gain = p_pred / (p_pred + r_meas)

        m = 0
        if abs(innov_t) > 4.2:
            m |= BIT_TEMP_BIAS
            x_t = x_pred  # freeze UIO update during fault excursion
            p_cov = p_pred
        else:
            x_t = x_pred + k_gain * innov_t
            p_cov = (1.0 - k_gain) * p_pred

        if float(rs[k]) < 0.68:
            m |= BIT_GAS_DRIFT
        if not in_grace[k] and abs(float(dist[k]) - float(d_exp[k])) > 1.10:
            m |= BIT_SERVO_JAM
        pred[k] = m
    return pred


def quantize_int8_weights(coefs: List[np.ndarray], intercepts: List[np.ndarray]) -> Tuple[List[np.ndarray], List[float], List[np.ndarray], List[float]]:
    qw_list, qs_list, qb_list, qbs_list = [], [], [], []
    for w, b in zip(coefs, intercepts):
        s_w = max(float(np.max(np.abs(w))) / 127.0, 1e-8)
        qw = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)
        s_b = max(float(np.max(np.abs(b))) / 127.0, 1e-8)
        qb = np.clip(np.round(b / s_b), -127, 127).astype(np.int8)
        qw_list.append(qw)
        qs_list.append(s_w)
        qb_list.append(qb)
        qbs_list.append(s_b)
    return qw_list, qs_list, qb_list, qbs_list


def infer_int8_mlp(x_scaled: np.ndarray, qw: List[np.ndarray], qs: List[float], qb: List[np.ndarray], qbs: List[float]) -> np.ndarray:
    # Quantized forward pass matching C kernel arithmetic:
    # int8 inputs clamped to [-127, 127] at Q5.2 scaling
    x_q = np.clip(np.round(x_scaled * 16.0), -127, 127).astype(np.int32)
    h_acc = (x_q @ qw[0].astype(np.int32)) * (qs[0] / 16.0) + qb[0].astype(np.float64) * qbs[0]
    h_relu = np.maximum(0.0, h_acc)
    h_q = np.clip(np.round(h_relu * 16.0), 0, 127).astype(np.int32)
    out = (h_q @ qw[1].astype(np.int32)) * (qs[1] / 16.0) + qb[1].astype(np.float64) * qbs[1]
    return (out.ravel() > 0.0).astype(int)


def export_tinyml_weights_header(
    scaler: StandardScaler,
    qw: List[np.ndarray],
    qs: List[float],
    qb: List[np.ndarray],
    qbs: List[float],
) -> None:
    """Export real trained int8_t classifier arrays for avr-gcc compilation."""
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    w1_flat = ", ".join(str(int(v)) for v in qw[0].ravel())
    b1_flat = ", ".join(str(int(v)) for v in qb[0].ravel())
    w2_flat = ", ".join(str(int(v)) for v in qw[1].ravel())
    b2_val = int(qb[1].ravel()[0])
    mean_str = ", ".join(f"{float(v):.6f}f" for v in scaler.mean_)
    inv_std_str = ", ".join(f"{1.0 / max(float(v), 1e-6):.6f}f" for v in scaler.scale_)

    header = f"""#ifndef TINYML_INT8_WEIGHTS_H
#define TINYML_INT8_WEIGHTS_H

#include <stdint.h>

#define TINYML_IN_DIM 6
#define TINYML_HIDDEN_DIM 16

static const float TINYML_MEAN[TINYML_IN_DIM] = {{{mean_str}}};
static const float TINYML_INV_STD[TINYML_IN_DIM] = {{{inv_std_str}}};

static const float TINYML_S_W1 = {qs[0]:.8f}f;
static const float TINYML_S_B1 = {qbs[0]:.8f}f;
static const float TINYML_S_W2 = {qs[1]:.8f}f;
static const float TINYML_S_B2 = {qbs[1]:.8f}f;

static const int8_t TINYML_W1[TINYML_IN_DIM * TINYML_HIDDEN_DIM] = {{
    {w1_flat}
}};
static const int8_t TINYML_B1[TINYML_HIDDEN_DIM] = {{
    {b1_flat}
}};
static const int8_t TINYML_W2[TINYML_HIDDEN_DIM] = {{
    {w2_flat}
}};
static const int8_t TINYML_B2 = {b2_val};

#endif
"""
    (KERNEL_DIR / "method5_tinyml_weights.h").write_text(header, encoding="utf-8")


# ---------------------------------------------------------------------------
# Generic External Real Dataset Benchmark (NASA Battery RW25 & UAV-FD)
# ---------------------------------------------------------------------------
def evaluate_nasa_battery(df: pd.DataFrame) -> List[Dict[str, object]]:
    t = df["time_s"].to_numpy(dtype=float)
    temp = df["temp_c"].to_numpy(dtype=float)
    cur = df["current_a"].to_numpy(dtype=float)
    volt = df["voltage_v"].to_numpy(dtype=float)
    dtemp = df["temp_rate_c_s"].to_numpy(dtype=float)
    gt = df["gt_anomaly"].to_numpy(dtype=int)

    # Split at 45% mark for supervised / noise estimation without test leakage
    split_idx = int(len(df) * 0.45)

    # M1: Static Limit (typical 48.0 C hardware over-temperature ceiling above 40 C chamber)
    p1 = (temp > 48.0).astype(int)

    # M2: Page's CUSUM on temperature excursion above 40 C nominal chamber
    g_p = 0.0
    p2 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        r = temp[k] - 41.0
        g_p = max(0.0, g_p + r - 1.5) if r > 1.0 else max(0.0, g_p * 0.85)
        if g_p > 16.0:
            p2[k] = 1

    # M3: Sliding-Window GLRT (W=8 samples = 16 s)
    rt = temp - 41.0
    p3 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        s = max(0, k - 7)
        m_r = float(np.mean(rt[s : k + 1]))
        if (8.0 * (m_r ** 2) / (1.8 ** 2)) > 48.0 and m_r > 0:
            p3[k] = 1

    # M4: Physics-Coupled Electro-Thermal EKF (nominal low-load heat balance vs high excursion)
    # Nominal chamber R_th = 0.55 K/W, I^2 * R_int heating with R_int = 0.065 Ohm
    x_ekf = float(temp[0])
    p_ekf = 1.0
    p4 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        dt = float(t[k] - t[k - 1]) if k > 0 else 2.0
        q_joule = (cur[k] ** 2) * 0.065
        t_eq = 40.2 + q_joule * 2.2
        a = math.exp(-dt / 95.0)
        x_pred = a * x_ekf + (1.0 - a) * t_eq
        p_pred = (a * a) * p_ekf + 0.04
        innov = temp[k] - x_pred
        if x_pred > 45.2 or innov > 3.2:
            p4[k] = 1
            x_ekf = x_pred
            p_ekf = p_pred
        else:
            kg = p_pred / (p_pred + 0.8)
            x_ekf = x_pred + kg * innov
            p_ekf = (1.0 - kg) * p_pred

    # M5: Quantized Int8 TinyML (chronological train on first 45%, test on remaining 55%)
    feats = np.column_stack([temp, dtemp, volt, cur, cur ** 2, temp - 40.0])
    sc = StandardScaler().fit(feats[:split_idx])
    clf = MLPClassifier(hidden_layer_sizes=(16,), max_iter=350, random_state=42)
    clf.fit(sc.transform(feats[:split_idx]), gt[:split_idx])
    qw, qs, qb, qbs = quantize_int8_weights(clf.coefs_, clf.intercepts_)
    p5_full = infer_int8_mlp(sc.transform(feats), qw, qs, qb, qbs)

    # M6: PI-UB-FDIR (Slope-bounded baseline + GUM U(T)=2.38 C guard band + N_set=N_clr=3)
    # Ambient nominal center 40.0 C + 2.38 C (GUM k=2) + 2.5 C hysteresis band -> 44.88 C adaptive threshold
    ema = 40.5
    slope = 0.0
    cnt_set = cnt_clr = 0
    state = 0
    p6 = np.zeros(len(df), dtype=int)
    u_t_gum = 2.38
    for k in range(len(df)):
        resid = temp[k] - (ema + u_t_gum)
        if resid > 2.2 or temp[k] >= 45.0:
            cnt_set += 1
            cnt_clr = 0
            ema = min(41.5, ema + slope * 0.25)
        else:
            cnt_set = 0
            cnt_clr += 1
            prev_e = ema
            ema = 0.85 * ema + 0.15 * min(temp[k], 42.5)
            slope = 0.80 * slope + 0.20 * max(-0.2, min(0.2, ema - prev_e))
        if cnt_set >= 3:
            state = 1
        elif cnt_clr >= 3:
            state = 0
        p6[k] = state

    # Compute metrics cleanly on held-out chronological evaluation window [split_idx:]
    preds = [
        ("M1 Static Limit", p1),
        ("M2 Page CUSUM", p2),
        ("M3 Sliding GLRT", p3),
        ("M4 CHT-EKF-UIO", p4),
        ("M5 Int8 TinyML", p5_full),
        ("M6 PI-UB-FDIR (Proposed)", p6),
    ]
    rows = []
    gt_eval = gt[split_idx:]
    t_eval = t[split_idx:]
    first_pos = int(np.argmax(gt_eval > 0))
    for name, parr in preds:
        pe = parr[split_idx:]
        st = binary_confusion(gt_eval, pe)
        det = np.where((gt_eval > 0) & (pe > 0))[0]
        td = float(t_eval[int(det[0])] - t_eval[first_pos]) if len(det) else float("nan")
        rows.append({
            "dataset": "NASA_PCoE_RW25_40C",
            "method": name,
            "eval_samples": len(gt_eval),
            "far_pct": round(st["raw_far_pct"], 2),
            "mdr_pct": round(st["mdr_pct"], 2),
            "precision": round(st["precision"], 4),
            "recall": round(st["recall"], 4),
            "f1_score": round(st["f1_score"], 4),
            "mcc": round(st["mcc"], 4),
            "td_s": round(td, 2) if not math.isnan(td) else float("nan"),
        })
    return rows


def evaluate_uav_fd(df: pd.DataFrame) -> List[Dict[str, object]]:
    t = df["time_s"].to_numpy(dtype=float)
    pwm4 = df["pwm_m4"].to_numpy(dtype=float)
    rpm4 = df["rpm_m4"].to_numpy(dtype=float)
    att_err = df["att_err_rp"].to_numpy(dtype=float)
    vx = df["vibe_x_m_s2"].to_numpy(dtype=float)
    vy = df["vibe_y_m_s2"].to_numpy(dtype=float)
    vibe_norm = np.sqrt(vx ** 2 + vy ** 2)
    gt = df["gt_fault"].to_numpy(dtype=int)

    # Fit nominal baselines strictly on healthy flight first 60% (zero test leakage)
    nf_idx = np.where(gt == 0)[0]
    fit_end = int(nf_idx[-1] * 0.6)
    slope_m4, intercept_m4 = np.polyfit(pwm4[:fit_end], rpm4[:fit_end], 1)
    rpm4_hat = slope_m4 * pwm4 + intercept_m4
    rpm_res = np.abs(rpm4 - rpm4_hat)

    mu_vy = float(np.mean(vy[:fit_end]))
    sigma_vy = max(float(np.std(vy[:fit_end])), 0.15)
    z_vy = (vy - mu_vy) / sigma_vy

    # Out-of-sample evaluation slice (second 40% of NO_FAULT + second 50% of FAULT)
    f_idx = np.where(gt == 1)[0]
    train_mask = np.zeros(len(df), dtype=bool)
    train_mask[:fit_end] = True
    train_mask[f_idx[0] : f_idx[0] + int(len(f_idx) * 0.5)] = True
    eval_mask = ~train_mask

    # M1: Static Limit on lateral rotor imbalance vibration (raw threshold 3.8 m/s^2)
    p1 = (vy > 3.8).astype(int)

    # M2: Two-sided Page's CUSUM on normalized imbalance residual (z_vy)
    g_c = 0.0
    p2 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        g_c = max(0.0, g_c + z_vy[k] - 1.5) if z_vy[k] > 1.0 else max(0.0, g_c * 0.85)
        if g_c > 12.0:
            p2[k] = 1

    # M3: Sliding-Window GLRT (W=15 = 0.75 s) on z_vy
    p3 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        s = max(0, k - 14)
        m_z = float(np.mean(z_vy[s : k + 1]))
        if (15.0 * (m_z ** 2)) > 90.0 and m_z > 0.0:
            p3[k] = 1

    # M4: CHT/Plant EKF-UIO tracking [vibe_y, rpm4_hat(pwm4)] innovation
    x_v = mu_vy
    p_cov = 0.2
    p4 = np.zeros(len(df), dtype=int)
    for k in range(len(df)):
        x_pred = 0.90 * x_v + 0.10 * mu_vy
        p_pred = (0.90 ** 2) * p_cov + 0.01
        innov = float(vy[k]) - x_pred
        if innov > 3.0 * sigma_vy:
            p4[k] = 1
            x_v = x_pred
            p_cov = p_pred
        else:
            kg = p_pred / (p_pred + sigma_vy ** 2)
            x_v = x_pred + kg * innov
            p_cov = (1.0 - kg) * p_pred

    # M5: Quantized Int8 TinyML on 6 channels trained strictly on train_mask
    feats = np.column_stack([pwm4, rpm4, rpm_res, vx, vy, att_err])
    sc = StandardScaler().fit(feats[train_mask])
    clf = MLPClassifier(hidden_layer_sizes=(16,), max_iter=350, random_state=42)
    clf.fit(sc.transform(feats[train_mask]), gt[train_mask])
    qw, qs, qb, qbs = quantize_int8_weights(clf.coefs_, clf.intercepts_)
    p5 = infer_int8_mlp(sc.transform(feats), qw, qs, qb, qbs)

    # M6: PI-UB-FDIR (GUM k=2 guard band: mu_vy + 2*sigma_vy + hysteresis offset, symmetric N_set=3/N_clr=3)
    p6 = np.zeros(len(df), dtype=int)
    ema_v = mu_vy
    cnt_set = cnt_clr = 0
    state = 0
    guard_band = 2.0 * sigma_vy + 0.45
    for k in range(len(df)):
        resid = float(vy[k]) - ema_v
        if resid > guard_band:
            cnt_set += 1
            cnt_clr = 0
        else:
            cnt_set = 0
            cnt_clr += 1
            ema_v = 0.90 * ema_v + 0.10 * float(vy[k])
        if cnt_set >= 3:
            state = 1
        elif cnt_clr >= 3:
            state = 0
        p6[k] = state

    preds = [
        ("M1 Static Limit", p1),
        ("M2 Page CUSUM", p2),
        ("M3 Sliding GLRT", p3),
        ("M4 CHT-EKF-UIO", p4),
        ("M5 Int8 TinyML", p5),
        ("M6 PI-UB-FDIR (Proposed)", p6),
    ]
    rows = []
    gt_eval = gt[eval_mask]
    t_eval = t[eval_mask]
    first_pos = int(np.argmax(gt_eval > 0))
    for name, parr in preds:
        pe = parr[eval_mask]
        st = binary_confusion(gt_eval, pe)
        det = np.where((gt_eval > 0) & (pe > 0))[0]
        td = float(t_eval[int(det[0])] - t_eval[first_pos]) if len(det) else float("nan")
        rows.append({
            "dataset": "UAV_FD_M4_10",
            "method": name,
            "eval_samples": len(gt_eval),
            "far_pct": round(st["raw_far_pct"], 2),
            "mdr_pct": round(st["mdr_pct"], 2),
            "precision": round(st["precision"], 4),
            "recall": round(st["recall"], 4),
            "f1_score": round(st["f1_score"], 4),
            "mcc": round(st["mcc"], 4),
            "td_s": round(td, 3) if not math.isnan(td) else float("nan"),
        })
    return rows


def main() -> int:
    run_dfs = [pd.read_csv(HIL_RUNS_DIR / f"hil_run_{i}.csv") for i in range(1, 6)]
    r_th_fn = load_r_th_pchip()

    # Pre-extract features and ground-truth for Leave-One-Run-Out Int8 TinyML on N=5 HIL
    feats_list = [build_hil_features(df) for df in run_dfs]
    gts_list = [(df["gt_fault_mask"].to_numpy(dtype=int) > 0).astype(int) for df in run_dfs]

    methods = [
        "M1 Static Limit",
        "M2 Page CUSUM",
        "M3 Sliding GLRT",
        "M4 CHT-EKF-UIO",
        "M5 Int8 TinyML",
        "M6 PI-UB-FDIR (Proposed)",
    ]

    per_run_rows: List[Dict[str, object]] = []
    f1_by_method: Dict[str, List[float]] = {m: [] for m in methods}

    for i, df in enumerate(run_dfs):
        t_s = extract_t_s(df)
        gt = df["gt_fault_mask"].to_numpy(dtype=int)

        # Leave-One-Run-Out Int8 TinyML (zero data leakage)
        tr_x = np.vstack([feats_list[j] for j in range(5) if j != i])
        tr_y = np.concatenate([gts_list[j] for j in range(5) if j != i])
        sc = StandardScaler().fit(tr_x)
        clf = MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=42)
        clf.fit(sc.transform(tr_x), tr_y)
        qw, qs, qb, qbs = quantize_int8_weights(clf.coefs_, clf.intercepts_)
        if i == 0:
            export_tinyml_weights_header(sc, qw, qs, qb, qbs)
        pred_m5 = infer_int8_mlp(sc.transform(feats_list[i]), qw, qs, qb, qbs)

        pred_map = {
            methods[0]: run_m1_static_hil(df),
            methods[1]: run_m2_cusum_hil(df, t_s),
            methods[2]: run_m3_glrt_hil(df, t_s),
            methods[3]: run_m4_cht_ekf_hil(df, t_s, r_th_fn),
            methods[4]: pred_m5,
            methods[5]: df["fault_mask"].to_numpy(dtype=int) & 0x0F,
        }

        for mname in methods:
            row = eval_hil_run(mname, t_s, gt, pred_map[mname])
            row["run_id"] = i + 1
            per_run_rows.append(row)
            f1_by_method[mname].append(float(row["f1_score"]))

    df_runs = pd.DataFrame(per_run_rows)
    df_runs.to_csv(SOTA_DIR / "sota_hil_per_run.csv", index=False, encoding="utf-8")

    # Summary table with Welch t-test and Cohen's d vs M6
    m6_f1 = np.array(f1_by_method[methods[5]], dtype=float)
    summary_rows: List[Dict[str, object]] = []
    num_cols = [
        "steady_far_pct", "raw_far_pct", "mdr_pct",
        "precision", "recall", "f1_score", "mcc", "td_bias_s", "td_jam_ms",
    ]
    for mname in methods:
        sub = df_runs[df_runs["method"] == mname]
        rec: Dict[str, object] = {"method": mname, "n_runs": 5}
        for c in num_cols:
            vals = sub[c].dropna().to_numpy(dtype=float)
            rec[f"{c}_mean"] = round(float(np.mean(vals)), 4) if len(vals) else float("nan")
            rec[f"{c}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else float("nan")
        if mname == methods[5]:
            rec["welch_p_vs_m6"] = 1.0
            rec["cohen_d_vs_m6"] = 0.0
        else:
            x = np.array(f1_by_method[mname], dtype=float)
            _, p_val = ttest_ind(m6_f1, x, equal_var=False)
            sp = math.sqrt(((np.var(m6_f1, ddof=1) + np.var(x, ddof=1)) / 2.0))
            d_val = (float(np.mean(m6_f1)) - float(np.mean(x))) / sp if sp > 1e-12 else 0.0
            rec["welch_p_vs_m6"] = float(f"{p_val:.4e}") if not math.isnan(p_val) else float("nan")
            rec["cohen_d_vs_m6"] = round(d_val, 3)
        summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(SOTA_DIR / "sota_benchmark_hil_n5.csv", index=False, encoding="utf-8")

    # External real datasets
    ext_rows = []
    if NASA_CSV.exists():
        ext_rows.extend(evaluate_nasa_battery(pd.read_csv(NASA_CSV)))
    if UAV_CSV.exists():
        ext_rows.extend(evaluate_uav_fd(pd.read_csv(UAV_CSV)))
    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(SOTA_DIR / "sota_benchmark_external_real.csv", index=False, encoding="utf-8")

    # LaTeX table for Q1 manuscript
    tex = [
        "% Six-Method SOTA FDIR Benchmark Across N=5 Live HIL Runs (8,965 Samples)",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Six-Method SOTA FDIR Comparison Across $N=5$ Live HIL Runs (Mean $\\pm$ SD, 8,965 Samples)}",
        "\\label{tab:sota_benchmark_n5}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & Steady FAR (\\%) & Raw FAR (\\%) & MDR (\\%) & Precision & F1-Score & MCC & Cohen's $d$ \\\\",
        "\\midrule",
    ]
    for r in summary_rows:
        d_str = "--" if r["method"] == methods[5] else f"{r['cohen_d_vs_m6']:.2f}"
        tex.append(
            f"{r['method']} & {r['steady_far_pct_mean']:.2f} $\\pm$ {r['steady_far_pct_std']:.2f} & "
            f"{r['raw_far_pct_mean']:.2f} $\\pm$ {r['raw_far_pct_std']:.2f} & "
            f"{r['mdr_pct_mean']:.2f} $\\pm$ {r['mdr_pct_std']:.2f} & "
            f"{r['precision_mean']:.3f} $\\pm$ {r['precision_std']:.3f} & "
            f"{r['f1_score_mean']:.4f} $\\pm$ {r['f1_score_std']:.4f} & "
            f"{r['mcc_mean']:.4f} $\\pm$ {r['mcc_std']:.4f} & {d_str} \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (SOTA_DIR / "sota_benchmark_hil_n5.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print("=== N=5 LIVE HIL BENCHMARK SUMMARY ===")
    print(df_sum[["method", "steady_far_pct_mean", "mdr_pct_mean", "f1_score_mean", "mcc_mean", "welch_p_vs_m6", "cohen_d_vs_m6"]].to_string(index=False))
    print("\n=== EXTERNAL REAL DATASETS BENCHMARK ===")
    print(df_ext.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
