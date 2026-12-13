#!/usr/bin/env python3
"""
N=5 Repeatability Live HIL Campaign Runner on COM4 (8 MHz / 38400 baud).
- Verifies bite_hil_node.ino.hex 12-column CSV stream on COM4
- Performs 1x 180 s MQ-135 preheat hold at startup
- Executes 5 independent 180 s fault-injection repeats (run_1..run_5)
  separated by CMD:INJ=NONE + CMD:REARM + CMD:ANGLE=30 + 5 s settle
- Computes mean, sample std (ddof=1), and 95% t-distribution CI (df=4)
  for 15 SIL-vs-HIL metrics plus 3-method FDIR ablation across N=5 runs.
"""

import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import serial

ROOT_DIR = Path(__file__).resolve().parent.parent
HIL_PY_DIR = ROOT_DIR / "05_hil_python"
if str(HIL_PY_DIR) not in sys.path:
    sys.path.insert(0, str(HIL_PY_DIR))

from analyze_hil_vs_sil import compute_detection_latencies  # noqa: E402
from hil_runner import DEFAULT_SCHEDULE, EXPECTED_HEADER, detect_arduino_port, gt_mask_at_time  # noqa: E402
from run_fdir_ablation import (  # noqa: E402
    compute_metrics as compute_ablation_metrics,
    run_method_a_static,
    run_method_b_naive_ema,
)

T_CRIT_95_DF4 = 2.7764451051977987  # Student-t two-sided 95% CI, df = n - 1 = 4


def verify_stream(ser: serial.Serial, timeout_s: float = 4.0) -> None:
    """Confirm at least 3 valid 12-column telemetry rows arrive from bite_hil_node."""
    valid = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        raw = ser.readline().decode("ascii", errors="replace").strip()
        if not raw or raw.startswith("t_ms,"):
            continue
        if len(raw.split(",")) == 12:
            valid += 1
            if valid >= 3:
                return
    raise RuntimeError(
        f"Expected 12-column CSV stream from bite_hil_node.ino.hex, captured only {valid} valid rows."
    )


def drain_and_settle(ser: serial.Serial, settle_s: float = 5.0, strict_gate: bool = True) -> Tuple[int, Optional[int], float]:
    """Reset MCU state cleanly between runs and verify fault_mask == 0 and healthy HC-SR04 timing."""
    ser.write(b"CMD:INJ=NONE\n")
    ser.write(b"CMD:REARM\n")
    ser.write(b"CMD:ANGLE=30\n")
    ser.flush()
    t0 = time.monotonic()
    last_mask: Optional[int] = None
    loop_vals: List[float] = []
    rows = 0
    while (time.monotonic() - t0) < settle_s:
        raw = ser.readline().decode("ascii", errors="replace").strip()
        if not raw or raw.startswith("t_ms,"):
            continue
        parts = raw.split(",")
        if len(parts) == 12:
            rows += 1
            try:
                last_mask = int(parts[10])
                loop_vals.append(float(parts[11]))
            except ValueError:
                pass
    med_loop = float(np.median(loop_vals)) if loop_vals else float("inf")
    if strict_gate and (last_mask != 0 or med_loop > 5000.0):
        raise RuntimeError(
            f"Pre-flight settle gate failed: rows={rows}, last_mask={last_mask}, median_loop_us={med_loop:.1f}"
        )
    return rows, last_mask, med_loop


def run_single_hil(
    ser: serial.Serial,
    out_csv: Path,
    duration_s: float = 180.0,
) -> int:
    """Execute one 180 s scheduled HIL test run on an already open serial connection."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    events = [ev for ev in DEFAULT_SCHEDULE if ev[0] <= duration_s]
    next_ev_idx = 0
    t0 = time.monotonic()
    rows_written = 0

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(EXPECTED_HEADER.split(",") + ["host_t_s", "gt_fault_mask"])

        while True:
            elapsed = time.monotonic() - t0
            if elapsed > duration_s:
                break

            while next_ev_idx < len(events) and elapsed >= events[next_ev_idx][0]:
                _, cmd, _ = events[next_ev_idx]
                ser.write((cmd + "\n").encode("ascii"))
                ser.flush()
                print(f"    [{elapsed:6.2f}s] TX -> {cmd}", flush=True)
                next_ev_idx += 1

            raw = ser.readline().decode("ascii", errors="replace").strip()
            if not raw or raw.startswith("t_ms,"):
                continue
            parts = raw.split(",")
            if len(parts) != 12:
                continue
            writer.writerow(parts + [f"{elapsed:.3f}", str(gt_mask_at_time(elapsed))])
            rows_written += 1

    return rows_written


def evaluate_run(run_idx: int, hil_csv: Path, sil_df: pd.DataFrame) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    """Compute all 15 repeatability metrics plus 3-method ablation rows for one HIL run."""
    df_hil = pd.read_csv(hil_csv)
    if len(df_hil) < 1500:
        raise RuntimeError(f"HIL run {run_idx} captured only {len(df_hil)} rows (< 1500 threshold).")

    t_sil = sil_df["t_ms"].to_numpy(dtype=float) / 1000.0
    t_hil = (
        df_hil["host_t_s"].to_numpy(dtype=float)
        if "host_t_s" in df_hil.columns
        else (df_hil["t_ms"].to_numpy(dtype=float) - float(df_hil["t_ms"].iloc[0])) / 1000.0
    )

    rmse: Dict[str, float] = {}
    for col in ("temp_c", "rs_r0", "dist_cm"):
        sil_interp = np.interp(t_hil, t_sil, sil_df[col].to_numpy(dtype=float))
        hil_vals = df_hil[col].to_numpy(dtype=float)
        rmse[col] = float(np.sqrt(np.mean((hil_vals - sil_interp) ** 2)))

    gt_masks = df_hil["gt_fault_mask"].to_numpy(dtype=int)
    pred_masks = df_hil["fault_mask"].to_numpy(dtype=int) & 0x0F

    lat = compute_detection_latencies(t_hil, gt_masks, pred_masks)
    loop_us = df_hil["loop_us"].to_numpy(dtype=float)

    pred_a = run_method_a_static(df_hil)
    pred_b = run_method_b_naive_ema(df_hil)
    pred_c = pred_masks

    ab_rows = [
        compute_ablation_metrics("Method A (Baseline-Static)", t_hil, gt_masks, pred_a),
        compute_ablation_metrics("Method B (Naive-EMA)", t_hil, gt_masks, pred_b),
        compute_ablation_metrics("Method C (Proposed-FDIR)", t_hil, gt_masks, pred_c),
    ]
    for r in ab_rows:
        r["run_id"] = run_idx

    mc = ab_rows[2]

    def _flt(val: object, scale: float = 1.0) -> float:
        if val is None or val == "MISSED":
            return float("nan")
        return float(val) * scale

    metrics = {
        "run_id": float(run_idx),
        "samples": float(len(df_hil)),
        "temp_rmse_C": round(rmse["temp_c"], 4),
        "rs_r0_rmse": round(rmse["rs_r0"], 4),
        "dist_rmse_cm": round(rmse["dist_cm"], 4),
        "steady_far_pct": float(mc["steady_state_far_pct"]),
        "raw_far_pct": float(mc["raw_far_pct"]),
        "mdr_pct": float(mc["mdr_pct"]),
        "f1_score": float(mc["f1_score"]),
        "td_bias_s": round(_flt(lat["TEMP_BIAS"]), 4),
        "td_stuck_s": round(_flt(lat["TEMP_STUCK"]), 4),
        "td_gas_s": round(_flt(lat["GAS_DRIFT"]), 4),
        "td_jam_ms": round(_flt(lat["SERVO_JAM"], 1000.0), 2),
        "wcet_mean_us": round(float(np.mean(loop_us)), 2),
        "wcet_p95_us": round(float(np.percentile(loop_us, 95)), 2),
        "wcet_p99_us": round(float(np.percentile(loop_us, 99)), 2),
        "wcet_max_us": round(float(np.max(loop_us)), 2),
    }
    return metrics, ab_rows


def main() -> int:
    q1_dir = Path(__file__).resolve().parent
    runs_dir = q1_dir / "hil_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sil_csv = ROOT_DIR / "03_matlab_sil" / "sil_baseline_output.csv"
    if not sil_csv.exists():
        raise FileNotFoundError(f"SIL baseline not found: {sil_csv}")
    sil_df = pd.read_csv(sil_csv)

    port = detect_arduino_port() or "COM4"
    baud = 38400
    preheat_s = 180.0
    n_runs = 5
    duration_s = 180.0

    print(f"=== N={n_runs} HIL Repeatability Campaign ({port} @ {baud} baud) ===", flush=True)
    ser = serial.Serial(port, baudrate=baud, timeout=0.5)
    time.sleep(2.2)
    ser.reset_input_buffer()
    verify_stream(ser)
    print(f"[OK] Verified live 12-column bite_hil_node.ino stream on {port}", flush=True)

    # Single 180 s MQ-135 heater preheat hold
    print(f"[PREHEAT] Starting 1x {preheat_s:.0f} s MQ-135 preheat hold...", flush=True)
    t_pre = time.monotonic()
    last_log = -30.0
    while (time.monotonic() - t_pre) < preheat_s:
        el = time.monotonic() - t_pre
        if el - last_log >= 30.0:
            print(f"  [PREHEAT {el:5.0f}/{preheat_s:.0f} s]", flush=True)
            last_log = el
        ser.readline()

    run_paths: List[Path] = []
    settle_logs: List[Dict[str, object]] = []
    for i in range(1, n_runs + 1):
        print(f"\n--- Preparing Run {i}/{n_runs} (5.0 s CMD:REARM + CMD:INJ=NONE + CMD:ANGLE=30 settle) ---", flush=True)
        settle_rows, settle_mask, settle_med_us = drain_and_settle(ser, settle_s=5.0, strict_gate=True)
        print(f"  [SETTLE PASS] rows={settle_rows}, last fault_mask={settle_mask}, median_loop_us={settle_med_us:.1f}", flush=True)
        settle_logs.append({
            "run_id": i,
            "settle_rows": settle_rows,
            "last_fault_mask": settle_mask,
            "median_loop_us": round(settle_med_us, 1),
        })

        out_csv = runs_dir / f"hil_run_{i}.csv"
        t_start = datetime.now().isoformat()
        n_rows = run_single_hil(ser, out_csv, duration_s=duration_s)
        print(f"  [RUN {i} DONE] {n_rows} rows -> {out_csv} (started {t_start})", flush=True)
        run_paths.append(out_csv)

    # Return MCU to clean neutral state before closing port
    drain_and_settle(ser, settle_s=1.0, strict_gate=False)
    ser.write(b"CMD:ANGLE=45\n")
    ser.flush()
    ser.close()
    print("\n[OK] Serial port closed cleanly in healthy idle state.", flush=True)

    # Aggregate 15 metrics & 3-method ablation across N=5
    per_run_metrics: List[Dict[str, float]] = []
    all_ablation: List[Dict[str, object]] = []
    for idx, p in enumerate(run_paths, start=1):
        m, ab = evaluate_run(idx, p, sil_df)
        per_run_metrics.append(m)
        all_ablation.extend(ab)

    metric_names = [
        "temp_rmse_C",
        "rs_r0_rmse",
        "dist_rmse_cm",
        "steady_far_pct",
        "raw_far_pct",
        "mdr_pct",
        "f1_score",
        "td_bias_s",
        "td_stuck_s",
        "td_gas_s",
        "td_jam_ms",
        "wcet_mean_us",
        "wcet_p95_us",
        "wcet_p99_us",
        "wcet_max_us",
    ]

    summary_rows: List[Dict[str, object]] = []
    for k in metric_names:
        vals = np.array([m[k] for m in per_run_metrics], dtype=float)
        valid = vals[~np.isnan(vals)]
        n_val = int(len(valid))
        mean_v = float(np.mean(valid)) if n_val > 0 else float("nan")
        std_v = float(np.std(valid, ddof=1)) if n_val > 1 else 0.0
        half_ci = T_CRIT_95_DF4 * std_v / math.sqrt(n_val) if n_val == 5 else (
            2.776445 * std_v / math.sqrt(n_val) if n_val > 1 else 0.0
        )
        summary_rows.append({
            "metric": k,
            "n_valid": n_val,
            "run_1": per_run_metrics[0][k],
            "run_2": per_run_metrics[1][k],
            "run_3": per_run_metrics[2][k],
            "run_4": per_run_metrics[3][k],
            "run_5": per_run_metrics[4][k],
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "ci95_halfwidth": round(half_ci, 4),
            "ci95_low": round(mean_v - half_ci, 4),
            "ci95_high": round(mean_v + half_ci, 4),
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = q1_dir / "q1_repeatability_summary.csv"
    sum_df.to_csv(sum_csv, index=False, encoding="utf-8")

    payload = {
        "generated_at": datetime.now().isoformat(),
        "port": port,
        "baud": baud,
        "mcu_clock_hz": 8000000,
        "preheat_s": preheat_s,
        "n_runs": n_runs,
        "t_critical_95_df4": T_CRIT_95_DF4,
        "settle_logs": settle_logs,
        "per_run_metrics": per_run_metrics,
        "summary": summary_rows,
    }
    sum_json = q1_dir / "q1_repeatability_summary.json"
    sum_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save N=5 3-method ablation summary
    ab_df = pd.DataFrame(all_ablation)
    ab_metrics = ["steady_state_far_pct", "raw_far_pct", "mdr_pct", "f1_score", "temp_bias_td_s", "servo_jam_td_ms"]
    ab_summary: List[Dict[str, object]] = []
    for method in ["Method A (Baseline-Static)", "Method B (Naive-EMA)", "Method C (Proposed-FDIR)"]:
        sub = ab_df[ab_df["method"] == method]
        row: Dict[str, object] = {"method": method, "n_runs": int(len(sub))}
        for mc_col in ab_metrics:
            arr = sub[mc_col].to_numpy(dtype=float)
            if mc_col in ("temp_bias_td_s", "servo_jam_td_ms"):
                arr = np.where(arr < 0, np.nan, arr)
            valid = arr[~np.isnan(arr)]
            if len(valid) > 0:
                row[f"{mc_col}_mean"] = round(float(np.mean(valid)), 4)
                row[f"{mc_col}_std"] = round(float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0, 4)
            else:
                row[f"{mc_col}_mean"] = float("nan")
                row[f"{mc_col}_std"] = float("nan")
        row["post_fault_latch_errors"] = int(np.sum(sub["post_fault_latch_error"] == "YES"))
        ab_summary.append(row)

    ab_csv = q1_dir / "q1_ablation_n5.csv"
    pd.DataFrame(ab_summary).to_csv(ab_csv, index=False, encoding="utf-8")

    print("\n=== N=5 REPEATABILITY SUMMARY ===")
    print(sum_df[["metric", "mean", "std", "ci95_low", "ci95_high"]].to_string(index=False))
    print("\n=== N=5 ABLATION SUMMARY ===")
    print(pd.DataFrame(ab_summary).to_string(index=False))
    print(f"\nWrote {sum_csv}, {sum_json}, and {ab_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
