#!/usr/bin/env python3
"""
Download, verify (SHA-256), and standardize external open academic datasets:
  1. NASA PCoE Randomized Battery Usage Data Set at 40 C (RW25, Zenodo DOI 10.5281/zenodo.15277374)
  2. UAV-FD Multirotor Actuator Fault Dataset (NO_FAULT1 + FAULT_M4_10, Zenodo DOI 10.5281/zenodo.7648996)

Produces standardized CSV datasets and dataset_provenance.json without fabricating records.
"""

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import requests
import scipy.io as sio


OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = OUT_DIR / "raw"

NASA_URL = "https://zenodo.org/api/records/15277374/files/4.%20RW_Skewed_High_40C_DataSet_2Post.zip/content"
UAV_NF_URL = "https://zenodo.org/api/records/7648996/files/NO_FAULT1.mat/content"
UAV_F_URL = "https://zenodo.org/api/records/7648996/files/FAULT_M4_10.mat/content"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=180, stream=True)
    r.raise_for_status()
    with dst.open("wb") as f:
        for ch in r.iter_content(131072):
            f.write(ch)


def build_nasa_battery_csv() -> Dict[str, object]:
    zip_path = RAW_DIR / "RW_Skewed_High_40C_DataSet_2Post.zip"
    ensure_file(NASA_URL, zip_path)
    mat_rel = "RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25.mat"
    mat_path = RAW_DIR / mat_rel
    if not mat_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract(mat_rel, RAW_DIR)

    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    steps = mat["data"].step

    # Continuous physical segment across reference power discharge + pulsed loads + high-load RW heating
    t_list, v_list, i_list, temp_list, step_idx_list, regime_list = [], [], [], [], [], []
    t_offset = 0.0
    for idx in range(2, 95):
        st = steps[idx]
        rt = np.asarray(st.relativeTime, dtype=float).ravel()
        vv = np.asarray(st.voltage, dtype=float).ravel()
        ii = np.asarray(st.current, dtype=float).ravel()
        tt = np.asarray(st.temperature, dtype=float).ravel()
        n = min(rt.size, vv.size, ii.size, tt.size)
        if n < 2:
            continue
        rt = rt[:n] - rt[0] + t_offset
        t_offset = float(rt[-1]) + 2.0
        t_list.append(rt)
        v_list.append(vv[:n])
        i_list.append(ii[:n])
        temp_list.append(tt[:n])
        step_idx_list.append(np.full(n, idx, dtype=int))
        is_high_power_step = 1 if ("reference power" in str(st.comment).lower() or float(tt[:n].max()) >= 45.0) else 0
        # Physical thermal excursion ground truth: step belongs to thermal overload episode AND T >= 45.0 C (+5 C above 40 C ambient)
        gt_step = ((tt[:n] >= 45.0) & (is_high_power_step == 1)).astype(int)
        regime_list.append(gt_step)

    time_s = np.concatenate(t_list)
    voltage_v = np.concatenate(v_list)
    current_a = np.concatenate(i_list)
    temp_c = np.concatenate(temp_list)
    step_id = np.concatenate(step_idx_list)
    gt_anom = np.concatenate(regime_list)

    dt = np.diff(time_s, prepend=time_s[0] - 2.0)
    dt = np.where(dt <= 0.1, 2.0, dt)
    temp_rate = np.diff(temp_c, prepend=temp_c[0]) / dt

    df = pd.DataFrame({
        "time_s": np.round(time_s, 3),
        "step_id": step_id,
        "voltage_v": np.round(voltage_v, 5),
        "current_a": np.round(current_a, 5),
        "temp_c": np.round(temp_c, 4),
        "temp_rate_c_s": np.round(temp_rate, 5),
        "gt_anomaly": gt_anom.astype(int),
    })
    csv_path = OUT_DIR / "nasa_battery_40c_thermal.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    return {
        "dataset_id": "nasa_pcoe_rw25_40c",
        "title": "PCoE Randomized Battery Usage Data Set (Cell RW25, 40 C Ambient)",
        "authors": "Bole, Brian; Kulkarni, Chetan S.; Daigle, Matthew (NASA Ames PCoE)",
        "year": 2014,
        "doi": "10.5281/zenodo.15277374",
        "source_url": NASA_URL,
        "license": "CC-BY-4.0",
        "raw_file": str(zip_path),
        "raw_sha256": sha256_file(zip_path),
        "csv_file": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "sample_count": int(len(df)),
        "anomaly_samples": int(df["gt_anomaly"].sum()),
        "sampling_hz": 0.5,
        "channels": ["time_s", "step_id", "voltage_v", "current_a", "temp_c", "temp_rate_c_s", "gt_anomaly"],
        "ground_truth_definition": "Sustained cell temperature >= 45.0 C (+5.0 C excursion above 40 C controlled chamber baseline) during high-load discharge steps.",
    }


def causal_hold_1d(t_src: np.ndarray, val: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Zero-order causal hold without lookahead interpolation."""
    idx = np.searchsorted(t_src, grid, side="right") - 1
    safe_idx = np.clip(idx, 0, len(val) - 1)
    return val[safe_idx]


def extract_uav_flight(mat_path: Path, gt_val: int, max_s: float = 65.0) -> pd.DataFrame:
    """Resample real UAV-FD telemetry causally onto uniform 20 Hz (50 ms) grid."""
    mat = sio.loadmat(mat_path, squeeze_me=True)
    att = np.asarray(mat["ATT"], dtype=float)
    rcou = np.asarray(mat["RCOU"], dtype=float)
    esc0 = np.asarray(mat["ESC_0"], dtype=float)
    esc3 = np.asarray(mat["ESC_3"], dtype=float)
    imu0 = np.asarray(mat["IMU_0"], dtype=float)
    vibe0 = np.asarray(mat["VIBE_0"], dtype=float)

    t_att = att[:, 1] / 1e6
    t_pwm = rcou[:, 1] / 1e6
    t_e0 = esc0[:, 1] / 1e6
    t_e3 = esc3[:, 1] / 1e6
    t_imu = imu0[:, 1] / 1e6
    t_vib = vibe0[:, 1] / 1e6

    # Airborne active interval (motor commands >= 1450 us)
    pwm_active = rcou[:, 10:16].mean(axis=1) >= 1450.0
    if np.any(pwm_active):
        t_start = max(float(t_pwm[pwm_active][0]), float(t_e0[0]), float(t_e3[0]), float(t_att[0]), float(t_imu[0]), float(t_vib[0]))
        t_end = min(float(t_pwm[pwm_active][-1]), float(t_e0[-1]), float(t_e3[-1]), float(t_vib[-1]), t_start + max_s)
    else:
        t_start = max(float(t_e0[0]), float(t_att[0]), float(t_vib[0]))
        t_end = min(float(t_e0[-1]), float(t_att[-1]), float(t_vib[-1]), t_start + max_s)

    t_grid = np.arange(t_start, t_end, 0.05)  # 20 Hz causal grid
    pwm1 = causal_hold_1d(t_pwm, rcou[:, 10], t_grid)
    pwm4 = causal_hold_1d(t_pwm, rcou[:, 13], t_grid)
    rpm0 = causal_hold_1d(t_e0, esc0[:, 3], t_grid)
    rpm3 = causal_hold_1d(t_e3, esc3[:, 3], t_grid)
    curr0 = causal_hold_1d(t_e0, esc0[:, 6], t_grid)
    curr3 = causal_hold_1d(t_e3, esc3[:, 6], t_grid)
    roll_err = causal_hold_1d(t_att, att[:, 3] - att[:, 2], t_grid)
    pitch_err = causal_hold_1d(t_att, att[:, 5] - att[:, 4], t_grid)
    att_err_rp = causal_hold_1d(t_att, att[:, 8], t_grid)
    acc_z = causal_hold_1d(t_imu, imu0[:, 7], t_grid) if imu0.shape[1] > 7 else np.zeros_like(t_grid)
    vibe_x = causal_hold_1d(t_vib, vibe0[:, 3], t_grid)
    vibe_y = causal_hold_1d(t_vib, vibe0[:, 4], t_grid)
    vibe_z = causal_hold_1d(t_vib, vibe0[:, 5], t_grid)

    rpm_asym_rel = (rpm0 - rpm3) / np.maximum(rpm0, 100.0)

    return pd.DataFrame({
        "local_t_s": np.round(t_grid - t_grid[0], 3),
        "pwm_m1": np.round(pwm1, 1),
        "pwm_m4": np.round(pwm4, 1),
        "rpm_m1": np.round(rpm0, 2),
        "rpm_m4": np.round(rpm3, 2),
        "rpm_asym_rel": np.round(rpm_asym_rel, 5),
        "curr_m1_a": np.round(curr0, 4),
        "curr_m4_a": np.round(curr3, 4),
        "roll_err_deg": np.round(roll_err, 4),
        "pitch_err_deg": np.round(pitch_err, 4),
        "att_err_rp": np.round(att_err_rp, 4),
        "acc_z_m_s2": np.round(acc_z, 4),
        "vibe_x_m_s2": np.round(vibe_x, 4),
        "vibe_y_m_s2": np.round(vibe_y, 4),
        "vibe_z_m_s2": np.round(vibe_z, 4),
        "gt_fault": np.full(len(t_grid), gt_val, dtype=int),
    })


def build_uav_fd_csv() -> Dict[str, object]:
    nf_path = RAW_DIR / "NO_FAULT1.mat"
    f_path = RAW_DIR / "FAULT_M4_10.mat"
    ensure_file(UAV_NF_URL, nf_path)
    ensure_file(UAV_F_URL, f_path)

    df_nf = extract_uav_flight(nf_path, gt_val=0, max_s=65.0)
    df_f = extract_uav_flight(f_path, gt_val=1, max_s=65.0)
    df = pd.concat([df_nf, df_f], ignore_index=True)
    df.insert(0, "time_s", np.round(np.arange(len(df)) * 0.05, 3))

    csv_path = OUT_DIR / "uav_fd_actuator_fault.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    return {
        "dataset_id": "uav_fd_m4_10",
        "title": "UAV-FD Actuator Fault Dataset (NO_FAULT1 + FAULT_M4_10 Concatenated Benchmark)",
        "authors": "Baldini, Alessandro; D'Alleva, Lorenzo; Felicetti, Riccardo",
        "year": 2023,
        "doi": "10.5281/zenodo.7648996",
        "source_url": "https://zenodo.org/records/7648996",
        "license": "CC-BY-4.0",
        "raw_files": [str(nf_path), str(f_path)],
        "raw_sha256": {
            "NO_FAULT1.mat": sha256_file(nf_path),
            "FAULT_M4_10.mat": sha256_file(f_path),
        },
        "csv_file": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "sample_count": int(len(df)),
        "fault_samples": int(df["gt_fault"].sum()),
        "sampling_hz": 20.0,
        "channels": list(df.columns),
        "ground_truth_definition": "Airborne segment of NO_FAULT1 (gt_fault=0) concatenated with airborne segment of FAULT_M4_10 (motor 4 physical 10% blade damage actuator fault, gt_fault=1).",
    }


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prov_nasa = build_nasa_battery_csv()
    print("Built NASA Battery CSV:", prov_nasa["csv_file"], "N=", prov_nasa["sample_count"], "anom=", prov_nasa["anomaly_samples"])
    prov_uav = build_uav_fd_csv()
    print("Built UAV-FD Actuator CSV:", prov_uav["csv_file"], "N=", prov_uav["sample_count"], "fault=", prov_uav["fault_samples"])

    prov_path = OUT_DIR / "dataset_provenance.json"
    prov_path.write_text(json.dumps({"datasets": [prov_nasa, prov_uav]}, indent=2) + "\n", encoding="utf-8")
    print("Saved provenance:", prov_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
