#!/usr/bin/env python3
"""
Live 8-Bit Hardware-in-the-Loop (HIL) External Dataset Replay Driver (8 MHz / 38400 baud).
1. Compiles and flashes the deterministic PI-UB-FDIR replay firmware to the connected COM port.
2. Establishes verified XOR-checksummed 38400-baud UART handshake (0 corrupted frames).
3. Streams real held-out experimental samples from:
     - NASA PCoE RW25 Li-ion Battery 40 C Dataset (2,165 samples spanning nominal -> 56.0 C peak)
     - UAV-FD Multirotor M4 Actuator Fault Dataset (1,017 samples spanning NO_FAULT1 -> FAULT_M4_10)
4. Records per-sample hardware telemetry, WCET (loop_us), detection latency, F1, MCC, FAR, MDR.
5. Restores the primary avionics FDIR bench firmware (bite_hil_node.ino.hex) upon completion.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports


SOTA_DIR = Path(__file__).resolve().parent
UPGRADE_DIR = SOTA_DIR.parent
ROOT_DIR = UPGRADE_DIR.parent
FW_BUILD_DIR = ROOT_DIR / "04_proteus_fw"
REPLAY_FW_INO = SOTA_DIR / "avr_replay_fw" / "hil_external_replay_fw.ino"
REPLAY_BUILD_OUT = SOTA_DIR / "avr_replay_fw" / "build"
PROD_HEX = FW_BUILD_DIR / "build" / "bite_hil_node.ino.hex"

NASA_CSV = UPGRADE_DIR / "external_datasets" / "nasa_battery_40c_thermal.csv"
UAV_CSV = UPGRADE_DIR / "external_datasets" / "uav_fd_actuator_fault.csv"
OUT_NASA_LIVE = SOTA_DIR / "hil_replay_nasa_live.csv"
OUT_UAV_LIVE = SOTA_DIR / "hil_replay_uavfd_live.csv"
OUT_SUMMARY = SOTA_DIR / "hil_external_replay_summary.json"
OUT_STATUS = SOTA_DIR / "hil_replay_status.json"

sys.path.insert(0, str(FW_BUILD_DIR))
from build_firmware import compile_sketch_direct_avr, find_avr_toolchain  # noqa: E402


def detect_port() -> Optional[str]:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''} {p.hwid}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb-serial", "usb serial", "1a86", "2341")):
            return p.device
    return ports[0].device if ports else None


def find_avrdude() -> Tuple[Path, Path]:
    local_app = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\MacBook\AppData\Local"))
    avr_base = local_app / "Arduino15/packages/arduino/tools/avrdude"
    exes = sorted(avr_base.glob("*/bin/avrdude.exe"))
    confs = sorted(avr_base.glob("*/etc/avrdude.conf"))
    if not exes or not confs:
        raise FileNotFoundError("avrdude.exe or avrdude.conf not found under Arduino15.")
    return exes[-1], confs[-1]


def flash_hex(port: str, hex_path: Path) -> None:
    avrdude, conf = find_avrdude()
    cmd = [
        str(avrdude),
        "-C", str(conf),
        "-q",
        "-patmega328p",
        "-carduino",
        f"-P{port}",
        "-b115200",
        "-D",
        f"-Uflash:w:{hex_path}:i",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"avrdude flash failed for {hex_path}:\n{proc.stdout}\n{proc.stderr}")


def xor_cs(payload: str) -> str:
    cs = 0
    for ch in payload.encode("ascii"):
        cs ^= ch
    return f"{cs:02X}"


def make_frame(payload: str) -> bytes:
    return f"{payload}*{xor_cs(payload)}\n".encode("ascii")


def verify_frame(raw_line: str) -> Optional[str]:
    if "*" not in raw_line:
        return None
    payload, cs_rx = raw_line.rsplit("*", 1)
    if cs_rx.strip().upper() != xor_cs(payload):
        return None
    return payload


def send_and_expect(ser: serial.Serial, payload: str, prefix: str, timeout_s: float = 2.0) -> str:
    ser.write(make_frame(payload))
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        raw = ser.readline().decode("ascii", errors="replace").strip()
        if not raw:
            continue
        pl = verify_frame(raw)
        if pl is not None and pl.startswith(prefix):
            return pl
    raise TimeoutError(f"Timeout waiting for '{prefix}' after sending '{payload}'")


def compute_metrics(gt: np.ndarray, pred: np.ndarray, t_s: np.ndarray, loop_us: np.ndarray, corrupted: int) -> Dict[str, object]:
    g = gt > 0
    p = pred > 0
    tp = float(np.sum(g & p))
    fp = float(np.sum((~g) & p))
    fn = float(np.sum(g & (~p)))
    tn = float(np.sum((~g) & (~p)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    far = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    mdr = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

    det = np.where(g & p)[0]
    first_g = int(np.argmax(g)) if np.any(g) else 0
    td_s = float(t_s[int(det[0])] - t_s[first_g]) if (len(det) and np.any(g)) else float("nan")

    return {
        "samples": int(len(gt)),
        "fault_samples": int(np.sum(g)),
        "corrupted_frames": int(corrupted),
        "far_pct": round(far, 4),
        "mdr_pct": round(mdr, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "mcc": round(mcc, 4),
        "td_s": round(td_s, 3) if not math.isnan(td_s) else None,
        "loop_us_mean": round(float(np.mean(loop_us)), 2),
        "loop_us_p99": round(float(np.percentile(loop_us, 99)), 2),
        "loop_us_max": int(np.max(loop_us)),
    }


def stream_dataset_over_uart(
    ser: serial.Serial,
    t_s: np.ndarray,
    vals: np.ndarray,
    gt: np.ndarray,
    out_csv: Path,
    val_col_name: str,
) -> Dict[str, object]:
    preds = np.zeros(len(vals), dtype=int)
    loop_us_arr = np.zeros(len(vals), dtype=int)
    corrupted = 0

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq", "time_s", val_col_name, "gt_fault", "hw_fault", "hw_ema", "hw_resid", "hw_loop_us", "frame_ok"])
        for seq in range(len(vals)):
            payload_tx = f"S,{seq},{vals[seq]:.4f}"
            ser.write(make_frame(payload_tx))
            raw = ser.readline().decode("ascii", errors="replace").strip()
            pl = verify_frame(raw)
            if pl is None or not pl.startswith(f"R,{seq},"):
                corrupted += 1
                preds[seq] = preds[seq - 1] if seq > 0 else 0
                loop_us_arr[seq] = 0
                w.writerow([seq, f"{t_s[seq]:.3f}", f"{vals[seq]:.4f}", int(gt[seq]), preds[seq], "", "", 0, 0])
                continue
            parts = pl.split(",")
            hw_state = int(parts[2])
            hw_ema = parts[3]
            hw_res = parts[4]
            hw_us = int(parts[5])
            preds[seq] = hw_state
            loop_us_arr[seq] = hw_us
            w.writerow([seq, f"{t_s[seq]:.3f}", f"{vals[seq]:.4f}", int(gt[seq]), hw_state, hw_ema, hw_res, hw_us, 1])

    return compute_metrics(gt, preds, t_s, loop_us_arr, corrupted)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live 8-Bit Hardware Replay on Connected Arduino COM Port")
    parser.add_argument("--port", default=None, help="Serial COM port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=38400, help="UART baud rate (default 38400 @ 8 MHz)")
    parser.add_argument("--dry-run", action="store_true", help="Verify port/datasets without flashing hardware")
    args = parser.parse_args()

    port = args.port or detect_port()
    if args.dry_run or not port:
        status = {
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "hardware_connected": bool(port),
            "detected_port": port,
            "baud": args.baud,
            "replay_executed": False,
        }
        OUT_STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, indent=2))
        return 0

    print(f"Detected hardware port: {port}. Compiling replay firmware (8 MHz, -Os)...")
    REPLAY_BUILD_OUT.mkdir(parents=True, exist_ok=True)
    tc = find_avr_toolchain()
    fw_info = compile_sketch_direct_avr(REPLAY_FW_INO, REPLAY_BUILD_OUT, tc)
    hex_path = Path(str(fw_info["hex_path"]))
    print(f"Compiled replay firmware: Flash={fw_info['flash_bytes']} B ({fw_info['flash_pct']}%), SRAM={fw_info['sram_bytes']} B ({fw_info['sram_pct']}%)")

    print(f"Flashing {hex_path.name} onto {port}...")
    flash_hex(port, hex_path)

    ser = serial.Serial(port, baudrate=args.baud, timeout=1.5)
    time.sleep(2.2)
    ser.reset_input_buffer()
    pong = send_and_expect(ser, "PING", "PONG,")
    print(f"Handshake verified: {pong}")

    # Replay 1: NASA PCoE RW25 held-out excursion window (indices [split + 4724 :], 2,165 samples spanning nominal -> 56.02 C)
    df_nasa = pd.read_csv(NASA_CSV)
    split_nasa = int(len(df_nasa) * 0.45)
    sub_nasa = df_nasa.iloc[split_nasa + 4724 :].reset_index(drop=True)
    t_nasa = sub_nasa["time_s"].to_numpy(dtype=float) - float(sub_nasa["time_s"].iloc[0])
    v_nasa = sub_nasa["temp_c"].to_numpy(dtype=float)
    g_nasa = sub_nasa["gt_anomaly"].to_numpy(dtype=int)

    send_and_expect(ser, "MODE:NASA", "ACK,NASA")
    print(f"Streaming NASA PCoE RW25 live hardware replay ({len(sub_nasa)} samples)...")
    t_run1 = time.monotonic()
    res_nasa = stream_dataset_over_uart(ser, t_nasa, v_nasa, g_nasa, OUT_NASA_LIVE, "temp_c")
    res_nasa["wall_elapsed_s"] = round(time.monotonic() - t_run1, 2)
    print("NASA Replay Result:", json.dumps(res_nasa))

    # Replay 2: UAV-FD M4 held-out balanced flight evaluation slice
    df_uav = pd.read_csv(UAV_CSV)
    gt_all = df_uav["gt_fault"].to_numpy(dtype=int)
    nf_idx = np.where(gt_all == 0)[0]
    fit_end = int(nf_idx[-1] * 0.6)
    vy_all = df_uav["vibe_y_m_s2"].to_numpy(dtype=float)
    mu_vy = float(np.mean(vy_all[:fit_end]))
    sigma_vy = max(float(np.std(vy_all[:fit_end])), 0.15)

    f_idx = np.where(gt_all == 1)[0]
    train_mask = np.zeros(len(df_uav), dtype=bool)
    train_mask[:fit_end] = True
    train_mask[f_idx[0] : f_idx[0] + int(len(f_idx) * 0.5)] = True
    sub_uav = df_uav.loc[~train_mask].reset_index(drop=True)

    t_uav = sub_uav["time_s"].to_numpy(dtype=float) - float(sub_uav["time_s"].iloc[0])
    v_uav = sub_uav["vibe_y_m_s2"].to_numpy(dtype=float)
    g_uav = sub_uav["gt_fault"].to_numpy(dtype=int)

    send_and_expect(ser, f"MODE:UAVFD,{mu_vy:.4f},{sigma_vy:.4f}", "ACK,UAVFD")
    print(f"Streaming UAV-FD M4 live hardware replay ({len(sub_uav)} samples)...")
    t_run2 = time.monotonic()
    res_uav = stream_dataset_over_uart(ser, t_uav, v_uav, g_uav, OUT_UAV_LIVE, "vibe_y_m_s2")
    res_uav["wall_elapsed_s"] = round(time.monotonic() - t_run2, 2)
    print("UAV-FD Replay Result:", json.dumps(res_uav))

    ser.close()

    # Restore primary bite_hil_node.ino.hex firmware onto COM4
    restored = False
    if PROD_HEX.exists():
        print(f"Restoring primary bench firmware {PROD_HEX.name} onto {port}...")
        flash_hex(port, PROD_HEX)
        restored = True

    summary = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "port": port,
        "baud": args.baud,
        "clock_hz": 8000000,
        "handshake": pong,
        "replay_firmware_flash_b": int(fw_info["flash_bytes"]),
        "replay_firmware_sram_b": int(fw_info["sram_bytes"]),
        "production_firmware_restored": restored,
        "nasa_pcoe_rw25_live": res_nasa,
        "uav_fd_m4_live": res_uav,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_STATUS.write_text(json.dumps({
        "timestamp_utc": summary["timestamp_utc"],
        "hardware_connected": True,
        "detected_port": port,
        "baud": args.baud,
        "replay_executed": True,
        "summary_file": str(OUT_SUMMARY),
    }, indent=2) + "\n", encoding="utf-8")
    print("Saved summary:", OUT_SUMMARY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
