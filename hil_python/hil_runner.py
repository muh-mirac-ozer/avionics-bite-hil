#!/usr/bin/env python3
"""
Real-Time PySerial 38400-baud HIL Logger & Fault Injector.
Auto-detects Arduino Uno / CH340 COM port, executes the 180 s fault-injection
schedule synchronized with sil_fdir_simulation.m, logs raw CSV telemetry,
and emits ground-truth schedule metadata (hil_schedule_gt.json).
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import serial
import serial.tools.list_ports

EXPECTED_HEADER = (
    "t_ms,temp_c,hum_pct,mq_adc,rs_r0,dist_cm,d_exp_cm,pir,servo_cmd,servo_en,fault_mask,loop_us"
)

# Synchronized with 03_matlab_sil/sil_fdir_simulation.m (180 s test profile)
DEFAULT_SCHEDULE: List[Tuple[float, str, int]] = [
    (0.0,   "CMD:CAL_R0",        0),
    (0.5,   "CMD:ANGLE=30",      0),
    (10.0,  "CMD:ANGLE=60",      0),
    (30.0,  "CMD:INJ=TEMP_BIAS", 1),
    (60.0,  "CMD:INJ=NONE",      0),
    (60.2,  "CMD:ANGLE=45",      0),
    (80.0,  "CMD:INJ=TEMP_STUCK",2),
    (110.0, "CMD:INJ=NONE",      0),
    (110.2, "CMD:ANGLE=60",      0),
    (130.0, "CMD:INJ=GAS_DRIFT", 4),
    (155.0, "CMD:INJ=NONE",      0),
    (155.2, "CMD:ANGLE=30",      0),
    (160.0, "CMD:INJ=SERVO_JAM", 8),
]


def detect_arduino_port() -> Optional[str]:
    """Auto-detect Arduino Uno or CH340 USB-UART COM port."""
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        return None
    keywords = ("arduino", "ch340", "usb-serial", "usb serial", "uno", "wch")
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''} {p.hwid}".lower()
        if any(k in desc for k in keywords):
            return p.device
    return ports[0].device


def gt_mask_at_time(t_s: float) -> int:
    if 30.0 <= t_s < 60.0:
        return 1
    if 80.0 <= t_s < 110.0:
        return 2
    if 130.0 <= t_s < 155.0:
        return 4
    if t_s >= 160.0:
        return 8
    return 0


def run_hil(
    port: Optional[str],
    baud: int,
    duration_s: float,
    out_csv: Path,
    dry_run: bool,
    preheat_s: float = 0.0,
) -> int:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    gt_path = out_csv.with_name(out_csv.stem + "_gt.json")

    gt_payload = {
        "generated_at": datetime.now().isoformat(),
        "preheat_s": preheat_s,
        "duration_s": duration_s,
        "baud": baud,
        "schedule": [
            {"t_s": t_s, "command": cmd, "gt_fault_mask": mask}
            for t_s, cmd, mask in DEFAULT_SCHEDULE
            if t_s <= duration_s
        ],
    }

    if dry_run:
        gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
        print(f"[DRY-RUN] Validated schedule ({len(gt_payload['schedule'])} events, preheat_s={preheat_s}) -> {gt_path}")
        print("[DRY-RUN] Detected serial ports:", [p.device for p in serial.tools.list_ports.comports()])
        return 0

    chosen_port = port or detect_arduino_port()
    if not chosen_port:
        print("ERROR: No serial COM port detected. Connect Arduino Uno or pass --port COMx.", file=sys.stderr)
        return 1

    print(f"Connecting to {chosen_port} at {baud} baud...")
    ser = serial.Serial(chosen_port, baudrate=baud, timeout=0.5)
    time.sleep(2.2)  # Allow ATmega328P auto-reset on DTR
    ser.reset_input_buffer()

    if preheat_s > 0.0:
        print(f"MQ-135 preheat hold: waiting {preheat_s:.0f} s before clean-air CMD:CAL_R0...")
        t_pre = time.monotonic()
        last_print = -30.0
        while (time.monotonic() - t_pre) < preheat_s:
            el = time.monotonic() - t_pre
            if el - last_print >= 30.0:
                print(f"  [PREHEAT {el:5.0f}/{preheat_s:.0f}s]")
                last_print = el
            ser.readline()
    else:
        print("NOTE: Ensure MQ-135 sensor has completed >= 180 s preheat (or pass --preheat-s 180).")

    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")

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
                print(f"[{elapsed:6.2f}s] TX -> {cmd}")
                next_ev_idx += 1

            raw = ser.readline().decode("ascii", errors="replace").strip()
            if not raw or raw.startswith("t_ms,"):
                continue
            parts = raw.split(",")
            if len(parts) != 12:
                continue
            writer.writerow(parts + [f"{elapsed:.3f}", str(gt_mask_at_time(elapsed))])
            rows_written += 1

    ser.write(b"CMD:INJ=NONE\n")
    ser.close()
    print(f"HIL run finished: {rows_written} telemetry rows saved to {out_csv}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time PySerial HIL runner for avionics-bite-hil")
    parser.add_argument("--port", default=None, help="Serial COM port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=38400, help="Baud rate (default: 38400)")
    parser.add_argument("--duration", type=float, default=180.0, help="Test duration in seconds")
    parser.add_argument("--preheat-s", type=float, default=0.0, help="MQ-135 preheat wait in seconds before CMD:CAL_R0 (recommended: 180)")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "hil_telemetry_raw.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate schedule and list COM ports without opening hardware")
    args = parser.parse_args()
    return run_hil(args.port, args.baud, args.duration, Path(args.out), args.dry_run, args.preheat_s)


if __name__ == "__main__":
    raise SystemExit(main())
