#!/usr/bin/env python3
"""
60-Second Physical Perturbation HIL Test Runner (Zero CMD:INJ).
Guides operator in real time through physical hardware stimuli without software injection:
  - 0..15 s : Normal baseline operation (flap angle 30 -> 60 deg)
  - 15..30 s: Physical flap/horn blockage -> triggers real FAULT_SERVO_JAM + servo.detach()
  - 30..35 s: Release flap; host sends CMD:REARM
  - 35..45 s: Physical hand motion in front of HC-SR501 PIR -> triggers INT1 MAINT_INTERLOCK
  - 45..60 s: Physical alcohol/cologne vapor near MQ-135 -> triggers real r_g < 0.65 drift
Saves raw telemetry CSV and 300 DPI 4-channel figure.
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import serial
import serial.tools.list_ports

HEADER = "t_ms,temp_c,hum_pct,mq_adc,rs_r0,dist_cm,d_exp_cm,pir,servo_cmd,servo_en,fault_mask,loop_us"

STAGES: List[Tuple[float, str, Optional[str]]] = [
    (0.0,  "STAGE 1 (0-15s): Normal baseline — keep flap clear, PIR idle, clean air.", "CMD:ANGLE=30"),
    (5.0,  "Commanding flap to 60 deg (normal tracking).", "CMD:ANGLE=60"),
    (15.0, "STAGE 2 (15-30s): PHYSICALLY BLOCK the flap/servo horn now, commanding 30 deg!", "CMD:ANGLE=30"),
    (30.0, "STAGE 3 (30-35s): Release flap -> sending CMD:REARM.", "CMD:REARM"),
    (35.0, "STAGE 4 (35-45s): WAVE HAND in front of HC-SR501 PIR sensor now!", None),
    (45.0, "STAGE 5 (45-60s): Clear PIR & apply cologne/ethanol swab near MQ-135!", "CMD:REARM"),
]


def detect_port() -> Optional[str]:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''} {p.hwid}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb-serial", "usb serial", "1a86", "2341")):
            return p.device
    return ports[0].device if ports else None


def plot_physical_60s(csv_path: Path, fig_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    t = df["host_t_s"].to_numpy(dtype=float)

    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(4, 1, figsize=(7.4, 7.2), dpi=300, sharex=True)

    axes[0].plot(t, df["d_exp_cm"], "b-", lw=1.2, label="Expected d(theta)")
    axes[0].plot(t, df["dist_cm"], "r--", lw=1.1, label="HC-SR04 d_meas")
    axes[0].set_ylabel("Dist (cm)")
    axes[0].set_title("60 s Physical Perturbation HIL Test (Zero Software Injection)")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].step(t, df["pir"], "m-", where="post", lw=1.2, label="PIR D3")
    axes[1].step(t, df["servo_en"], "g--", where="post", lw=1.2, label="servo_en")
    axes[1].set_ylabel("State (0/1)")
    axes[1].set_ylim(-0.15, 1.25)
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t, df["rs_r0"], "k-", lw=1.2, label="MQ-135 Rs/R0")
    axes[2].axhline(0.65, color="r", ls="--", lw=1.0, label="Threshold 0.65")
    axes[2].set_ylabel("Rs/R0 (-)")
    axes[2].grid(True, alpha=0.4)
    axes[2].legend(loc="upper right", fontsize=8)

    axes[3].step(t, df["fault_mask"], "k-", where="post", lw=1.3, label="fault_mask")
    axes[3].set_ylabel("Bitmask")
    axes[3].set_xlabel("Elapsed Time (s)")
    axes[3].grid(True, alpha=0.4)
    axes[3].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="60 s Physical Perturbation HIL Runner (No CMD:INJ)")
    parser.add_argument("--port", default=None, help="Serial COM port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=38400, help="Baud rate")
    parser.add_argument("--duration", type=float, default=60.0, help="Duration in seconds")
    parser.add_argument("--out", default=str(base_dir / "hil_physical_60s.csv"), help="Output CSV path")
    parser.add_argument("--dry-run", action="store_true", help="Validate stage sequence and COM port without hardware run")
    args = parser.parse_args()

    out_csv = Path(args.out)
    fig_path = base_dir / "figures" / "fig_hil_physical_perturbation.png"

    if args.dry_run:
        print(f"[DRY-RUN] 60 s physical perturbation protocol ({len(STAGES)} steps) ready.")
        print("[DRY-RUN] Auto-detected COM port:", detect_port())
        return 0

    port = args.port or detect_port()
    if not port:
        print("ERROR: No serial COM port detected.", file=sys.stderr)
        return 1

    print(f"Connecting to {port} at {args.baud} baud for {args.duration:.0f} s physical perturbation test...")
    ser = serial.Serial(port, baudrate=args.baud, timeout=0.5)
    time.sleep(2.2)
    ser.reset_input_buffer()
    ser.write(b"CMD:CAL_R0\n")

    t0 = time.monotonic()
    idx = 0
    rows = 0
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER.split(",") + ["host_t_s"])
        while (elapsed := time.monotonic() - t0) <= args.duration:
            while idx < len(STAGES) and elapsed >= STAGES[idx][0]:
                _, msg, cmd = STAGES[idx]
                print(f"[{elapsed:5.1f}s] {msg}")
                if cmd:
                    ser.write((cmd + "\n").encode("ascii"))
                idx += 1
            raw = ser.readline().decode("ascii", errors="replace").strip()
            if not raw or raw.startswith("t_ms,"):
                continue
            parts = raw.split(",")
            if len(parts) != 12:
                continue
            w.writerow(parts + [f"{elapsed:.3f}"])
            rows += 1

    ser.close()
    print(f"Captured {rows} physical perturbation rows -> {out_csv}")
    plot_physical_60s(out_csv, fig_path)
    print(f"Saved figure -> {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
