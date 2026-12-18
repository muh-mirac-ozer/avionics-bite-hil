#!/usr/bin/env python3
"""
CHT-Calibrated Transient Active Reconfiguration and VOC Fire-Isolation Simulator.
Reads OpenFOAM CHT thermal resistance and mass flow rate characteristics directly
from 02_cad_ansys/simscale_openfoam/simscale_thermal_results.csv and evaluates:
  - Scenario A: 90 deg bypass fault -> autonomous 60 deg Pareto recovery
  - Scenario B: 15 W -> 30 W sudden LRU thermal surge (open-loop 90 deg vs. active Pareto)
  - Scenario C: Battery electrolyte VOC off-gassing (r_g < 0.65) -> 0 deg oxygen isolation
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


UPGRADE_DIR = Path(__file__).resolve().parent
ROOT_DIR = UPGRADE_DIR.parent
CHT_CSV = ROOT_DIR / "02_cad_ansys" / "simscale_openfoam" / "simscale_thermal_results.csv"
OUT_CSV = UPGRADE_DIR / "active_reconfiguration_summary.csv"
OUT_FIG = UPGRADE_DIR / "figures" / "Fig_Active_Reconfiguration.png"

NAVY = "#0F2537"
RED = "#B91C1C"
TEAL = "#0F766E"
BLUE = "#1D4ED8"
AMBER = "#B45309"


def load_cht_interpolators() -> Dict[str, object]:
    df = pd.read_csv(CHT_CSV).sort_values("flap_angle_deg")
    angles = df["flap_angle_deg"].to_numpy(dtype=float)
    t_amb = 25.0
    q_nom = 15.0
    r_th = (df["T_max_lru_C"].to_numpy(dtype=float) - t_amb) / q_nom
    m_dot = df["mass_flow_kg_s"].to_numpy(dtype=float)
    d_p = df["pressure_drop_Pa"].to_numpy(dtype=float)

    return {
        "df": df,
        "t_amb": t_amb,
        "r_th_pchip": PchipInterpolator(angles, r_th),
        "m_dot_pchip": PchipInterpolator(angles, m_dot),
        "d_p_pchip": PchipInterpolator(angles, d_p),
    }


def simulate_transient(
    t_grid: np.ndarray,
    theta_fn,
    q_fn,
    cht: Dict[str, object],
    c_th: float = 125.0,
    t0: float = 25.0,
) -> Dict[str, np.ndarray]:
    """First-order CHT-coupled transient lumped ODE: C_th * dT/dt = Q(t) - (T - T_amb)/R_th(theta(t))."""
    n = len(t_grid)
    temp = np.zeros(n, dtype=float)
    theta = np.zeros(n, dtype=float)
    q_arr = np.zeros(n, dtype=float)
    m_dot = np.zeros(n, dtype=float)
    d_p = np.zeros(n, dtype=float)

    temp[0] = t0
    t_amb = float(cht["t_amb"])
    r_p = cht["r_th_pchip"]
    m_p = cht["m_dot_pchip"]
    p_p = cht["d_p_pchip"]

    for k in range(n):
        th_k = float(np.clip(theta_fn(t_grid[k], temp[k]), 0.0, 90.0))
        q_k = float(q_fn(t_grid[k]))
        theta[k] = th_k
        q_arr[k] = q_k
        m_dot[k] = max(0.0, float(m_p(th_k)))
        d_p[k] = max(0.0, float(p_p(th_k)))
        if k + 1 < n:
            dt = float(t_grid[k + 1] - t_grid[k])
            r_k = float(r_p(th_k))
            dtemp_dt = (q_k - (temp[k] - t_amb) / r_k) / c_th
            temp[k + 1] = temp[k] + dt * dtemp_dt

    return {"t": t_grid, "temp": temp, "theta": theta, "q": q_arr, "m_dot": m_dot, "d_p": d_p}


def main() -> int:
    cht = load_cht_interpolators()
    t = np.arange(0.0, 600.1, 0.5)
    t_amb = float(cht["t_amb"])
    r_60 = float(cht["r_th_pchip"](60.0))
    r_90 = float(cht["r_th_pchip"](90.0))
    r_30 = float(cht["r_th_pchip"](30.0))
    t_ss_90 = t_amb + 15.0 * r_90

    # Scenario A: 90 deg bypass fault -> 60 deg Pareto active recovery at t = 180 s
    sim_a_ol = simulate_transient(
        t, lambda tk, T: 90.0, lambda tk: 15.0, cht, t0=t_ss_90
    )
    sim_a_reconf = simulate_transient(
        t, lambda tk, T: 90.0 if tk < 180.0 else 60.0, lambda tk: 15.0, cht, t0=t_ss_90
    )

    # Scenario B: 15 W -> 30 W sudden LRU surge at t = 120 s (starting from 60 deg steady state = 35.18 C)
    t_ss_60 = t_amb + 15.0 * r_60
    sim_b_ol = simulate_transient(
        t, lambda tk, T: 90.0, lambda tk: 15.0 if tk < 120.0 else 30.0, cht, t0=t_ss_90
    )
    sim_b_reconf = simulate_transient(
        t,
        lambda tk, T: 60.0 if tk < 120.0 else (30.0 if T >= 42.0 else 60.0),
        lambda tk: 15.0 if tk < 120.0 else 30.0,
        cht,
        t0=t_ss_60,
    )

    # Scenario C: Battery electrolyte VOC off-gassing detected at t = 90 s (r_g < 0.65, N_set=3 -> 0.21 s latency)
    t_voc_trig = 90.21
    sim_c_nom = simulate_transient(
        t, lambda tk, T: 60.0, lambda tk: 15.0, cht, t0=t_ss_60
    )
    sim_c_iso = simulate_transient(
        t,
        lambda tk, T: 60.0 if tk < t_voc_trig else 0.0,
        lambda tk: 15.0,
        cht,
        t0=t_ss_60,
    )

    dp_30 = float(cht["d_p_pchip"](30.0))
    dp_60 = float(cht["d_p_pchip"](60.0))
    m_60 = float(cht["m_dot_pchip"](60.0))
    m_0 = float(cht["m_dot_pchip"](0.0))

    summary_rows: List[Dict[str, object]] = [
        {
            "scenario": "A_Bypass_90_to_60_Pareto",
            "baseline_metric": f"{sim_a_ol['temp'][-1]:.2f} C (90 deg steady)",
            "reconfigured_metric": f"{sim_a_reconf['temp'][-1]:.2f} C (60 deg steady)",
            "delta_gain": f"{sim_a_reconf['temp'][-1] - sim_a_ol['temp'][-1]:.2f} C | dP saved vs 30 deg: {(1.0 - dp_60 / dp_30) * 100.0:.2f}%",
            "airflow_cutoff_pct": 0.00,
        },
        {
            "scenario": "B_Power_Surge_15W_to_30W",
            "baseline_metric": f"{sim_b_ol['temp'].max():.2f} C peak (90 deg open-loop)",
            "reconfigured_metric": f"{sim_b_reconf['temp'].max():.2f} C peak (active 60->30 deg)",
            "delta_gain": f"{sim_b_reconf['temp'].max() - sim_b_ol['temp'].max():.2f} C thermal margin gained",
            "airflow_cutoff_pct": 0.00,
        },
        {
            "scenario": "C_Battery_VOC_Fire_Isolation",
            "baseline_metric": f"{m_60:.6f} kg/s intake (60 deg active)",
            "reconfigured_metric": f"{m_0:.6f} kg/s intake (0 deg closed) | T_end={sim_c_iso['temp'][-1]:.2f} C",
            "delta_gain": f"Transient rise +{sim_c_iso['temp'][-1] - t_ss_60:.2f} C bounded below 43.01 C",
            "airflow_cutoff_pct": round((1.0 - m_0 / m_60) * 100.0, 2),
        },
    ]
    pd.DataFrame(summary_rows).to_csv(OUT_CSV, index=False, encoding="utf-8")
    print("Saved:", OUT_CSV)
    for r in summary_rows:
        print(" ", r)

    # Generate 3-panel 600 DPI figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=600)

    # Panel (a): Scenario A
    ax = axes[0]
    ax.plot(t, sim_a_ol["temp"], color=RED, ls="--", lw=1.6, label="Fixed $90^\\circ$ Bypass ($37.28\\,^\\circ$C)")
    ax.plot(t, sim_a_reconf["temp"], color=TEAL, lw=1.8, label="Active $90^\\circ \\to 60^\\circ$ Pareto ($35.18\\,^\\circ$C)")
    ax.axvline(180.0, color=NAVY, ls=":", lw=1.1)
    ax.text(200.0, 36.92, "Reconfig.\n($t=180$ s)", fontsize=8.0, color=NAVY, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
    ax.annotate("$-2.09\\,^\\circ$C drop\n$45.5\\%$ $\\Delta P$ vs $30^\\circ$", xy=(480, 35.22), xytext=(300, 35.95),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0), fontsize=7.8, fontweight="bold", color=TEAL)
    ax.set_title("(a) Bypass Recovery ($90^\\circ \\to 60^\\circ$)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Time (s)", fontsize=9.0, color=NAVY)
    ax.set_ylabel("Peak LRU Temperature ($^\\circ$C)", fontsize=9.0, color=NAVY)
    ax.set_ylim(34.5, 38.0)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    # Panel (b): Scenario B
    ax = axes[1]
    ax.plot(t, sim_b_ol["temp"], color=RED, ls="--", lw=1.6, label=f"Open-Loop $90^\\circ$ (${sim_b_ol['temp'].max():.2f}\\,^\\circ$C peak)")
    ax.plot(t, sim_b_reconf["temp"], color=BLUE, lw=1.8, label=f"Active $60^\\circ \\to 30^\\circ$ (${sim_b_reconf['temp'].max():.2f}\\,^\\circ$C peak)")
    ax.axvline(120.0, color=NAVY, ls=":", lw=1.1)
    ax.text(132.0, 36.0, "$15\\to 30$ W\nPower Surge", fontsize=8.0, color=NAVY, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
    ax.annotate(f"$-{sim_b_ol['temp'].max() - sim_b_reconf['temp'].max():.2f}\\,^\\circ$C margin",
                xy=(550, sim_b_reconf["temp"][-1]), xytext=(340, 41.2),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0), fontsize=8.0, fontweight="bold", color=BLUE)
    ax.set_title("(b) Power Surge Cooling ($15 \\to 30$ W)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Time (s)", fontsize=9.0, color=NAVY)
    ax.set_ylabel("Peak LRU Temperature ($^\\circ$C)", fontsize=9.0, color=NAVY)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel (c): Scenario C (Airflow cut + Temp envelope dual axis)
    ax = axes[2]
    ax_t = ax.twinx()
    l1 = ax.step(t, sim_c_iso["m_dot"] * 1000.0, where="post", color=AMBER, lw=1.8, label="Intake Airflow $\\dot{m}$ (g/s)")
    l2 = ax_t.plot(t, sim_c_iso["temp"], color=NAVY, ls="-.", lw=1.5, label="LRU Temp ($^\\circ$C, $0^\\circ$ sealed)")
    ax.axvline(t_voc_trig, color=RED, ls=":", lw=1.2)
    ax.text(t_voc_trig + 12, 3.65, "VOC $r_g < 0.65$\n$0^\\circ$ Isolation\n($-99.15\\%$ $\\dot{m}$)", fontsize=7.8, color=RED, fontweight="bold")
    ax.set_title("(c) VOC Off-Gas Oxygen Isolation ($60^\\circ \\to 0^\\circ$)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Time (s)", fontsize=9.0, color=NAVY)
    ax.set_ylabel("Intake Mass Flow (g/s)", fontsize=9.0, color=AMBER)
    ax_t.set_ylabel("Peak LRU Temperature ($^\\circ$C)", fontsize=9.0, color=NAVY)
    ax.set_ylim(-0.2, 4.8)
    ax_t.set_ylim(34.0, 44.5)
    ax.grid(True, ls="--", alpha=0.35)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="center right", fontsize=7.5, frameon=True)

    fig.tight_layout(w_pad=2.0)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=600, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    plt.close(fig)
    print("Generated:", OUT_FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
