# Avionics Bay CHT Characterization and Uncertainty-Bounded 8-Bit HIL FDIR Framework

**Author:** Muhammed Miraç Özer  
**Affiliation:** Department of Aircraft Maintenance and Repair, Istanbul Aydin University  
**Contact:** `muhammedozer2025@gtu.edu.tr`

This repository contains the parametric CAD geometry, SimScale OpenFOAM Conjugate Heat Transfer (CHT v2.0) and Code_Aster modal validation datasets, OpenFOAM-calibrated MATLAB R2021a software-in-the-loop (SIL) model, deterministic ATmega328P firmware, Proteus 8 co-simulation guide, and `N = 5` repeatability hardware-in-the-loop (HIL) validation scripts for an avionics/battery compartment health-monitoring and active cooling node.

## Repository Structure
- `firmware/` — ATmega328P C++ firmware (`bite_hil_node.ino`, `hw_sanity_check.ino`) operating at `8 MHz (CLKPR/2)` and `38400 baud` with static allocation (`13,786 B` Flash, `731 B` SRAM), plus `build_firmware.py`.
- `cad_openfoam/` — CadQuery parametric B-Rep generators (`generate_enclosure.py`, `generate_simscale_cad.py`), STEP assemblies (`0°, 30°, 60°, 90°` CHT + `30°` modal), kinematic model `d(theta) = 65 - 20*tan(theta - 45 deg) mm`, OpenFOAM CHT results, `60°` grid-independence table (`0.20%` dT, `0.21%` dP), and Code_Aster modal frequencies (`f1 = 213.80 Hz` Al 6061-T6 / `72.02 Hz` PLA).
- `matlab_sil/` — OpenFOAM-calibrated MATLAB R2021a lumped thermal ODE and FDIR model (`sil_fdir_simulation.m`).
- `hil_python/` — Real-time PySerial `38400 baud` HIL harness (`hil_runner.py`), 60 s physical stimulus test (`hil_physical_perturbation.py`), SIL-vs-HIL analyzer (`analyze_hil_vs_sil.py`), and baseline ablation script (`run_fdir_ablation.py`).
- `q1_metrology/` — Repeatability campaign runner (`run_q1_repeatability_hil.py`), JCGM 100:2008 GUM uncertainty & dimensionless Pareto script (`q1_uncertainty_roc_pareto.py`), 5-method ablation & ROC persistence sweep (`analyze_n5_ablation_and_roc.py`), and summary CSV/LaTeX tables.
- `proteus/` — Proteus 8 Professional netlist guide (`proteus8_schematic_guide.md`) and precompiled `.hex` binaries.
- `data_n5/` — Measured `N = 5 x 180 s` repeatability CSV logs (`hil_run_1..5.csv`, `8,965` samples) and physical perturbation trace (`hil_physical_60s.csv`).
- `figures/` — 300–600 DPI system architecture, UML state machine, graphical abstract, CAD technical drawing, Proteus schematic, 8-panel CHT contours, WCET/repeatability, and multi-confirmation ROC/PR plots.

## Hardware Pin Mapping (ATmega328P / Arduino Uno)
| Signal | Pin | Role |
|---|---|---|
| `UART_RX` / `UART_TX` | `D0` / `D1` | Serial telemetry (`38400 baud`, `CLKPR/2 -> 8 MHz`) |
| `DHT11_DATA` | `D2` | Temperature/humidity (`0.5 Hz`, `4.7 kOhm` pull-up) |
| `PIR_INTERLOCK` | `D3 (INT1)` | HC-SR501 maintenance interlock (`RISING` ISR -> `servo.detach()`) |
| `MQ_AO` / `MQ_DO` | `A0` / `D4` | MQ-135 conductance ratio `r_g = (Vcc/Vout - 1)/(Vcc/V0 - 1)` |
| `US_TRIG` / `US_ECHO` | `D7` / `D8` | HC-SR04 flap feedback (`15 ms` timeout + `100 us` unlatch retry) |
| `SERVO_PWM` | `D9 (OC1A)` | SG90 soft-step PWM (`+5V_EXT` supply + common GND; `<= 250 ms` cutoff) |
| `I2C_SDA` / `I2C_SCL` | `A4` / `A5` | PCF8574 (`0x27`) 1602A LCD (`4.7 kOhm` pull-ups) |

## Reproducibility
```bash
# 1. Regenerate parametric STEP geometries
python cad_openfoam/generate_simscale_cad.py

# 2. Build ATmega328P firmware (.hex)
python firmware/build_firmware.py

# 3. Execute N=5 repeatability HIL campaign (38400 baud)
python q1_metrology/run_q1_repeatability_hil.py

# 4. Compute JCGM 100:2008 GUM budget, ROC sweeps, and dimensionless CHT
python q1_metrology/q1_uncertainty_roc_pareto.py
```

## License
Released under the MIT License ([LICENSE](LICENSE)).
