# Avionics Bay CHT Characterization and Uncertainty-Bounded 8-Bit HIL FDIR Framework

**Author:** Muhammed Miraç Özer  
**Affiliation:** Department of Aircraft Maintenance and Repair, Istanbul Aydin University  
**Contact:** `mmiracozer@aydin.edu.tr` / `muhammedozer2025@gtu.edu.tr`

This repository provides the complete multiphysics CAD/CHT/modal models, CHT-calibrated MATLAB SIL plant, zero-heap ATmega328P firmware, Proteus 8 schematic, `N = 5` repeatability HIL logs, six-method SOTA FDIR benchmark, JCGM 100:2008 GUM uncertainty budget, active thermal/VOC fire-isolation reconfiguration, and live 8-bit hardware replay results over NASA PCoE Li-ion battery thermal and UAV-FD actuator fault datasets.

## Repository Structure
- `firmware/` — ATmega328P C++ firmware (`bite_hil_node.ino`, `hw_sanity_check.ino`) running at `8 MHz (CLKPR/2)` and `38400 baud` (`13,786 B` Flash, `731 B` SRAM), plus `build_firmware.py`.
- `cad_openfoam/` — Parametric B-Rep CAD scripts, STEP assemblies (`0°, 30°, 60°, 90°` CHT + `30°` modal), ultrasonic kinematic model `d(theta) = 65 - 20*tan(theta - 45 deg) mm`, OpenFOAM CHT results, `60°` grid independence (`0.20%` dT, `0.21%` dP), and Code Aster modal frequencies (`f1 = 213.80 Hz` Al 6061-T6 / `72.02 Hz` PLA).
- `matlab_sil/` — OpenFOAM-calibrated lumped thermal ODE and residual FDIR simulation (`sil_fdir_simulation.m`).
- `hil_python/` — Real-time `38400 baud` HIL test runner (`hil_runner.py`), 60 s physical stimulus script (`hil_physical_perturbation.py`), SIL-vs-HIL analyzer, and ablation scripts.
- `q1_metrology/` — `N = 5` repeatability runner (`run_q1_repeatability_hil.py`), GUM uncertainty & dimensionless Pareto script (`q1_uncertainty_roc_pareto.py`), 5-method ablation & ROC persistence sweep (`analyze_n5_ablation_and_roc.py`), and summary tables.
- `sota_benchmark/` — Six-method SOTA benchmark (`run_sota_fdir_benchmark.py`), real `avr-gcc -Os` memory profiler (`profile_avr_footprints.py`), deterministic hardware replay firmware (`avr_replay_fw/hil_external_replay_fw.ino`) & host streamer (`hil_replay_external.py`), plus measured hardware replay CSVs (`hil_replay_nasa_live.csv`, `hil_replay_uavfd_live.csv`, `hil_external_replay_summary.json`).
- `external_datasets/` — Reproducible downloaders, SHA-256 manifests (`dataset_provenance.json`), and standardized CSV benchmarks for NASA Ames PCoE Cell RW25 (`10.5281/zenodo.15277374`, `12,525` samples) and UAV-FD (`10.5281/zenodo.7648996`, `2,215` samples).
- `reconfiguration/` — Transient active thermal & VOC oxygen-isolation simulator (`thermal_reconfiguration_sim.py`, `99.15%` airflow cutoff at `0°`) and summary CSV.
- `bibliography/` — Crossref HTTP-200 verified bibliography (`verified_isa_71_refs.bib`).
- `proteus/` — Circuit co-simulation wiring guide and compiled `.hex` binaries.
- `data_n5/` — Raw `N = 5 x 180 s` HIL telemetry logs (`8,965` samples) and 60 s physical stimulus trace.
- `figures/` — Clean 300–600 DPI figures (`Fig01` through `Fig13` and `Graphical_Abstract_ISA_FINAL.png`).

## Key Quantitative Findings
- **Thermo-Hydraulic Pareto (`60°`):** `35.18 C` peak temperature (`98.9%` of max cooling) with `45.54%` lower pressure drop than `30°`; VOC detection (`r_g < 0.65`) closes the flap to `0°`, cutting airflow by `99.15%` (`0.004229 -> 0.000036 kg/s`).
- **8-Bit SOTA Benchmark (`N = 5` Live HIL):** Proposed `PI-UB-FDIR` attains `0.00%` steady-state FAR, `0.8738` F1-score, `0.7117` MCC, `203.0 ms` USB-safe jam cutoff, and `731 B` static SRAM (`35.69%`), whereas quantized Int8 TinyML exhibits `17.77%` steady-state FAR and fails the `2,048 B` SRAM ceiling (`2,059 B` stack-inclusive).
- **Live 8-Bit Hardware Replay (`COM4`, `8 MHz`, `38400 baud`):** Zero corrupted frames across `2,165` NASA PCoE RW25 samples (`F1 = 0.9979`, `t_d = 2.0 s`, `240 us` max WCET) and `1,017` UAV-FD M4 samples (`F1 = 0.9891`, `t_d = 0.1 s`, `112 us` max WCET).

## License
Released under the MIT License ([LICENSE](LICENSE)).
