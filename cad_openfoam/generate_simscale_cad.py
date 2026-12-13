#!/usr/bin/env python3
"""
SimScale OpenFOAM CHT and Code_Aster Modal CAD Geometry Generator.
Reuses exact enclosure/flap/bracket builders from ../generate_enclosure.py,
adds 100 mm hollow flow-duct extensions (60 x 40 mm internal cross-section,
3 mm walls) to the front intake and rear exhaust for zero-edit SimScale
Internal Flow Volume extraction, exports simscale_solid_<0|30|60|90>deg.step
plus isolated simscale_modal_30deg.step, and validates all solids via OpenCASCADE.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cadquery as cq

CAD_ROOT = Path(__file__).resolve().parent.parent
if str(CAD_ROOT) not in sys.path:
    sys.path.insert(0, str(CAD_ROOT))

from generate_enclosure import (  # noqa: E402
    INNER_H,
    INNER_L,
    INNER_W,
    VENT_H,
    VENT_W,
    VENT_Z_CENTER,
    WALL_T,
    build_auxiliary_brackets,
    build_enclosure_body,
    build_hcsr04_module_and_bracket,
    build_hinged_flap,
    build_lru_heat_source,
    verify_solid_list,
)

DUCT_LEN = 100.0  # mm upstream & downstream plenum duct length


def build_hollow_duct(x_start: float, x_end: float) -> cq.Workplane:
    """Build a 100 mm hollow rectangular duct (60x40 mm inner, 3 mm wall)."""
    length = abs(x_end - x_start)
    x_center = 0.5 * (x_start + x_end)
    outer = (
        cq.Workplane("XY")
        .box(length, VENT_W + 2.0 * WALL_T, VENT_H + 2.0 * WALL_T, centered=(True, True, True))
        .translate((x_center, 0.0, VENT_Z_CENTER))
    )
    inner = (
        cq.Workplane("XY")
        .box(length + 2.0, VENT_W, VENT_H, centered=(True, True, True))
        .translate((x_center, 0.0, VENT_Z_CENTER))
    )
    return outer.cut(inner)


def build_ducted_enclosure_shell(base_shell: cq.Workplane) -> cq.Workplane:
    """Fuse 100 mm intake & exhaust ducts onto the 206x156x126 mm enclosure shell."""
    x_front = -(INNER_L / 2.0 + WALL_T)  # -103.0 mm
    x_rear = INNER_L / 2.0 + WALL_T      # +103.0 mm
    inlet_duct = build_hollow_duct(x_front - DUCT_LEN, x_front)
    outlet_duct = build_hollow_duct(x_rear, x_rear + DUCT_LEN)
    return base_shell.union(inlet_duct).union(outlet_duct)


def build_flow_region(solid_parts: List[Tuple[str, cq.Workplane]]) -> cq.Workplane:
    """Build the watertight internal air volume (cavity + intake/exhaust ducts) minus all solids."""
    inner_box = cq.Workplane("XY").box(INNER_L, INNER_W, INNER_H, centered=(True, True, False))
    duct_core = (
        cq.Workplane("XY")
        .box(INNER_L + 2.0 * WALL_T + 2.0 * DUCT_LEN, VENT_W, VENT_H, centered=(True, True, True))
        .translate((0.0, 0.0, VENT_Z_CENTER))
    )
    air = inner_box.union(duct_core)
    for _, wp in solid_parts:
        air = air.cut(wp)
    return air


def check_pairwise_overlaps(parts: List[Tuple[str, cq.Workplane]]) -> List[Dict[str, Any]]:
    """Return list of any body pairs whose OpenCASCADE boolean intersection exceeds 1e-4 mm^3."""
    overlaps: List[Dict[str, Any]] = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            inter = parts[i][1].intersect(parts[j][1])
            vol = sum(s.Volume() for s in inter.solids().vals())
            if vol > 1e-4:
                overlaps.append({"part_a": parts[i][0], "part_b": parts[j][0], "volume_mm3": round(vol, 4)})
    return overlaps


def export_and_validate(
    parts: List[Tuple[str, cq.Workplane]],
    step_path: Path,
    assy_name: str,
) -> Dict[str, Any]:
    assy = cq.Assembly(name=assy_name)
    for name, wp in parts:
        assy.add(wp, name=name)
    assy.save(str(step_path))

    info = verify_solid_list(parts)
    overlaps = check_pairwise_overlaps(parts)
    info["step_file"] = step_path.name
    info["file_size_bytes"] = step_path.stat().st_size
    info["solid_body_count"] = sum(len(wp.solids().vals()) for _, wp in parts)
    info["pairwise_overlaps"] = overlaps
    return info


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    base_shell = build_enclosure_body()
    ducted_shell = build_ducted_enclosure_shell(base_shell)
    lru = build_lru_heat_source()
    hcsr04_body, hcsr04_bracket = build_hcsr04_module_and_bracket()
    sg90_brk, dht11_brk, mq_brk = build_auxiliary_brackets()

    results: Dict[str, Any] = {
        "duct_extension_mm": DUCT_LEN,
        "duct_inner_cross_section_mm": [VENT_W, VENT_H],
        "cfd_solid_models": {},
        "modal_solid_model": {},
    }

    for ang in (0, 30, 60, 90):
        flap = build_hinged_flap(float(ang))
        solid_parts: List[Tuple[str, cq.Workplane]] = [
            ("Enclosure_Shell_Ducted", ducted_shell),
            ("LRU_Heat_Source_15W", lru),
            ("Intake_Flap", flap),
            ("HCSR04_Module", hcsr04_body),
            ("HCSR04_Bracket", hcsr04_bracket),
            ("SG90_Bracket", sg90_brk),
            ("DHT11_Bracket", dht11_brk),
            ("MQ135_Gas_Bracket", mq_brk),
        ]
        flow_region = build_flow_region(solid_parts)
        assert len(flow_region.solids().vals()) == 1, f"Expected 1 Flow_Region solid at {ang} deg"
        parts = solid_parts + [("Flow_Region", flow_region)]
        step_file = out_dir / f"simscale_solid_{ang}deg.step"
        info = export_and_validate(parts, step_file, f"SimScale_CHT_{ang}deg")
        assert len(info["pairwise_overlaps"]) == 0, f"Overlaps remain at {ang} deg: {info['pairwise_overlaps']}"
        results["cfd_solid_models"][f"{ang}deg"] = info
        print(
            f"[{step_file.name}] valid={info['all_solids_valid']} "
            f"solids={info['solid_body_count']} vol={info['total_volume_mm3']} mm3 "
            f"overlaps={len(info['pairwise_overlaps'])} bbox={info['bbox_size_mm']} mm"
        )

    # Export isolated modal assembly (no CFD ducts) at 30 deg with flush structural
    # coupling bridges (SG90 bracket flush to x=-100 mm inner wall, 4x2x4 mm drive
    # shaft connecting Intake_Flap at y=29..31 mm to SG90_Bracket) so Code_Aster FEA
    # bonds all 8 parts cleanly with zero rigid-body modes.
    flap_30 = build_hinged_flap(30.0)
    sg90_modal = (
        cq.Workplane("XY")
        .box(26.0, 23.0, 26.0, centered=(True, True, False))
        .translate((-87.0, 42.5, 52.0))
    )
    shaft_tab = (
        cq.Workplane("XY")
        .box(4.0, 2.0, 4.0, centered=(True, True, False))
        .translate((-96.0, 30.0, 66.0))
    )
    flap_modal = flap_30.union(shaft_tab)
    modal_parts: List[Tuple[str, cq.Workplane]] = [
        ("Enclosure_Shell", base_shell),
        ("LRU_Heat_Source_15W", lru),
        ("Intake_Flap", flap_modal),
        ("HCSR04_Module", hcsr04_body),
        ("HCSR04_Bracket", hcsr04_bracket),
        ("SG90_Bracket", sg90_modal),
        ("DHT11_Bracket", dht11_brk),
        ("MQ135_Gas_Bracket", mq_brk),
    ]
    unioned_modal = modal_parts[0][1]
    for _, wp in modal_parts[1:]:
        unioned_modal = unioned_modal.union(wp)
    assert len(unioned_modal.solids().vals()) == 1, "Modal assembly is not a single connected structural component!"
    modal_step = out_dir / "simscale_modal_30deg.step"
    modal_info = export_and_validate(modal_parts, modal_step, "SimScale_Modal_30deg")
    modal_info["connected_components"] = len(unioned_modal.solids().vals())
    assert len(modal_info["pairwise_overlaps"]) == 0, f"Modal overlaps remain: {modal_info['pairwise_overlaps']}"
    results["modal_solid_model"] = modal_info
    print(
        f"[{modal_step.name}] valid={modal_info['all_solids_valid']} "
        f"solids={modal_info['solid_body_count']} vol={modal_info['total_volume_mm3']} mm3 "
        f"overlaps={len(modal_info['pairwise_overlaps'])} bbox={modal_info['bbox_size_mm']} mm"
    )

    val_path = out_dir / "simscale_cad_validation.json"
    val_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {val_path}")

    all_valid = (
        all(v["all_solids_valid"] and len(v["pairwise_overlaps"]) == 0 for v in results["cfd_solid_models"].values())
        and modal_info["all_solids_valid"]
        and len(modal_info["pairwise_overlaps"]) == 0
    )
    return 0 if all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
