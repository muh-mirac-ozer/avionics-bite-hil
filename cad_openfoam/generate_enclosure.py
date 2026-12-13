#!/usr/bin/env python3
"""
Parametric 3D CAD Generator & Kinematic Validator for avionics-bite-hil.
Builds the 200x150x120 mm (3 mm wall) avionics/battery compartment assembly
using CadQuery, exports STEP files at flap angles 0, 30, 60, 90 deg plus a
watertight assembly_full.stl, verifies solid validity and ray-mesh kinematics
via OpenCASCADE & trimesh, and writes geometry_kinematics.json.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cadquery as cq
import numpy as np
import trimesh

# Core enclosure parameters (mm)
INNER_L = 200.0   # X: [-100, +100]
INNER_W = 150.0   # Y: [-75, +75]
INNER_H = 120.0   # Z: [0, 120]
WALL_T = 3.0      # Wall thickness (Al 6061-T6 or PLA prototype)

OUTER_L = INNER_L + 2.0 * WALL_T   # 206.0
OUTER_W = INNER_W + 2.0 * WALL_T   # 156.0
OUTER_H = INNER_H + 2.0 * WALL_T   # 126.0

# Front intake & rear exhaust openings (60 x 40 mm)
VENT_W = 60.0     # Y: [-30, +30]
VENT_H = 40.0     # Z: [30, 70]
VENT_Z_CENTER = 50.0

# Hinged flap dimensions (mm)
FLAP_W = 58.0     # Y: [-29, +29]
FLAP_L = 38.0     # Length from hinge line
FLAP_T = 3.0      # Thickness
HINGE_X = -98.0
HINGE_Z = 69.0

# HC-SR04 analytical ray kinematics parameters (mm)
# d_ray(theta) = M_MM - K_MM * tan(theta - ALPHA_DEG)
M_MM = 65.0
K_MM = 20.0
ALPHA_DEG = 45.0

ALPHA_RAD = math.radians(ALPHA_DEG)
SENSOR_X = HINGE_X + (K_MM + M_MM) * math.cos(ALPHA_RAD)
SENSOR_Y = 0.0
SENSOR_Z = HINGE_Z + (M_MM - K_MM) * math.sin(ALPHA_RAD)
RAY_DIR = (-math.cos(ALPHA_RAD), 0.0, -math.sin(ALPHA_RAD))


def analytical_flap_distance_mm(theta_deg: float) -> float:
    """Exact ray distance (mm) from HC-SR04 face center to flap inner surface."""
    return M_MM - K_MM * math.tan(math.radians(theta_deg - ALPHA_DEG))


def analytical_hit_span_mm(theta_deg: float) -> float:
    """Distance (mm) along the flap from the hinge line where the beam hits."""
    return K_MM / math.cos(math.radians(theta_deg - ALPHA_DEG))


def build_enclosure_body() -> cq.Workplane:
    """Build 200x150x120 mm hollow shell (3 mm walls) with intake vent & exhaust grille."""
    outer_box = (
        cq.Workplane("XY")
        .box(OUTER_L, OUTER_W, OUTER_H, centered=(True, True, False))
        .translate((0.0, 0.0, -WALL_T))
    )
    inner_cavity = (
        cq.Workplane("XY")
        .box(INNER_L, INNER_W, INNER_H, centered=(True, True, False))
    )
    shell = outer_box.cut(inner_cavity)

    # Front intake opening at x = -103..-100, y in [-30, 30], z in [30, 70]
    intake_cut = (
        cq.Workplane("XY")
        .box(WALL_T + 4.0, VENT_W, VENT_H, centered=(True, True, True))
        .translate((-(INNER_L / 2.0 + WALL_T / 2.0), 0.0, VENT_Z_CENTER))
    )
    shell = shell.cut(intake_cut)

    # Rear exhaust grille at x = +100..+103: 4 horizontal slots separated by 3 bars (2 mm tall)
    slot_h = 8.5  # 4 * 8.5 + 3 * 2.0 = 40.0 mm
    bar_h = 2.0
    z_cursor = 30.0
    for _ in range(4):
        slot_center_z = z_cursor + slot_h / 2.0
        slot_cut = (
            cq.Workplane("XY")
            .box(WALL_T + 4.0, VENT_W, slot_h, centered=(True, True, True))
            .translate((INNER_L / 2.0 + WALL_T / 2.0, 0.0, slot_center_z))
        )
        shell = shell.cut(slot_cut)
        z_cursor += slot_h + bar_h

    return shell


def build_lru_heat_source() -> cq.Workplane:
    """Build 60x60x15 mm representative LRU power module (15 W load) on inner floor."""
    return (
        cq.Workplane("XY")
        .box(60.0, 60.0, 15.0, centered=(True, True, False))
        .translate((20.0, 0.0, 0.0))
    )


def build_hinged_flap(theta_deg: float) -> cq.Workplane:
    """
    Build hinged intake flap (58 x 38 x 3 mm) rotated by theta_deg.
    theta=0 deg: vertical closed (inner face at x=-98, z=[31, 69]).
    theta=90 deg: horizontal open inward (inner face at z=69, x=[-98, -60]).
    """
    th = math.radians(theta_deg)
    e_x, e_z = math.sin(th), -math.cos(th)       # Along flap from hinge to tip
    n_x, n_z = -math.cos(th), -math.sin(th)      # Outward thickness normal

    p0 = (HINGE_X, HINGE_Z)
    p1 = (HINGE_X + FLAP_L * e_x, HINGE_Z + FLAP_L * e_z)
    p2 = (p1[0] + FLAP_T * n_x, p1[1] + FLAP_T * n_z)
    p3 = (p0[0] + FLAP_T * n_x, p0[1] + FLAP_T * n_z)

    flap = (
        cq.Workplane("XZ")
        .polyline([p0, p1, p2, p3])
        .close()
        .extrude(FLAP_W / 2.0, both=True)
    )
    return flap


def build_hcsr04_module_and_bracket() -> Tuple[cq.Workplane, cq.Workplane]:
    """
    Build HC-SR04 body + ceiling mounting bracket aligned along RAY_DIR
    so the front transducer plane sits precisely at (SENSOR_X, 0, SENSOR_Z).
    """
    u_x, _, u_z = RAY_DIR
    # Back-direction (from sensor face into module body) = -RAY_DIR
    b_x, b_z = -u_x, -u_z
    # Tangent perpendicular to ray in XZ plane
    t_x, t_z = u_z, -u_x  # (-0.7071, +0.7071)

    mod_depth = 16.0
    mod_height = 20.0
    mod_width = 45.0

    # Profile in XZ plane centered on ray axis
    c0 = (SENSOR_X - (mod_height / 2.0) * t_x, SENSOR_Z - (mod_height / 2.0) * t_z)
    c1 = (SENSOR_X + (mod_height / 2.0) * t_x, SENSOR_Z + (mod_height / 2.0) * t_z)
    c2 = (c1[0] + mod_depth * b_x, c1[1] + mod_depth * b_z)
    c3 = (c0[0] + mod_depth * b_x, c0[1] + mod_depth * b_z)

    sensor_body = (
        cq.Workplane("XZ")
        .polyline([c0, c1, c2, c3])
        .close()
        .extrude(mod_width / 2.0, both=True)
    )

    # Angled support pillar connecting sensor body back up to inner ceiling (z = 120)
    rear_top_x = c2[0]
    rear_top_z = c2[1]
    arm_base_x = rear_top_x - 8.0
    bracket = (
        cq.Workplane("XY")
        .box(22.0, 24.0, max(4.0, INNER_H - rear_top_z + 6.0), centered=(True, True, False))
        .translate((arm_base_x + 4.0, 0.0, rear_top_z - 6.0))
    )
    # Trim bracket strictly to ceiling z <= 120
    ceiling_cap = (
        cq.Workplane("XY")
        .box(OUTER_L, OUTER_W, 50.0, centered=(True, True, False))
        .translate((0.0, 0.0, INNER_H))
    )
    bracket = bracket.cut(ceiling_cap)
    # Remove overlap with HC-SR04 sensor body to ensure zero solid interference
    bracket = bracket.cut(sensor_body)
    return sensor_body, bracket


def build_auxiliary_brackets() -> Tuple[cq.Workplane, cq.Workplane, cq.Workplane]:
    """Build SG90 servo bracket (near hinge), DHT11 wall bracket, and MQ-135 gas sensor bracket."""
    # SG90 servo + bracket mounted on inner floor/front corner adjacent to flap edge (y = 31..54)
    sg90_bracket = (
        cq.Workplane("XY")
        .box(24.0, 23.0, 26.0, centered=(True, True, False))
        .translate((-86.0, 42.5, 52.0))
    )
    # DHT11 sensor + bracket on side wall y = -75 (x in [10, 30], z in [50, 75])
    dht11_bracket = (
        cq.Workplane("XY")
        .box(20.0, 12.0, 25.0, centered=(True, True, False))
        .translate((20.0, -69.0, 50.0))
    )
    # MQ-135 gas sensor + bracket on opposite upper side wall y = +75 (x in [10, 35], z in [75, 100])
    mq_bracket = (
        cq.Workplane("XY")
        .box(25.0, 16.0, 25.0, centered=(True, True, False))
        .translate((22.5, 67.0, 75.0))
    )
    return sg90_bracket, dht11_bracket, mq_bracket


def verify_solid_list(parts: List[Tuple[str, cq.Workplane]]) -> Dict[str, Any]:
    """Check OpenCASCADE solid validity, total volume, and combined bounding box."""
    total_vol = 0.0
    all_valid = True
    xmin = ymin = zmin = float("inf")
    xmax = ymax = zmax = float("-inf")
    part_stats: Dict[str, Any] = {}

    for name, wp in parts:
        solids = wp.solids().vals()
        vol = sum(s.Volume() for s in solids)
        valid = all(s.isValid() for s in solids) and len(solids) > 0
        all_valid = all_valid and valid
        total_vol += vol
        bb = wp.val().BoundingBox()
        xmin, ymin, zmin = min(xmin, bb.xmin), min(ymin, bb.ymin), min(zmin, bb.zmin)
        xmax, ymax, zmax = max(xmax, bb.xmax), max(ymax, bb.ymax), max(zmax, bb.zmax)
        part_stats[name] = {"valid": valid, "volume_mm3": round(vol, 3)}

    return {
        "all_solids_valid": all_valid,
        "total_volume_mm3": round(total_vol, 3),
        "bbox_min_mm": [round(xmin, 3), round(ymin, 3), round(zmin, 3)],
        "bbox_max_mm": [round(xmax, 3), round(ymax, 3), round(zmax, 3)],
        "bbox_size_mm": [round(xmax - xmin, 3), round(ymax - ymin, 3), round(zmax - zmin, 3)],
        "parts": part_stats,
    }


def verify_ray_hit_on_flap_mesh(flap_wp: cq.Workplane, theta_deg: float, tmp_stl: Path) -> Dict[str, float]:
    """Tessellate the flap solid and intersect the analytical HC-SR04 ray via Moller-Trumbore."""
    cq.exporters.export(flap_wp, str(tmp_stl), tolerance=0.01, angularTolerance=0.05)
    mesh = trimesh.load(str(tmp_stl), force="mesh")
    origin = np.array([SENSOR_X, SENSOR_Y, SENSOR_Z], dtype=float)
    direction = np.array(list(RAY_DIR), dtype=float)
    direction = direction / np.linalg.norm(direction)

    tris = mesh.triangles  # (N, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0
    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)

    eps = 1e-9
    valid = np.abs(det) > eps
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, qvec) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det

    hits = t[valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t > 0.0)]
    d_analytical = analytical_flap_distance_mm(theta_deg)
    if len(hits) == 0:
        return {
            "theta_deg": theta_deg,
            "analytical_d_mm": round(d_analytical, 4),
            "cad_ray_d_mm": -1.0,
            "abs_error_mm": 999.0,
        }
    d_cad = float(np.min(hits))
    return {
        "theta_deg": theta_deg,
        "analytical_d_mm": round(d_analytical, 4),
        "cad_ray_d_mm": round(d_cad, 4),
        "abs_error_mm": round(abs(d_cad - d_analytical), 4),
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    angles = [0, 30, 60, 90]

    shell = build_enclosure_body()
    lru = build_lru_heat_source()
    hcsr04_body, hcsr04_bracket = build_hcsr04_module_and_bracket()
    sg90_brk, dht11_brk, mq_brk = build_auxiliary_brackets()

    step_reports: Dict[str, Any] = {}
    ray_checks: List[Dict[str, float]] = []
    tmp_flap_stl = out_dir / "_tmp_flap_raycheck.stl"

    for ang in angles:
        flap = build_hinged_flap(float(ang))
        named_parts: List[Tuple[str, cq.Workplane]] = [
            ("Enclosure_Shell", shell),
            ("LRU_Heat_Source_15W", lru),
            ("Intake_Flap", flap),
            ("HCSR04_Module", hcsr04_body),
            ("HCSR04_Bracket", hcsr04_bracket),
            ("SG90_Bracket", sg90_brk),
            ("DHT11_Bracket", dht11_brk),
            ("MQ_Gas_Bracket", mq_brk),
        ]

        assy = cq.Assembly(name=f"Avionics_Enclosure_{ang}deg")
        for pname, pwp in named_parts:
            assy.add(pwp, name=pname)

        step_file = out_dir / f"enclosure_{ang}deg.step"
        assy.save(str(step_file))

        solid_info = verify_solid_list(named_parts)
        solid_info["step_file"] = step_file.name
        solid_info["file_size_bytes"] = step_file.stat().st_size
        step_reports[f"{ang}deg"] = solid_info

        ray_res = verify_ray_hit_on_flap_mesh(flap, float(ang), tmp_flap_stl)
        ray_checks.append(ray_res)
        print(
            f"[{step_file.name}] valid={solid_info['all_solids_valid']} "
            f"vol={solid_info['total_volume_mm3']} mm3 "
            f"bbox={solid_info['bbox_size_mm']} mm "
            f"ray_err={ray_res['abs_error_mm']} mm"
        )

    if tmp_flap_stl.exists():
        tmp_flap_stl.unlink()

    # Export assembly_full.stl at 30 deg nominal open angle as a fused solid compound
    flap_30 = build_hinged_flap(30.0)
    combined = (
        shell.union(lru)
        .union(flap_30)
        .union(hcsr04_body)
        .union(hcsr04_bracket)
        .union(sg90_brk)
        .union(dht11_brk)
        .union(mq_brk)
    )
    stl_path = out_dir / "assembly_full.stl"
    cq.exporters.export(combined, str(stl_path), tolerance=0.05, angularTolerance=0.1)

    mesh = trimesh.load(str(stl_path), force="mesh")
    stl_report = {
        "stl_file": stl_path.name,
        "nominal_angle_deg": 30.0,
        "is_watertight": bool(mesh.is_watertight),
        "is_volume": bool(mesh.is_volume),
        "triangle_count": int(len(mesh.faces)),
        "mesh_volume_mm3": round(float(mesh.volume), 3),
        "bbox_size_mm": [round(float(v), 3) for v in mesh.extents],
        "file_size_bytes": stl_path.stat().st_size,
    }
    print(
        f"[assembly_full.stl] watertight={stl_report['is_watertight']} "
        f"vol={stl_report['mesh_volume_mm3']} mm3 tris={stl_report['triangle_count']}"
    )

    # Build kinematics lookup table (0..90 deg in 5 deg steps)
    lut = []
    for theta in range(0, 95, 5):
        d_mm = analytical_flap_distance_mm(float(theta))
        s_mm = analytical_hit_span_mm(float(theta))
        lut.append(
            {
                "angle_deg": theta,
                "expected_distance_mm": round(d_mm, 3),
                "expected_distance_cm": round(d_mm / 10.0, 4),
                "flap_hit_span_mm": round(s_mm, 3),
                "within_flap_aperture": bool(0.0 <= s_mm <= FLAP_L),
            }
        )

    kinematics_payload = {
        "coordinate_frame": "Origin at inner cavity floor center (X: front -100 to rear +100, Y: -75 to +75, Z: 0 to 120 mm)",
        "enclosure_inner_mm": [INNER_L, INNER_W, INNER_H],
        "wall_thickness_mm": WALL_T,
        "enclosure_outer_mm": [OUTER_L, OUTER_W, OUTER_H],
        "hinge_axis_xz_mm": [HINGE_X, HINGE_Z],
        "flap_dimensions_mm": {"width_y": FLAP_W, "length": FLAP_L, "thickness": FLAP_T},
        "hcsr04_face_center_mm": [round(SENSOR_X, 4), SENSOR_Y, round(SENSOR_Z, 4)],
        "hcsr04_beam_unit_vector": [round(v, 6) for v in RAY_DIR],
        "analytical_formula": {
            "equation_mm": "d(theta) = M_mm - K_mm * tan(theta_deg - alpha_deg)",
            "M_mm": M_MM,
            "K_mm": K_MM,
            "alpha_deg": ALPHA_DEG,
            "valid_range_deg": [0.0, 90.0],
        },
        "ray_mesh_verification": ray_checks,
        "step_validation": step_reports,
        "stl_validation": stl_report,
        "lookup_table": lut,
    }

    kin_path = out_dir / "geometry_kinematics.json"
    kin_path.write_text(json.dumps(kinematics_payload, indent=2), encoding="utf-8")
    print(f"Wrote {kin_path}")

    all_ok = (
        all(v["all_solids_valid"] for v in step_reports.values())
        and stl_report["is_watertight"]
        and all(r["abs_error_mm"] < 0.25 for r in ray_checks)
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
