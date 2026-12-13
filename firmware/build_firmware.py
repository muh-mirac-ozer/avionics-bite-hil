#!/usr/bin/env python3
"""
Arduino Uno (ATmega328P) Firmware Compiler & Size Profiler.
Uses arduino-cli if installed on PATH; otherwise compiles directly against
the installed official Arduino AVR Core 1.8.6 and avr-gcc 7.3.0 toolchain,
emitting Intel .hex files for Proteus 8 / avrdude and exact Flash/SRAM stats.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

FLASH_MAX_BYTES = 32256   # Arduino Uno Optiboot usable Flash (32768 - 512)
SRAM_MAX_BYTES = 2048     # ATmega328P internal SRAM


def find_avr_toolchain() -> Dict[str, Path]:
    local_app = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\MacBook\AppData\Local"))
    avr_gcc_bin = local_app / "Arduino15/packages/arduino/tools/avr-gcc/7.3.0-atmel3.6.1-arduino7/bin"
    avr_core = local_app / "Arduino15/packages/arduino/hardware/avr/1.8.6"
    builtin_servo = local_app / "Arduino15/libraries/Servo/src"

    paths = {
        "avr_gcc": avr_gcc_bin / "avr-gcc.exe",
        "avr_gxx": avr_gcc_bin / "avr-g++.exe",
        "avr_ar": avr_gcc_bin / "avr-gcc-ar.exe",
        "avr_objcopy": avr_gcc_bin / "avr-objcopy.exe",
        "avr_size": avr_gcc_bin / "avr-size.exe",
        "core_dir": avr_core / "cores/arduino",
        "variant_dir": avr_core / "variants/standard",
        "wire_dir": avr_core / "libraries/Wire/src",
        "servo_dir": builtin_servo,
    }
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required Arduino AVR path missing ({k}): {p}")
    return paths


def run_cmd(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout + proc.stderr


def parse_avr_size(avr_size_exe: Path, elf_path: Path) -> Dict[str, object]:
    out = run_cmd([str(avr_size_exe), "-A", str(elf_path)])
    sections: Dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r"^\s*(\.\S+)\s+(\d+)\s+", line)
        if m:
            sections[m.group(1)] = int(m.group(2))
    flash_bytes = sections.get(".text", 0) + sections.get(".data", 0)
    sram_bytes = sections.get(".data", 0) + sections.get(".bss", 0)
    return {
        "flash_bytes": flash_bytes,
        "flash_max_bytes": FLASH_MAX_BYTES,
        "flash_pct": round(100.0 * flash_bytes / FLASH_MAX_BYTES, 2),
        "sram_bytes": sram_bytes,
        "sram_max_bytes": SRAM_MAX_BYTES,
        "sram_pct": round(100.0 * sram_bytes / SRAM_MAX_BYTES, 2),
        "sections": sections,
    }


def compile_sketch_direct_avr(ino_path: Path, build_out_dir: Path, tc: Dict[str, Path]) -> Dict[str, object]:
    sketch_name = ino_path.stem
    inc_flags = [
        f"-I{tc['core_dir']}",
        f"-I{tc['variant_dir']}",
        f"-I{tc['wire_dir']}",
        f"-I{tc['wire_dir'] / 'utility'}",
        f"-I{tc['servo_dir']}",
    ]
    common_defs = [
        "-mmcu=atmega328p",
        "-DF_CPU=8000000L",   # CLKPR /2 (8 MHz) USB-rail-safe derating
        "-DARDUINO=10819",
        "-DARDUINO_AVR_UNO",
        "-DARDUINO_ARCH_AVR",
        "-Os",
        "-ffunction-sections",
        "-fdata-sections",
    ]
    c_flags = ["-c", "-g", "-std=gnu11", "-w", "-MMD", "-flto", "-fno-fat-lto-objects"] + common_defs + inc_flags
    cpp_flags = [
        "-c", "-g", "-std=gnu++11", "-fpermissive",
        "-fno-exceptions", "-fno-threadsafe-statics", "-Wno-error=narrowing", "-MMD", "-flto", "-w",
    ] + common_defs + inc_flags

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        core_objs: List[Path] = []

        # Compile Arduino Core C/C++/S files (index prefix avoids wiring_pulse.c vs .S collision)
        for idx, src in enumerate(sorted(tc["core_dir"].rglob("*"))):
            if src.suffix == ".c":
                obj = tmp_dir / f"core_{idx}_{src.stem}.o"
                run_cmd([str(tc["avr_gcc"])] + c_flags + [str(src), "-o", str(obj)])
                core_objs.append(obj)
            elif src.suffix == ".cpp":
                obj = tmp_dir / f"core_{idx}_{src.stem}.o"
                run_cmd([str(tc["avr_gxx"])] + cpp_flags + [str(src), "-o", str(obj)])
                core_objs.append(obj)
            elif src.suffix == ".S":
                obj = tmp_dir / f"core_{idx}_{src.stem}.o"
                run_cmd([str(tc["avr_gcc"]), "-c", "-g", "-x", "assembler-with-cpp"] + common_defs + inc_flags + [str(src), "-o", str(obj)])
                core_objs.append(obj)

        core_archive = tmp_dir / "core.a"
        for obj in core_objs:
            run_cmd([str(tc["avr_ar"]), "rcs", str(core_archive), str(obj)])

        # Compile Wire & Servo (AVR only!) library sources
        lib_objs: List[Path] = []
        lib_sources: List[Tuple[str, Path]] = []
        for src in sorted(tc["wire_dir"].rglob("*")):
            if src.suffix in (".c", ".cpp"):
                lib_sources.append(("wire", src))
        for src in sorted((tc["servo_dir"] / "avr").rglob("*")):
            if src.suffix in (".c", ".cpp"):
                lib_sources.append(("servo", src))

        for idx, (prefix, src) in enumerate(lib_sources):
            obj = tmp_dir / f"{prefix}_{idx}_{src.stem}.o"
            if src.suffix == ".c":
                run_cmd([str(tc["avr_gcc"])] + c_flags + [str(src), "-o", str(obj)])
            else:
                run_cmd([str(tc["avr_gxx"])] + cpp_flags + [str(src), "-o", str(obj)])
            lib_objs.append(obj)

        # Wrap .ino as .cpp with Arduino.h include
        ino_text = ino_path.read_text(encoding="utf-8")
        sketch_cpp = tmp_dir / f"{sketch_name}.ino.cpp"
        sketch_cpp.write_text("#include <Arduino.h>\n" + ino_text, encoding="utf-8")
        sketch_obj = tmp_dir / f"{sketch_name}.ino.o"
        run_cmd([str(tc["avr_gxx"])] + cpp_flags + [str(sketch_cpp), "-o", str(sketch_obj)])

        elf_path = build_out_dir / f"{sketch_name}.ino.elf"
        hex_path = build_out_dir / f"{sketch_name}.ino.hex"
        eep_path = build_out_dir / f"{sketch_name}.ino.eep"

        link_cmd = (
            [
                str(tc["avr_gcc"]),
                "-w",
                "-Os",
                "-g",
                "-flto",
                "-fuse-linker-plugin",
                "-Wl,--gc-sections",
                "-mmcu=atmega328p",
                "-o",
                str(elf_path),
                str(sketch_obj),
            ]
            + [str(o) for o in lib_objs]
            + [str(core_archive), "-lm"]
        )
        run_cmd(link_cmd)

        run_cmd([str(tc["avr_objcopy"]), "-O", "ihex", "-j", ".eeprom", "--set-section-flags=.eeprom=alloc,load", "--no-change-warnings", "--change-section-lma", ".eeprom=0", str(elf_path), str(eep_path)])
        run_cmd([str(tc["avr_objcopy"]), "-O", "ihex", "-R", ".eeprom", str(elf_path), str(hex_path)])

        size_info = parse_avr_size(tc["avr_size"], elf_path)
        size_info["sketch"] = ino_path.name
        size_info["elf_path"] = str(elf_path)
        size_info["hex_path"] = str(hex_path)
        size_info["hex_bytes"] = hex_path.stat().st_size
        return size_info


def main() -> int:
    fw_root = Path(__file__).resolve().parent
    build_dir = fw_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    sketches = [
        fw_root / "hw_sanity_check" / "hw_sanity_check.ino",
        fw_root / "bite_hil_node" / "bite_hil_node.ino",
    ]

    arduino_cli = shutil.which("arduino-cli")
    tc = find_avr_toolchain()
    method = "arduino-cli" if arduino_cli else "direct_avr_gcc_7.3.0_arduino_avr_1.8.6"

    report: Dict[str, object] = {
        "board": "arduino:avr:uno (ATmega328P, 8 MHz via CLKPR/2, 38400 baud)",
        "build_method": method,
        "sketches": {},
    }

    for sk in sketches:
        if arduino_cli:
            run_cmd([arduino_cli, "compile", "--fqbn", "arduino:avr:uno", "--output-dir", str(build_dir), str(sk.parent)])
            elf = build_dir / f"{sk.stem}.ino.elf"
            info = parse_avr_size(tc["avr_size"], elf)
            info["sketch"] = sk.name
            info["hex_path"] = str(build_dir / f"{sk.stem}.ino.hex")
        else:
            info = compile_sketch_direct_avr(sk, build_dir, tc)

        report["sketches"][sk.stem] = info
        print(
            f"[{sk.name}] Flash: {info['flash_bytes']}/{FLASH_MAX_BYTES} B ({info['flash_pct']}%) | "
            f"SRAM: {info['sram_bytes']}/{SRAM_MAX_BYTES} B ({info['sram_pct']}%) -> {Path(info['hex_path']).name}"
        )

    report_path = build_dir / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
