#!/usr/bin/env python3
"""Prepare a 1-bar variable-cell test from the exploratory 50% opening."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/module_D_mil53_co2/opening_probe_v1"
INPUT = SOURCE / "open_050_fixedcell_min.in"
RELAXED = SOURCE / "open_050_minimized.data"
REPACKED = SOURCE / "open_050_minimized_quickff.data"
PROBE = SOURCE / "open_050_cell_probe.in"
CELL_RESULT = SOURCE / "open_050_cell_probe.data"
CELL_REPACKED = SOURCE / "open_050_cell_probe_quickff.data"
CONTINUE = SOURCE / "open_050_cell_continue_sd.in"


def main() -> None:
    if not INPUT.is_file() or not RELAXED.is_file():
        raise FileNotFoundError("Run the 50% fixed-cell minimization first")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/repack_module_d_np_relaxation.py"),
         str(RELAXED), str(REPACKED)],
        check=True,
    )
    source = INPUT.read_text(encoding="utf-8")
    before, marker, _ = source.partition("\nrun 0\n")
    if not marker or before.count("read_data open_050.data") != 1:
        raise ValueError("Unexpected original opening-probe input")
    result = (
        before.replace("read_data open_050.data", "read_data open_050_minimized_quickff.data")
        .replace("# Exploratory alpha=0.5; fixed-cell atomic relaxation",
                 "# Exploratory alpha=0.5; 1-bar variable-cell relaxation")
        .replace("thermo 1", "thermo 50")
        + "\nrun 0\n"
        + "fix cell all box/relax tri 0.986923 vmax 0.001 nreset 100\n"
        + "min_style cg\n"
        + "min_modify line quadratic\n"
        + "minimize 0.0 1.0e-3 1500 15000\n"
        + "unfix cell\n"
        + "write_data open_050_cell_probe.data\n"
    )
    if PROBE.exists() and PROBE.read_text(encoding="utf-8") != result:
        raise FileExistsError(f"Existing probe differs: {PROBE}")
    if not PROBE.exists():
        PROBE.write_text(result, encoding="utf-8")
    print(PROBE)
    if CELL_RESULT.is_file():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/repack_module_d_np_relaxation.py"),
             str(CELL_RESULT), str(CELL_REPACKED)],
            check=True,
        )
        continuation = (
            before.replace("read_data open_050.data", "read_data open_050_cell_probe_quickff.data")
            .replace("# Exploratory alpha=0.5; fixed-cell atomic relaxation",
                     "# Exploratory alpha=0.5; continue 1-bar variable-cell relaxation")
            .replace("thermo 1", "thermo 50")
            + "\nrun 0\n"
            + "fix cell all box/relax tri 0.986923 vmax 0.001 nreset 100\n"
            + "min_style sd\n"
            + "min_modify line backtrack\n"
            + "minimize 0.0 1.0e-3 1500 15000\n"
            + "unfix cell\n"
            + "write_data open_050_cell_continued_sd.data\n"
        )
        if CONTINUE.exists() and CONTINUE.read_text(encoding="utf-8") != continuation:
            raise FileExistsError(f"Existing continuation differs: {CONTINUE}")
        if not CONTINUE.exists():
            CONTINUE.write_text(continuation, encoding="utf-8")
        print(CONTINUE)


if __name__ == "__main__":
    main()
