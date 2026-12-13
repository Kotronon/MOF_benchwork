#!/usr/bin/env python3
"""Summarize the rethermalized fixed-occupancy narrow-cell probe."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_module_d_loaded_np_probe import (  # noqa: E402
    bond_lengths, guest_geometry, minimum_host_guest_distance, thermo_rows,
)
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, section_rows  # noqa: E402

DEFAULT_DIR = ROOT / "outputs/module_D_mil53_co2/loaded_np_rethermalized_2ps_v1"
DEFAULT_OUTPUT = ROOT / "reports/module_d_cause_audit_2026-11-23/loaded_np_rethermalized_2ps.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    directory = args.directory.resolve()
    paths = {name: directory / name for name in (
        "manifest.json", "rethermalized_start.data", "rethermalized_final.data",
        "rethermalized_npt.log",
    )}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing completed-probe file: {path}")
    manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
    start_text = paths["rethermalized_start.data"].read_text(encoding="utf-8")
    if sha256(start_text.encode()).hexdigest() != manifest["repacked_start_sha256"]:
        raise ValueError("Start structure changed after preparation")
    log = paths["rethermalized_npt.log"].read_text(encoding="utf-8")
    if "ERROR:" in log or f"run {manifest['steps']}" not in log:
        raise ValueError("LAMMPS log contains an error or the expected run is absent")
    rows = thermo_rows(paths["rethermalized_npt.log"])
    if rows[0]["Step"] != 0 or rows[-1]["Step"] != manifest["steps"]:
        raise ValueError("NPT run did not reach its final step")
    start = read(paths["rethermalized_start.data"], format="lammps-data",
                 atom_style="full", Z_of_type=Z_OF_TYPE)
    final = read(paths["rethermalized_final.data"], format="lammps-data",
                 atom_style="full", Z_of_type=Z_OF_TYPE)
    if len(start) != len(final) or len(start) != 1264:
        raise ValueError("Atom count changed during probe")
    bonds = section_rows(start_text, "Bonds")
    covalent = np.asarray([[int(row[2]) - 1, int(row[3]) - 1]
                           for row in bonds if 1 <= int(row[1]) <= 8], dtype=int)
    lengths = bond_lengths(final, covalent)
    halfway = len(rows) // 2
    def mean(window: list[dict], key: str) -> float:
        return float(np.mean([row[key] for row in window]))
    stress_keys = ("Press", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz")
    report = {
        "status": "exploratory_fixed_occupancy_not_validated_np",
        "phase_source": "fixed-cell-relaxed CP-to-LP interpolation at 25 percent opening",
        "manifest": manifest,
        "initial_volume_A3_per_4Al": float(start.get_volume() / 16),
        "final_volume_A3_per_4Al": float(final.get_volume() / 16),
        "volume_range_A3_per_4Al": [min(row["Volume"] for row in rows) / 16,
                                     max(row["Volume"] for row in rows) / 16],
        "first_half_mean_volume_A3_per_4Al": mean(rows[:halfway], "Volume") / 16,
        "second_half_mean_volume_A3_per_4Al": mean(rows[halfway:], "Volume") / 16,
        "first_half_mean_temperature_K": mean(rows[:halfway], "Temp"),
        "second_half_mean_temperature_K": mean(rows[halfway:], "Temp"),
        "first_half_mean_pressure_atm": {key: mean(rows[:halfway], key) for key in stress_keys},
        "second_half_mean_pressure_atm": {key: mean(rows[halfway:], key) for key in stress_keys},
        "maximum_fmax_kcal_mol_A": max(row["Fmax"] for row in rows),
        "final_thermo": rows[-1],
        "final_normal_stress_spread_atm": max(rows[-1][key] for key in ("Pxx", "Pyy", "Pzz"))
                                          - min(rows[-1][key] for key in ("Pxx", "Pyy", "Pzz")),
        "final_max_covalent_host_bond_A": float(lengths.max()),
        "final_covalent_host_bonds_over_2_5_A": int(np.count_nonzero(lengths > 2.5)),
        "final_min_host_guest_distance_A": minimum_host_guest_distance(final),
        "final_guest_geometry": guest_geometry(final),
        "warnings": {
            "inconsistent_image_flags": "WARNING: Inconsistent image flags" in log,
            "periodic_bond_extent": "WARNING: Bond/angle/dihedral extent > half" in log,
            "bond_table_force_mismatch": "force values in table are inconsistent with -dE/dr" in log,
        },
        "limitations": [
            "The source geometry is a CP-to-LP interpolation, not an independent CO2-loaded NP structure.",
            "This run rethermalizes from saved positions; it is not a continuous trajectory restart.",
            "Guest count is fixed and no adsorption, desorption, or phase free energy is sampled.",
            "A 2-ps mechanical probe cannot establish equilibrium or phase identity.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
