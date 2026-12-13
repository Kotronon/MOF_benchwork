#!/usr/bin/env python3
"""Audit the fixed-43-CO2 mechanical probe of the narrow model cell."""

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
from audit_module_d_ovito_dumps import scan  # noqa: E402
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, section_rows  # noqa: E402


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    output = args.output or (ROOT / "reports/module_d_cause_audit_2026-11-23"
                             / (directory.name + ".json"))
    paths = {name: directory / name for name in (
        "manifest.json", "loaded_start.data", "loaded_shakedown_with_images.data",
        "loaded_npt_target.data", "loaded_npt_target.log", "npt_target.lammpstrj",
    )}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing completed-probe file: {path}")
    manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
    if manifest["guest_count"] != 43:
        raise ValueError("This audit expects 43 CO2 guests")
    start_text = paths["loaded_start.data"].read_text(encoding="utf-8")
    if sha256(start_text.encode()).hexdigest() != manifest["loaded_start_sha256"]:
        raise ValueError("Original guest placement differs from manifest")
    log = paths["loaded_npt_target.log"].read_text(encoding="utf-8")
    if "ERROR:" in log or "write_data loaded_npt_target.data" not in log:
        raise ValueError("NPT run did not complete")
    rows = thermo_rows(paths["loaded_npt_target.log"])
    if rows[0]["Step"] != 0 or rows[-1]["Step"] != 8000:
        raise ValueError("Expected a complete 8000-step NPT probe")
    original = read(paths["loaded_start.data"], format="lammps-data",
                    atom_style="full", Z_of_type=Z_OF_TYPE)
    initial = read(paths["loaded_shakedown_with_images.data"], format="lammps-data",
                   atom_style="full", Z_of_type=Z_OF_TYPE)
    final = read(paths["loaded_npt_target.data"], format="lammps-data",
                 atom_style="full", Z_of_type=Z_OF_TYPE)
    if not len(original) == len(initial) == len(final) == 1216 + 43 * 3:
        raise ValueError("Atom count changed")
    initial_bonds = section_rows(paths["loaded_shakedown_with_images.data"].read_text(), "Bonds")
    final_bonds = section_rows(paths["loaded_npt_target.data"].read_text(), "Bonds")
    def connectivity(rows: list[list[str]]) -> set[tuple]:
        return {(int(row[1]), frozenset((int(row[2]), int(row[3])))) for row in rows}
    if connectivity(initial_bonds) != connectivity(final_bonds):
        raise ValueError("Bond topology changed during NPT")
    covalent = np.asarray([[int(row[2]) - 1, int(row[3]) - 1]
                           for row in initial_bonds if 1 <= int(row[1]) <= 8], dtype=int)
    lengths = bond_lengths(final, covalent)
    half = len(rows) // 2
    trajectory = scan(paths["npt_target.lammpstrj"], fixed_guests=43)
    if trajectory["frames"] != 81 or trajectory["last_step"] != 8000:
        raise ValueError("Incomplete trajectory dump")
    report = {
        "status": "exploratory_target_loading_mechanical_probe_not_np_validation",
        "source_phase": "fixed_cell_relaxed_25_percent_CP_to_LP_interpolation",
        "guest_count": 43,
        "guests_per_4Al_cell": 43 / 16,
        "target_pressure_bar": 5.0,
        "temperature_K": 298.0,
        "initial_volume_A3_per_4Al": float(initial.get_volume() / 16),
        "final_volume_A3_per_4Al": float(final.get_volume() / 16),
        "first_half_mean_volume_A3_per_4Al": mean(rows[:half], "Volume") / 16,
        "second_half_mean_volume_A3_per_4Al": mean(rows[half:], "Volume") / 16,
        "first_half_mean_pressure_atm": mean(rows[:half], "Press"),
        "second_half_mean_pressure_atm": mean(rows[half:], "Press"),
        "first_half_mean_temperature_K": mean(rows[:half], "Temp"),
        "second_half_mean_temperature_K": mean(rows[half:], "Temp"),
        "final_thermo": rows[-1],
        "max_covalent_host_bond_A": float(lengths.max()),
        "covalent_host_bonds_over_2_5_A": int(np.count_nonzero(lengths > 2.5)),
        "min_host_guest_distance_A": minimum_host_guest_distance(final),
        "guest_geometry": guest_geometry(final),
        "trajectory": trajectory,
        "source_sha256": manifest["source_sha256"],
        "loaded_start_sha256": manifest["loaded_start_sha256"],
        "limitations": [
            "The starting geometry derives from pressure-induced CP, not an independently validated CO2-NP phase.",
            "The occupancy was fixed at a NIST-like number; it was not equilibrated with a CO2 reservoir.",
            "Two picoseconds and one random placement cannot establish phase stability or free energy.",
            "Instantaneous forces and stresses are not a minimization or equilibrium criterion in MD.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
