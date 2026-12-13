#!/usr/bin/env python3
"""Make an exploratory NP geometry with only hydroxyl H bond lengths corrected."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

from ase.io import read
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_np_from_ccdc import section_rows, Z_OF_TYPE  # noqa: E402
from prepare_module_d_opening_probe import replace_geometry  # noqa: E402

LP = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
NP = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"
OUTPUT = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911_oh_probe.data"
REPORT = ROOT / "reports/module_d_opening_audit_2026-11-28/np_oh_probe.json"
OPENING = ROOT / "outputs/module_D_mil53_co2/opening_probe_v1"


def main() -> None:
    lp = read(LP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    np_atoms = read(NP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    np_text = NP.read_text(encoding="utf-8")
    bonds = [row for row in section_rows(np_text, "Bonds") if int(row[1]) == 1]
    if len(bonds) != 64:
        raise ValueError("Expected 64 hydroxyl bonds of type 1")
    changed = []
    for row in bonds:
        i, j = int(row[2]) - 1, int(row[3]) - 1
        if {np_atoms[i].symbol, np_atoms[j].symbol} != {"O", "H"}:
            raise ValueError(f"Unexpected type-1 bond: {row}")
        oxygen, hydrogen = (i, j) if np_atoms[i].symbol == "O" else (j, i)
        target = float(lp.get_distance(oxygen, hydrogen, mic=True))
        vector = np_atoms.get_distance(oxygen, hydrogen, mic=True, vector=True)
        initial = float(np.linalg.norm(vector))
        if not 0.8 <= initial <= 1.1 or not 0.9 <= target <= 1.1:
            raise ValueError(f"Unexpected O-H length for atom ID {hydrogen + 1}")
        np_atoms.positions[hydrogen] = np_atoms.positions[oxygen] + vector * (target / initial)
        changed.append({"hydrogen_atom_id": hydrogen + 1, "oxygen_atom_id": oxygen + 1,
                        "initial_A": initial, "target_A": target})
    geometry = replace_geometry(np_text, np_atoms.positions, np_atoms.cell.array)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != geometry:
        raise FileExistsError(f"Existing exploratory geometry differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(geometry, encoding="utf-8")
    result = {
        "status": "exploratory_geometry_probe_not_validated_phase",
        "source": str(NP.relative_to(ROOT)),
        "source_sha256": sha256(NP.read_bytes()).hexdigest(),
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT.read_bytes()).hexdigest(),
        "method": "Change only the 64 type-1 hydroxyl hydrogen positions along the original O-H directions to the corresponding LP QuickFF O-H bond lengths; preserve heavy atoms, cell, topology and coefficients.",
        "initial_length_range_A": [min(x["initial_A"] for x in changed), max(x["initial_A"] for x in changed)],
        "target_length_range_A": [min(x["target_A"] for x in changed), max(x["target_A"] for x in changed)],
        "hydrogen_atom_ids": [x["hydrogen_atom_id"] for x in changed],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.exists() and REPORT.read_text(encoding="utf-8") != json.dumps(result, indent=2) + "\n":
        raise FileExistsError(f"Existing report differs: {REPORT}")
    if not REPORT.exists():
        REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    source_input = (OPENING / "open_000_singlepoint.in").read_text(encoding="utf-8")
    if source_input.count("read_data open_000.data") != 1:
        raise ValueError("Unexpected original NP single-point input")
    probe_input = source_input.replace(
        "read_data open_000.data", f"read_data {OUTPUT}"
    ).replace(
        "# Exploratory NP-to-LP path, alpha=0; fixed coordinates and cell",
        "# Exploratory dry NP hydroxyl-distance single point; fixed coordinates and cell",
    )
    input_path = OPENING / "np_oh_probe_singlepoint.in"
    if input_path.exists() and input_path.read_text(encoding="utf-8") != probe_input:
        raise FileExistsError(f"Existing LAMMPS input differs: {input_path}")
    if not input_path.exists():
        input_path.write_text(probe_input, encoding="utf-8")
    print(OUTPUT)
    print(input_path)


if __name__ == "__main__":
    main()
