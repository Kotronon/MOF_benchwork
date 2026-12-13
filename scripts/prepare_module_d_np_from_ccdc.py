#!/usr/bin/env python3
"""Map the pressure-induced CCDC 1004911 CP CIF onto QuickFF atom IDs.

This creates a crystallographic starting geometry. It does not establish that
the QuickFF potential has a stable CP minimum or a CO2-loaded NP minimum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from ase import Atoms
from ase.calculators.lammps.coordinatetransform import Prism
from ase.io import read
from ase.neighborlist import neighbor_list
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_mil53_phase_screen import validate_np  # noqa: E402

SOURCE = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
CIF = ROOT / "data/1004911-1004912.cif"
OUTPUT = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"  # Legacy filename; phase is CP.
REPORT = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911_checks.json"
Z_OF_TYPE = {1: 13, 2: 6, 3: 6, 4: 6, 5: 1, 6: 1, 7: 8, 8: 8, 9: 6, 10: 8}


def section_rows(text: str, title: str) -> list[list[str]]:
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.strip().split(" #")[0] == title)
    rows = []
    for line in lines[first + 1:]:
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if not stripped[0].isdigit():
            break
        rows.append(stripped.split())
    return rows


def bond_lengths(atoms: Atoms, bonds: list[list[str]]) -> np.ndarray:
    first = np.array([int(row[2]) - 1 for row in bonds])
    second = np.array([int(row[3]) - 1 for row in bonds])
    delta = atoms.positions[second] - atoms.positions[first]
    fractional = np.linalg.solve(atoms.cell.array.T, delta.T).T
    fractional -= np.rint(fractional)
    return np.linalg.norm(fractional @ atoms.cell.array, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    cif_text = CIF.read_text(encoding="utf-8")
    cif_blocks = re.findall(r"(?ms)^data_.*?(?=^data_|\Z)", cif_text)
    if (len(cif_blocks) != 2 or not cif_blocks[0].startswith("data_mil53Alnarrow")
            or "_database_code_depnum_ccdc_archive 'CCDC 1004911'" not in cif_blocks[0]):
        raise ValueError("First CIF block is not CCDC 1004911 closed-pore MIL-53(Al)")
    narrow, large = read(CIF, index=":", format="cif")
    host = read(SOURCE, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    adapter = AseAtomsAdaptor()
    matcher = StructureMatcher(ltol=0.8, stol=0.8, angle_tol=35,
                               primitive_cell=False, scale=True)
    narrow_like_large = matcher.get_s2_like_s1(adapter.get_structure(large),
                                               adapter.get_structure(narrow))
    if narrow_like_large is None:
        raise ValueError("Cannot match narrow CIF to large CIF")
    narrow_supercell = narrow_like_large * (4, 2, 2)
    mapped = matcher.get_s2_like_s1(adapter.get_structure(host), narrow_supercell)
    if mapped is None or len(mapped) != len(host):
        raise ValueError("Cannot map narrow CIF to QuickFF supercell")
    if any(mapped[i].specie.symbol != host[i].symbol for i in range(len(host))):
        raise ValueError("Chemical elements differ after atom-ID matching")

    mapped_atoms = adapter.get_atoms(mapped)
    prism = Prism(mapped_atoms.cell.array)
    coords = prism.vector_to_lammps(mapped_atoms.positions, wrap=True)
    lx, ly, lz, xy, xz, yz = prism.get_lammps_prism()
    if min(lx, ly, lz) <= 0:
        raise ValueError("Invalid triclinic cell")
    source_text = SOURCE.read_text(encoding="utf-8")
    lines = source_text.splitlines(keepends=True)
    for axis, size in zip("xyz", (lx, ly, lz)):
        pattern = re.compile(rf"^\s*\S+\s+\S+\s+{axis}lo\s+{axis}hi\s*$")
        matches = [i for i, line in enumerate(lines) if pattern.match(line)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {axis} box line")
        lines[matches[0]] = f"    0.0 {size:.15f} {axis}lo {axis}hi\n"
    matches = [i for i, line in enumerate(lines) if line.strip().endswith("xy xz yz")]
    if len(matches) != 1:
        raise ValueError("Expected one triclinic tilt line")
    lines[matches[0]] = f"    {xy:.15f} {xz:.15f} {yz:.15f} xy xz yz\n"

    original_rows = section_rows(source_text, "Atoms")
    if len(original_rows) != len(host):
        raise ValueError("Unexpected atom count")
    in_atoms = False
    changed = 0
    for i, line in enumerate(lines):
        if line.strip() == "Atoms":
            in_atoms = True
            continue
        if in_atoms and line.strip() == "Bonds":
            break
        if in_atoms and line.strip() and line.lstrip()[0].isdigit():
            original, *comment = line.rstrip("\n").split("#", 1)
            fields = original.split()
            atom_index = int(fields[0]) - 1
            if not 0 <= atom_index < len(host):
                raise ValueError("Atom ID out of range")
            fields[4:7] = [f"{value:.12f}" for value in coords[atom_index]]
            lines[i] = "    " + " ".join(fields) + (" #" + comment[0] if comment else "") + "\n"
            changed += 1
    if changed != len(host):
        raise ValueError(f"Changed {changed} atoms, expected {len(host)}")

    target_text = "".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != target_text:
        raise FileExistsError(f"Existing candidate differs: {args.output}")
    if not args.output.exists():
        args.output.write_text(target_text, encoding="utf-8")
    ratio = validate_np(args.output)
    candidate = read(args.output, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    bonds = section_rows(source_text, "Bonds")
    old_lengths = bond_lengths(host, bonds)
    new_lengths = bond_lengths(candidate, bonds)
    close_i, close_j, close_distances = neighbor_list("ijd", candidate, 0.75,
                                                      self_interaction=False)
    by_type = {}
    for bond_type in sorted({int(row[1]) for row in bonds}):
        mask = np.array([int(row[1]) == bond_type for row in bonds])
        by_type[str(bond_type)] = {
            "count": int(mask.sum()),
            "lp_range_A": [float(old_lengths[mask].min()), float(old_lengths[mask].max())],
            "np_range_A": [float(new_lengths[mask].min()), float(new_lengths[mask].max())],
        }
    # QuickFF stores additional long-range terms in the LAMMPS Bonds section.
    # Only the first eight mm3 bond types are covalent connectivity checks.
    physical_mask = np.array([1 <= int(row[1]) <= 8 for row in bonds])
    report = {
        "source_cif": str(CIF.relative_to(ROOT)),
        "narrow_pore_block": 0,
        "ccdc": 1004911,
        "phase_assignment": "pressure_induced_closed_pore_CP; not_CO2_loaded_NP",
        "candidate": str(args.output.relative_to(ROOT)),
        "atoms": len(candidate),
        "bonds": len(bonds),
        "np_to_quickff_lp_volume_ratio": ratio,
        "covalent_bonds": int(physical_mask.sum()),
        "covalent_bond_length_range_A": [float(new_lengths[physical_mask].min()),
                                         float(new_lengths[physical_mask].max())],
        "covalent_bonds_over_2_5_A": int(np.sum(new_lengths[physical_mask] > 2.5)),
        "atom_pairs_under_0_75_A": int(np.sum(close_i < close_j)),
        "additional_quickff_distance_terms": int((~physical_mask).sum()),
        "bond_types": by_type,
        "force_stability_checked": False,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "bond_types"}, indent=2))
    if report["covalent_bonds_over_2_5_A"] or report["atom_pairs_under_0_75_A"]:
        raise SystemExit("Atom mapping has implausible covalent bonds or atomic overlaps")


if __name__ == "__main__":
    main()
