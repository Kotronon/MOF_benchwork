#!/usr/bin/env python3
"""Map an independent dry MIL-53(Al) NP CIF to existing QuickFF atom IDs.

This creates an exploratory guest-free starting geometry, not a validated
CO2-loaded NP phase. All QuickFF topology and coefficients remain unchanged.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
from ase.calculators.lammps.coordinatetransform import Prism
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, bond_lengths, section_rows  # noqa: E402
from prepare_module_d_mil53_phase_screen import validate_np  # noqa: E402

NP_CIF = ROOT / "data/module_d/mil53_phase_screen/np_reference_pokora_2024_dft.cif"
LP_BRIDGE = ROOT / "data/1004911-1004912.cif"
SOURCE = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
OUTPUT = ROOT / "data/module_d/mil53_phase_screen/np_candidate_pokora_2024_dft.data"
REPORT = ROOT / "data/module_d/mil53_phase_screen/np_candidate_pokora_2024_dft_checks.json"


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--geometry", type=Path, default=NP_CIF,
                        help="38-atom dry NP CIF or 76-host/82-loaded-atom extxyz")
    args = parser.parse_args()
    geometry = args.geometry.resolve()
    narrow = read(geometry)
    large = read(LP_BRIDGE, index=1, format="cif")
    host = read(SOURCE, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    adapter = AseAtomsAdaptor()
    if len(narrow) == 38:
        aligned_input = adapter.get_structure(narrow) * (1, 1, 2)
    elif len(narrow) in (76, 82):
        aligned_input = adapter.get_structure(narrow[:76])
    else:
        raise ValueError("Expected 38 dry NP, 76 host, or 82 host+2CO2 atoms")
    if len(large) != 76 or len(host) != 1216:
        raise ValueError("Unexpected NP, bridge LP, or QuickFF atom count")
    matcher = StructureMatcher(ltol=0.8, stol=0.8, angle_tol=35,
                               primitive_cell=False, scale=True)
    aligned = matcher.get_s2_like_s1(adapter.get_structure(large), aligned_input)
    if aligned is None:
        raise ValueError("Cannot align independent NP cell with reference LP")
    mapped = matcher.get_s2_like_s1(adapter.get_structure(host), aligned * (4, 2, 2))
    if mapped is None or len(mapped) != len(host):
        raise ValueError("Cannot align NP supercell with QuickFF host")
    if any(mapped[i].specie.symbol != host[i].symbol for i in range(len(host))):
        raise ValueError("Atom ID or element mismatch after mapping")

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
    physical = [row for row in bonds if 1 <= int(row[1]) <= 8]
    lengths = bond_lengths(candidate, physical)
    ii, jj, _ = neighbor_list("ijd", candidate, 0.75, self_interaction=False)
    report = {
        "status": "mapped_candidate_geometry_not_co2_np_validation",
        "source_geometry": str(geometry.relative_to(ROOT)) if geometry.is_relative_to(ROOT) else str(geometry),
        "source_sha256": sha(geometry),
        "output": str(args.output.resolve().relative_to(ROOT)) if args.output.resolve().is_relative_to(ROOT) else str(args.output.resolve()),
        "output_sha256": sha(args.output),
        "atoms": len(candidate),
        "quickff_bonds": len(bonds),
        "covalent_bonds": len(physical),
        "volume_A3_per_4Al": float(candidate.get_volume() / 16),
        "volume_ratio_to_quickff_lp": ratio,
        "covalent_bond_range_A": [float(lengths.min()), float(lengths.max())],
        "covalent_bonds_over_2_5_A": int(np.count_nonzero(lengths > 2.5)),
        "atom_pairs_under_0_75_A": int(np.count_nonzero(ii < jj)),
        "force_stability_checked": False,
        "co2_loaded_np_validated": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["covalent_bonds_over_2_5_A"] or report["atom_pairs_under_0_75_A"]:
        raise SystemExit("Mapped geometry has implausible bonds or overlaps")


if __name__ == "__main__":
    main()
