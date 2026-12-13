#!/usr/bin/env python3
"""Extract one exploratory four-Al cell from a public 300 K loaded snapshot.

The upstream 912-host-atom supercell consists of 2 x 3 x 2 ordered 76-atom
blocks. This crops one block and its local guests, then periodically repeats
it. Thermal disorder means it is a model start, not an exact source replica.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
from ase import Atoms
from ase.geometry import find_mic, get_distances
from ase.io import read, write


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/module_d/stracke_2025_co2_reference/300K/V_1067.33_20.cif"
OUT = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_smallcell_v1"
HOST_UNIT = Counter({"Al": 4, "C": 32, "H": 20, "O": 20})
HOST_ATOMS = 912
REPEATS = np.array([2, 3, 2])
BASE_BIN = np.array([0, 2, 0])


def build(source: Path, block: int = 0) -> tuple[Atoms, dict]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="crystal system 'triclinic'")
        full = read(source, format="cif" if source.suffix.lower() == ".cif" else "extxyz")
    expected_full_host = Counter({element: count * 12 for element, count in HOST_UNIT.items()})
    if len(full) != 1026 or Counter(full[:HOST_ATOMS].get_chemical_symbols()) != expected_full_host:
        raise ValueError("Expected the audited 912-host-atom plus 38-CO2 source CIF")
    for k in range(12):
        if Counter(full[76 * k:76 * (k + 1)].get_chemical_symbols()) != HOST_UNIT:
            raise ValueError(f"Host block {k} does not have the four-Al formula")
    if not 0 <= block < 12:
        raise ValueError("Host block must be 0 through 11")

    frac = full.get_scaled_positions(wrap=True)
    shift = np.rint(((frac[76 * block] - frac[0]) % 1.0) * REPEATS).astype(int)
    cell_bin = (BASE_BIN + shift) % REPEATS
    origin = cell_bin / REPEATS
    carbons = frac[HOST_ATOMS + 1::3]
    selected = np.flatnonzero(np.all(np.floor(carbons * REPEATS).astype(int) == cell_bin, axis=1))
    if len(selected) == 0:
        raise ValueError(f"No guests in selected block {block}")
    indices = list(range(76 * block, 76 * (block + 1)))
    for guest in selected:
        indices.extend([HOST_ATOMS + 3 * guest + 1,
                        HOST_ATOMS + 3 * guest,
                        HOST_ATOMS + 3 * guest + 2])  # C, O, O
    symbols = [full[i].symbol for i in indices]
    small_cell = full.cell.array / REPEATS[:, None]
    small_frac = ((frac[indices] - origin) * REPEATS) % 1.0
    atoms = Atoms(symbols, scaled_positions=small_frac, cell=small_cell, pbc=True)

    bond_lengths = []
    angles = []
    for guest in range(len(selected)):
        c = 76 + 3 * guest
        o1, o2 = c + 1, c + 2
        bond_lengths.extend([float(atoms.get_distance(c, o1, mic=True)),
                             float(atoms.get_distance(c, o2, mic=True))])
        angles.append(float(atoms.get_angle(o1, c, o2, mic=True)))
    _, host_guest = get_distances(atoms[:76].positions, atoms[76:].positions,
                                  cell=atoms.cell, pbc=True)
    _, all_distances = get_distances(atoms.positions, atoms.positions,
                                    cell=atoms.cell, pbc=True)
    np.fill_diagonal(all_distances, np.inf)
    geometry = {
        "host_atoms": 76,
        "host_block_zero_based": block,
        "cell_bin": cell_bin.tolist(),
        "crop_origin_fractional": origin.tolist(),
        "co2_molecules": len(selected),
        "selected_source_guest_indices_zero_based": selected.tolist(),
        "volume_A3_per_4Al": float(atoms.get_volume()),
        "co2_bond_length_range_A": [min(bond_lengths), max(bond_lengths)],
        "oco_angle_range_deg": [min(angles), max(angles)],
        "minimum_host_guest_distance_A": float(host_guest.min()),
        "minimum_interatomic_distance_A": float(all_distances.min()),
    }
    if (geometry["minimum_interatomic_distance_A"] < 0.75
            or min(bond_lengths) < 1.0 or max(bond_lengths) > 1.3
            or min(angles) < 175):
        raise ValueError(f"Implausible extracted small cell: {geometry}")
    return atoms, geometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--scan", action="store_true", help="Print geometry for all 12 source blocks")
    args = parser.parse_args()
    source = args.source.resolve()
    if args.scan:
        scans = []
        for k in range(12):
            try:
                scans.append(build(source, k)[1])
            except ValueError as exc:
                scans.append({"host_block_zero_based": k, "error": str(exc)})
        print(json.dumps(scans, indent=2))
        return
    atoms, geometry = build(source, args.block)
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = out / "start.extxyz"
    if start.exists():
        raise FileExistsError(f"Existing start is preserved: {start}")
    write(start, atoms, format="extxyz")
    report = {
        "status": "exploratory_periodic_crop_not_source_model_replica",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "output_sha256": sha256(start.read_bytes()).hexdigest(),
        "repeats_of_source_supercell": REPEATS.tolist(),
        "crop_origin_fractional": geometry["crop_origin_fractional"],
        "geometry": geometry,
        "limitations": [
            "A single thermally disordered block is repeated periodically.",
            "Only source guests whose carbon is in the selected block are kept.",
            "This is a fixed-loading model start, not a pressure-equilibrated phase.",
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
