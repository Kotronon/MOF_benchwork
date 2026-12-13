#!/usr/bin/env python3
"""Screen rigid MIL-53 NP/LP geometries for random CO2 placement space.

This is a geometric diagnostic, not a GCMC acceptance or stability test.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import read
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_d.mil53 import nonempty, source_sections  # noqa: E402

NP = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"
LP = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
Z_OF_TYPE = {1: 13, 2: 6, 3: 6, 4: 6, 5: 1, 6: 1, 7: 8, 8: 8, 9: 6, 10: 8}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
THRESHOLDS_A = (2.0, 2.5, 3.0)


def atom_identity(path: Path) -> list[tuple[int, int, int]]:
    rows = nonempty(source_sections(path.read_text())["Atoms"])
    return sorted((int(row[0]), int(row[1]), int(row[2])) for row in rows)


def covalent_bonds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = nonempty(source_sections(path.read_text())["Bonds"])
    pairs = np.array([(int(row[2]) - 1, int(row[3]) - 1)
                      for row in rows if 1 <= int(row[1]) <= 8], dtype=int)
    return pairs[:, 0], pairs[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if atom_identity(NP) != atom_identity(LP):
        raise ValueError("NP and LP atom IDs, molecule IDs or types differ")

    np_atoms = read(NP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    lp_atoms = read(LP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    if len(np_atoms) != len(lp_atoms) or np_atoms.get_chemical_symbols() != lp_atoms.get_chemical_symbols():
        raise ValueError("NP and LP atom order or elements differ")
    i, j = covalent_bonds(LP)
    start = np_atoms.get_scaled_positions(wrap=True)
    delta = lp_atoms.get_scaled_positions(wrap=True) - start
    delta -= np.rint(delta)

    rng = np.random.default_rng(args.seed)
    centers = rng.random((args.samples, 3))
    directions = rng.normal(size=(args.samples, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    results = []
    offsets = np.array(list(product((-1, 0, 1), repeat=3)))
    for alpha in ALPHAS:
        cell = (1 - alpha) * np_atoms.cell.array + alpha * lp_atoms.cell.array
        scaled = (start + alpha * delta) % 1
        positions = scaled @ cell
        bond_delta = positions[j] - positions[i]
        bond_fractional = np.linalg.solve(cell.T, bond_delta.T).T
        bond_fractional -= np.rint(bond_fractional)
        bond_lengths = np.linalg.norm(bond_fractional @ cell, axis=1)

        translated = positions[:, None, :] + (offsets @ cell)[None, :, :]
        tree = cKDTree(translated.reshape(-1, 3))
        carbon = centers @ cell
        probes = np.stack((carbon, carbon + 1.16 * directions,
                           carbon - 1.16 * directions), axis=1)
        nearest = tree.query(probes.reshape(-1, 3), workers=-1)[0]
        minimum = nearest.reshape(args.samples, 3).min(axis=1)
        results.append({
            "alpha_np_to_lp": alpha,
            "volume_per_four_al_A3": float(abs(np.linalg.det(cell)) / 16),
            "max_covalent_bond_A": float(bond_lengths.max()),
            "covalent_bonds_over_2p5_A": int(np.count_nonzero(bond_lengths > 2.5)),
            "fraction_minimum_host_distance_over": {
                str(threshold): float(np.mean(minimum > threshold))
                for threshold in THRESHOLDS_A
            },
            "maximum_sampled_minimum_host_distance_A": float(minimum.max()),
        })
    report = {
        "np_input": str(NP.relative_to(ROOT)),
        "lp_input": str(LP.relative_to(ROOT)),
        "samples_per_geometry": args.samples,
        "seed": args.seed,
        "co2_c_o_distance_A": 1.16,
        "method": "Uniform random carbon positions and orientations; minimum of three CO2 atom distances to any periodic framework atom (27 images)",
        "limitation": "A distance threshold is heuristic. No force-field energy, GCMC insertion probability, relaxation, or phase stability is evaluated. Interpolated structures are exploratory and not validated physical phases.",
        "results": results,
    }
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
