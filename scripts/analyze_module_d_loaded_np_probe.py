#!/usr/bin/env python3
"""Audit the exploratory CO2-loaded narrow-cell force and NPT probes."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from ase.geometry import find_mic
from ase.io import read
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, section_rows  # noqa: E402

DEFAULT_DIR = ROOT / "outputs/module_D_mil53_co2/loaded_np_seed_probe_clearance250_v1"
DEFAULT_REPORT = ROOT / "reports/module_d_cause_audit_2026-11-23/loaded_np_seed_probe.json"


def thermo_rows(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.split()[:2] == ["Step", "Temp"]]
    if not starts:
        raise ValueError(f"No temperature/pressure thermo table in {path}")
    start = starts[-1]
    names = lines[start].split()
    rows = []
    for line in lines[start + 1:]:
        parts = line.split()
        if len(parts) != len(names) or not re.fullmatch(r"\d+", parts[0]):
            break
        row = dict(zip(names, (float(value) for value in parts)))
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"Non-finite thermo row in {path}")
        rows.append(row)
    if len(rows) < 2:
        raise ValueError(f"Insufficient thermo history in {path}")
    return rows


def bond_lengths(atoms, pairs: np.ndarray) -> np.ndarray:
    delta = atoms.positions[pairs[:, 1]] - atoms.positions[pairs[:, 0]]
    return find_mic(delta, atoms.cell, pbc=True)[1]


def guest_geometry(atoms, first_id: int = 1217) -> dict:
    guest_count = (len(atoms) - first_id + 1) // 3
    if len(atoms) != first_id - 1 + 3 * guest_count:
        raise ValueError("Guest atom count is not divisible by three")
    co_lengths, oco_angles = [], []
    for atom_id in range(first_id, len(atoms) + 1, 3):
        c = atom_id - 1
        if [atoms[i].symbol for i in (c, c + 1, c + 2)] != ["C", "O", "O"]:
            raise ValueError(f"Guest ordering differs at atom ID {atom_id}")
        vectors = atoms.positions[[c + 1, c + 2]] - atoms.positions[c]
        vectors = find_mic(vectors, atoms.cell, pbc=True)[0]
        lengths = np.linalg.norm(vectors, axis=1)
        co_lengths.extend(lengths.tolist())
        cosine = np.dot(vectors[0], vectors[1]) / np.prod(lengths)
        oco_angles.append(math.degrees(math.acos(float(np.clip(cosine, -1, 1)))))
    return {
        "guest_count": guest_count,
        "co_bond_length_range_A": [min(co_lengths), max(co_lengths)],
        "oco_angle_range_deg": [min(oco_angles), max(oco_angles)],
    }


def minimum_host_guest_distance(atoms, host_count: int = 1216) -> float:
    cell = np.asarray(atoms.cell.array)
    host = atoms.positions[:host_count]
    guest = atoms.positions[host_count:]
    translations = np.array([[i, j, k] for i in (-1, 0, 1)
                             for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ cell
    images = (host[None, :, :] + translations[:, None, :]).reshape((-1, 3))
    return float(cKDTree(images).query(guest, k=1)[0].min())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    directory = args.directory.resolve()
    required = {name: directory / name for name in (
        "manifest.json", "loaded_start.data", "guest_shakedown.data",
        "loaded_npt_0p25ps.data", "singlepoint.log", "guest_shakedown.log",
        "loaded_npt_with_images.log",
    )}
    for name, path in required.items():
        if not path.is_file():
            parser.error(f"Missing {name}: {path}")
    manifest = json.loads(required["manifest.json"].read_text())
    if manifest["loaded_start_sha256"] != sha256(required["loaded_start.data"].read_bytes()).hexdigest():
        raise ValueError("Loaded-start data hash differs from preparation manifest")
    initial = read(required["loaded_start.data"], format="lammps-data",
                   atom_style="full", Z_of_type=Z_OF_TYPE)
    final = read(required["loaded_npt_0p25ps.data"], format="lammps-data",
                 atom_style="full", Z_of_type=Z_OF_TYPE)
    if len(initial) != len(final) or len(initial) != 1216 + 3 * manifest["guest_count"]:
        raise ValueError("Unexpected atom count")
    bonds = section_rows(required["loaded_start.data"].read_text(), "Bonds")
    covalent = np.array([[int(row[2]) - 1, int(row[3]) - 1]
                         for row in bonds if 1 <= int(row[1]) <= 8], dtype=int)
    initial_bonds = bond_lengths(initial, covalent)
    final_bonds = bond_lengths(final, covalent)
    md = thermo_rows(required["loaded_npt_with_images.log"])
    if md[0]["Step"] != 0 or md[-1]["Step"] != 1000:
        raise ValueError("NPT probe did not complete 1000 steps")
    initial_gas = guest_geometry(initial)
    final_gas = guest_geometry(final)
    report = {
        "status": "exploratory_loaded_seed_not_validated_np",
        "phase_source": manifest["source_phase_path"],
        "source_sha256": manifest["source_sha256"],
        "guest_count": manifest["guest_count"],
        "guests_per_4Al_cell": manifest["guests_per_4Al_cell"],
        "placement": manifest["placement"],
        "initial_geometry": {
            "volume_A3_per_4Al": float(initial.get_volume() / 16),
            "min_host_guest_distance_A": minimum_host_guest_distance(initial),
            "max_covalent_host_bond_A": float(initial_bonds.max()),
            "covalent_host_bonds_over_2_5_A": int((initial_bonds > 2.5).sum()),
            **initial_gas,
        },
        "npt_probe": {
            "temperature_target_K": 298,
            "external_pressure_bar": 5.0,
            "steps": 1000,
            "timestep_fs": 0.25,
            "duration_ps": 0.25,
            "initial_thermo": md[0],
            "final_thermo": md[-1],
            "maximum_volume_A3_per_4Al": max(row["Volume"] for row in md) / 16,
            "minimum_volume_A3_per_4Al": min(row["Volume"] for row in md) / 16,
            "final_volume_A3_per_4Al": float(final.get_volume() / 16),
            "maximum_fmax_kcal_mol_A": max(row["Fmax"] for row in md),
            "final_normal_stress_spread_atm": max(md[-1][key] for key in ("Pxx", "Pyy", "Pzz"))
                                              - min(md[-1][key] for key in ("Pxx", "Pyy", "Pzz")),
        },
        "final_geometry": {
            "min_host_guest_distance_A": minimum_host_guest_distance(final),
            "max_covalent_host_bond_A": float(final_bonds.max()),
            "covalent_host_bonds_over_2_5_A": int((final_bonds > 2.5).sum()),
            **final_gas,
        },
        "limitations": [
            "The host source is a fixed-cell relaxed CP-to-LP interpolation, not an independent CO2-loaded NP structure.",
            "One randomly seeded occupancy and 0.25 ps are insufficient for adsorption or phase equilibrium.",
            "Large forces and anisotropic stress preclude using this endpoint as np_validated.data.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
