#!/usr/bin/env python3
"""Bounded fixed-cell MLIP relaxation of a public loaded MIL-53(Al) snapshot."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import read, write
from ase.optimize import FIRE


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

SOURCE = ROOT / "data/module_d/stracke_2025_co2_reference/300K/V_1067.33_20.cif"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_full_mh_fixed_relax_v1"
GPA_PER_EV_A3 = 160.21766208


def metrics(atoms) -> dict:
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
        raise ValueError("Non-finite MLIP result")
    co2_bonds = []
    co2_angles = []
    for i in range(912, len(atoms), 3):
        if [atoms[j].symbol for j in (i, i + 1, i + 2)] != ["O", "C", "O"]:
            raise ValueError(f"Guest order changed at atom {i}")
        co2_bonds.extend([float(atoms.get_distance(i, i + 1, mic=True)),
                          float(atoms.get_distance(i + 1, i + 2, mic=True))])
        co2_angles.append(float(atoms.get_angle(i, i + 1, i + 2, mic=True)))
    return {
        "energy_eV": energy,
        "max_host_force_norm_eV_A": float(np.linalg.norm(forces[:912], axis=1).max()),
        "max_guest_force_norm_eV_A": float(np.linalg.norm(forces[912:], axis=1).max()),
        "mean_pressure_GPa": float(-np.trace(stress) / 3 * GPA_PER_EV_A3),
        "stress_GPa": (stress * GPA_PER_EV_A3).tolist(),
        "volume_A3_per_4Al": float(atoms.get_volume() / 12),
        "co2_bond_length_range_A": [min(co2_bonds), max(co2_bonds)],
        "oco_angle_range_deg": [min(co2_angles), max(co2_angles)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--fmax", type=float, default=0.2)
    args = parser.parse_args()
    if args.steps <= 0 or args.fmax <= 0:
        parser.error("Steps and fmax must be positive")
    source = args.source.resolve()
    atoms = read(source, format="cif" if source.suffix.lower() == ".cif" else "extxyz")
    if len(atoms) != 1026 or sum(atom.symbol == "Al" for atom in atoms) != 48:
        raise ValueError("Expected full 912-host-atom plus 38-CO2 source structure")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Existing result is preserved: {report_path}")
    atoms.calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                            device=args.device, dtype=args.dtype)
    initial = metrics(atoms)
    write(out / "start.extxyz", atoms, format="extxyz")
    optimizer = FIRE(atoms, logfile=str(out / "fire.log"), maxstep=0.03)
    trajectory = out / "trajectory.extxyz"

    def snapshot() -> None:
        write(trajectory, atoms, format="extxyz", append=True)

    optimizer.attach(snapshot, interval=10)
    converged = bool(optimizer.run(fmax=args.fmax, steps=args.steps))
    final = metrics(atoms)
    write(out / "fixed_cell_final.extxyz", atoms, format="extxyz")
    report = {
        "status": "exploratory_fixed_cell_relaxation_not_np_validation",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model": "uMOF-MH r2scan+d4",
        "device": args.device,
        "dtype": args.dtype,
        "steps": optimizer.nsteps,
        "fmax_target_eV_A": args.fmax,
        "converged_fmax": converged,
        "initial": initial,
        "final": final,
        "limitations": [
            "Zero-temperature relaxation at fixed cell and fixed CO2 count.",
            "uMOF-MH differs from the source Yaff potential and local QuickFF/TraPPE.",
            "No finite-temperature phase stability or free-energy conclusion follows.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(report_path), "steps": optimizer.nsteps,
                      "converged": converged, "initial": initial, "final": final}, indent=2))


if __name__ == "__main__":
    main()
