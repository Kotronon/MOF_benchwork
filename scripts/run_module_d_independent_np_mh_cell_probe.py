#!/usr/bin/env python3
"""Relax cell and atoms of the 2-CO2 independent NP candidate with uMOF-MH."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import FIRE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
SOURCE = ROOT / "outputs/module_D_mil53_co2/np_pokora_2024_mh_2co2_1031_relax64_v1/fixed_cell_relaxed.extxyz"
OUT = ROOT / "outputs/module_D_mil53_co2/np_pokora_2024_mh_2co2_cell5bar_v1"
GPA_PER_EV_A3 = 160.21766208


def metrics(atoms) -> dict:
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
        raise ValueError("Non-finite MLIP cell result")
    return {
        "energy_eV": energy,
        "volume_A3_per_4Al": float(atoms.get_volume()),
        "max_atom_force_norm_eV_A": float(np.linalg.norm(forces, axis=1).max()),
        "mean_pressure_GPa": float(-np.trace(stress) / 3 * GPA_PER_EV_A3),
        "stress_GPa": (stress * GPA_PER_EV_A3).tolist(),
        "co2_bonds_A": [[float(atoms.get_distance(76 + 3*i, 77 + 3*i, mic=True)),
                          float(atoms.get_distance(76 + 3*i, 78 + 3*i, mic=True))]
                         for i in range(2)],
        "co2_angles_deg": [float(atoms.get_angle(77 + 3*i, 76 + 3*i, 78 + 3*i, mic=True))
                           for i in range(2)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--pressure-bar", type=float, default=5.0)
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="Periodic 76-host-atom plus 2-CO2 extxyz to continue from")
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--fmax", type=float, default=0.1,
                        help="ASE FrechetCellFilter force threshold in eV/A")
    parser.add_argument("--cell-factor", type=float,
                        help="Scale for cell gradients; ASE defaults to the atom count")
    args = parser.parse_args()
    source = args.source.resolve()
    atoms = read(source, format="extxyz")
    if len(atoms) != 82 or not atoms.pbc.all():
        raise ValueError("Expected periodic 76-host-atom plus 2-CO2 structure")
    if args.pressure_bar < 0 or args.steps <= 0 or args.fmax <= 0 or (args.cell_factor is not None and args.cell_factor <= 0):
        parser.error("Pressure must be nonnegative; steps, fmax and cell factor must be positive")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Existing result is preserved: {report_path}")
    atoms.calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                            device=args.device, dtype=args.dtype)
    initial = metrics(atoms)
    scalar_pressure = args.pressure_bar * 1.0e5 / (GPA_PER_EV_A3 * 1.0e9)
    filt = FrechetCellFilter(atoms, scalar_pressure=scalar_pressure,
                             exp_cell_factor=args.cell_factor)
    optimizer = FIRE(filt, logfile=str(out / "fire_cell.log"), maxstep=0.03)
    trajectory = out / "cell_trajectory.extxyz"
    def snapshot() -> None:
        write(trajectory, atoms, format="extxyz", append=True)
    optimizer.attach(snapshot, interval=10)
    converged = bool(optimizer.run(fmax=args.fmax, steps=args.steps))
    final = metrics(atoms)
    write(out / "final.extxyz", atoms, format="extxyz")
    report = {
        "status": "exploratory_2co2_mh_variable_cell_not_np_validation",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model": "uMOF-MH r2scan+d4",
        "pressure_bar": args.pressure_bar,
        "temperature_K": None,
        "method": "Zero-temperature variable-cell energy minimization with 2 fixed-count CO2; no reservoir",
        "converged_filter": converged,
        "filter_fmax_eV_A": args.fmax,
        "cell_factor": filt.exp_cell_factor,
        "steps": optimizer.nsteps,
        "initial": initial,
        "final": final,
        "trajectory": str(trajectory.relative_to(ROOT)),
        "limitations": [
            "Initial host was uniformly scaled from an independently derived dry NP CIF.",
            "uMOF-MH is an approximate MLIP, not the QuickFF/TraPPE potential used for the isotherm.",
            "This minimization does not establish a finite-temperature phase or free energy.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"converged": converged, "steps": optimizer.nsteps,
                      "initial": initial, "final": final}, indent=2))
    print(report_path)


if __name__ == "__main__":
    main()
