#!/usr/bin/env python3
"""Bounded zero-K variable-cell test of a loaded Stracke MIL-53(Al) model."""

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
sys.path.insert(0, str(ROOT / "scripts"))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402
from run_module_d_stracke_mh_relax import metrics  # noqa: E402

SOURCE = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_full_mh_fixed_relax_continue_v1/fixed_cell_final.extxyz"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_full_mh_cell5bar_v1"
GPA_PER_EV_A3 = 160.21766208


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--pressure-bar", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--cell-factor", type=float, default=100.0)
    args = parser.parse_args()
    if args.pressure_bar < 0 or min(args.steps, args.fmax, args.cell_factor) <= 0:
        parser.error("Pressure must be nonnegative and steps, fmax, cell factor positive")
    source = args.source.resolve()
    atoms = read(source, format="extxyz")
    if len(atoms) != 1026 or sum(atom.symbol == "Al" for atom in atoms) != 48:
        raise ValueError("Expected the full 912-host-atom plus 38-CO2 source structure")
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
    optimizer = FIRE(filt, logfile=str(out / "fire_cell.log"), maxstep=0.01)
    trajectory = out / "cell_trajectory.extxyz"
    history = out / "cell_history.csv"
    history.write_text("step,volume_A3_per_4Al,max_host_force_eV_A,max_guest_force_eV_A,mean_pressure_GPa\n")

    def snapshot() -> None:
        write(trajectory, atoms, format="extxyz", append=True)
        m = metrics(atoms)
        with history.open("a", encoding="utf-8") as handle:
            handle.write(f"{optimizer.nsteps},{m['volume_A3_per_4Al']:.9f},"
                         f"{m['max_host_force_norm_eV_A']:.9f},"
                         f"{m['max_guest_force_norm_eV_A']:.9f},"
                         f"{m['mean_pressure_GPa']:.9f}\n")

    optimizer.attach(snapshot, interval=10)
    converged = bool(optimizer.run(fmax=args.fmax, steps=args.steps))
    final = metrics(atoms)
    write(out / "cell_final.extxyz", atoms, format="extxyz")
    stress = np.asarray(final["stress_GPa"])
    target_gpa = args.pressure_bar * 1.0e-4
    report = {
        "status": "exploratory_zero_K_variable_cell_not_np_validation",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model": "uMOF-MH r2scan+d4",
        "device": args.device,
        "dtype": args.dtype,
        "pressure_bar": args.pressure_bar,
        "temperature_K": 0,
        "cell_factor": args.cell_factor,
        "steps": optimizer.nsteps,
        "fmax_target_eV_A": args.fmax,
        "converged_filter": converged,
        "max_abs_stress_residual_GPa": float(np.max(np.abs(stress + target_gpa * np.eye(3)))),
        "initial": initial,
        "final": final,
        "limitations": [
            "Zero-K minimization with fixed CO2 count, not finite-temperature phase stability.",
            "ASE filter convergence does not itself establish stress convergence.",
            "uMOF-MH differs from the source Yaff potential and local QuickFF/TraPPE.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(report_path), "steps": optimizer.nsteps,
                      "converged": converged, "stress_residual_GPa": report["max_abs_stress_residual_GPa"],
                      "initial": initial, "final": final}, indent=2))


if __name__ == "__main__":
    main()
