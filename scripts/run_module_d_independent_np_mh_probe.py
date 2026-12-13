#!/usr/bin/env python3
"""Probe a small CO2-loaded independent Al-MIL-53 NP template with uMOF-MH.

The host comes from the dry DFT-optimized Zenodo NP CIF; cell and coordinates
are uniformly scaled to a published CO2-loaded cell volume. This is an
exploratory model candidate, not an experimental or DFT CO2-NP geometry.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.optimize import FIRE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402
from prepare_module_d_loaded_np_probe import place_guests  # noqa: E402

SOURCE = ROOT / "data/module_d/mil53_phase_screen/np_reference_pokora_2024_dft.cif"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/np_pokora_2024_mh_2co2_1031_v1"


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build_start(target_volume: float, guests: int, seed: int,
                host_clearance: float) -> tuple[Atoms, dict]:
    host = read(SOURCE, format="cif") * (1, 1, 2)
    if len(host) != 76 or sum(atom.symbol == "Al" for atom in host) != 4:
        raise ValueError("Expected four-Al dry NP cell")
    factor = (target_volume / host.get_volume()) ** (1 / 3)
    host.set_cell(host.cell.array * factor, scale_atoms=True)
    poses, placement = place_guests(host, guests, 500_000, seed,
                                    host_clearance, 2.4)
    for pose in poses:
        host += Atoms(symbols=["C", "O", "O"], positions=pose)
    host.wrap()
    return host, {
        "target_volume_A3_per_4Al": target_volume,
        "scale_factor": factor,
        "co2_count": guests,
        "random_seed": seed,
        "host_clearance_A": host_clearance,
        "guest_clearance_A": 2.4,
        "placement": placement,
    }


def measures(atoms: Atoms) -> dict:
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
        raise ValueError("Non-finite MLIP result")
    return {
        "energy_eV": energy,
        "max_force_component_eV_A": float(np.abs(forces).max()),
        "max_force_norm_eV_A": float(np.linalg.norm(forces, axis=1).max()),
        "pressure_GPa": float(-np.trace(stress) / 3 * 160.21766208),
        "stress_GPa": (stress * 160.21766208).tolist(),
        "volume_A3_per_4Al": float(atoms.get_volume()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--target-volume", type=float, default=1030.68)
    parser.add_argument("--guests", type=int, default=2)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--host-clearance", type=float, default=2.2)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--relax-fixed-cell", action="store_true")
    args = parser.parse_args()
    for path in (SOURCE, CHECKPOINT):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    atoms, setup = build_start(args.target_volume, args.guests, args.seed,
                               args.host_clearance)
    if args.dry_run:
        print(json.dumps({"status": "input_check_only", "atoms": len(atoms), **setup}, indent=2))
        return
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = out / "start.extxyz"
    if start.exists():
        raise FileExistsError(f"Existing MLIP input is preserved: {start}")
    write(start, atoms, format="extxyz")
    atoms.calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                            device=args.device, dtype=args.dtype)
    initial = measures(atoms)
    report = {
        "status": "exploratory_independent_dry_np_plus_co2_mh_probe",
        "source_cif": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha(SOURCE),
        "checkpoint_sha256": sha(CHECKPOINT),
        "model": "uMOF-MH r2scan+d4",
        "device": args.device,
        "dtype": args.dtype,
        "setup": setup,
        "initial": initial,
        "limitations": [
            "Uniform scaling matches volume only, not the published CO2-NP atom coordinates.",
            "The two inserted CO2 molecules were placed sterically, not equilibrated with a reservoir.",
            "MLIP relaxation is not an independent DFT reference or phase-free-energy calculation.",
        ],
    }
    if args.relax_fixed_cell:
        optimizer = FIRE(atoms, logfile=str(out / "fire.log"), maxstep=0.05)
        converged = bool(optimizer.run(fmax=0.1, steps=500))
        report["fixed_cell_relaxation"] = {
            "converged_fmax_0p1_eV_A": converged,
            "steps": optimizer.nsteps,
            **measures(atoms),
        }
        write(out / "fixed_cell_relaxed.extxyz", atoms, format="extxyz")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"initial": initial,
                      "fixed_cell_relaxation": report.get("fixed_cell_relaxation")}, indent=2))
    print(out / "report.json")


if __name__ == "__main__":
    main()
