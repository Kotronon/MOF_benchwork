#!/usr/bin/env python3
"""Single-point uMOF-MH forces and stress on dry MIL-53 LP/NP candidates."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
STRUCTURES = {
    "lp_dry_quickff_start": ROOT / "data/module_d/mil53_co2_pilot/dry.data",
    "np_dry_ccdc_candidate": ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data",
}
OUTPUT = ROOT / "reports/module_d_opening_audit_2026-11-28/dry_phase_mh_force_probe.json"
Z_OF_TYPE = {1: 13, 2: 6, 3: 6, 4: 6, 5: 1, 6: 1, 7: 8, 8: 8, 9: 6, 10: 8}
EV_A3_TO_GPA = 160.21766208


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--np-path", type=Path, default=STRUCTURES["np_dry_ccdc_candidate"])
    parser.add_argument("--only-np", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.np_path = args.np_path.resolve()
    structures = {"np_dry_oh_probe" if args.np_path != STRUCTURES["np_dry_ccdc_candidate"]
                  else "np_dry_ccdc_candidate": args.np_path}
    if not args.only_np:
        structures = {"lp_dry_quickff_start": STRUCTURES["lp_dry_quickff_start"], **structures}
    for path in (CHECKPOINT, *structures.values()):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    if args.dry_run:
        for label, path in structures.items():
            atoms = read(path, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
            if len(atoms) != 1216 or not atoms.pbc.all():
                parser.error(f"Invalid dry structure: {label}")
            print(f"{label}: {len(atoms)} atoms, {atoms.get_volume():.3f} Å³")
        return
    if args.output.exists():
        parser.error(f"Existing result is preserved: {args.output}")
    calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                      device=args.device, dtype=args.dtype)
    rows = []
    for label, path in structures.items():
        atoms = read(path, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
        if len(atoms) != 1216 or not atoms.pbc.all():
            raise ValueError(f"Invalid dry structure: {label}")
        atoms.calc = calc
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=float)
        stress = np.asarray(atoms.get_stress(voigt=False), dtype=float) * EV_A3_TO_GPA
        if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
            raise ValueError(f"Non-finite model result: {label}")
        force_norms = np.linalg.norm(forces, axis=1)
        strongest = np.argsort(force_norms)[-8:][::-1]
        rows.append({
            "label": label,
            "source": str(path.relative_to(ROOT)),
            "source_sha256": sha256(path.read_bytes()).hexdigest(),
            "volume_A3": float(atoms.get_volume()),
            "energy_eV": energy,
            "max_force_component_eV_A": float(np.abs(forces).max()),
            "max_force_norm_eV_A": float(force_norms.max()),
            "force_frobenius_norm_eV_A": float(np.linalg.norm(forces)),
            "strongest_force_atoms": [
                {"atom_id": int(index) + 1, "element": atoms[index].symbol,
                 "force_norm_eV_A": float(force_norms[index])}
                for index in strongest
            ],
            "stress_GPa": stress.tolist(),
            "mean_pressure_GPa": float(-np.trace(stress) / 3),
        })
        print(f"{label}: max |F|={rows[-1]['max_force_norm_eV_A']:.4f} eV/Å, "
              f"mean pressure={rows[-1]['mean_pressure_GPa']:.4f} GPa", flush=True)
    result = {
        "model": "uMOF-MH", "head": "r2scan+d4", "dtype": args.dtype,
        "device": args.device,
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "method": "Dry fixed-coordinate/cell single points; no phase free energies or relaxation",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
