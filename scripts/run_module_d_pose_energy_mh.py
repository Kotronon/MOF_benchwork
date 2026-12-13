#!/usr/bin/env python3
"""Evaluate the same four fixed MIL-53/CO2 poses with uMOF-MH."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from ase.io import read
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

POSES = ROOT / "reports/module_d_cause_audit_2026-11-23/energy_poses"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
DEFAULT_OUT = ROOT / "reports/module_d_cause_audit_2026-11-23/pose_energy_mh.json"
EV_TO_KCAL_MOL = 23.060547830619


def load_poses(poses: Path) -> list[dict]:
    records = json.loads((poses / "manifest.json").read_text())
    for record in records:
        prefix = record["prefix"]
        paths = {part: poses / f"{prefix}_{part}.extxyz"
                 for part in ("host", "co2", "host_co2")}
        atoms = {part: read(path) for part, path in paths.items()}
        if [len(atoms[part]) for part in paths] != [1216, 3, 1219]:
            raise ValueError(f"Unexpected atom counts: {prefix}")
        if not np.array_equal(atoms["host"].positions, atoms["host_co2"].positions[:1216]):
            raise ValueError(f"Host positions differ: {prefix}")
        if not np.array_equal(atoms["co2"].positions, atoms["host_co2"].positions[1216:]):
            raise ValueError(f"CO2 positions differ: {prefix}")
        if any(not np.array_equal(atoms[part].cell.array, atoms["host_co2"].cell.array)
               for part in paths):
            raise ValueError(f"Cell mismatch: {prefix}")
        record["paths"] = paths
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--poses", type=Path, default=POSES,
                        help="Directory with pose manifest and host/CO2/complex extxyz triplets")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without loading MACE")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    records = load_poses(args.poses.resolve())
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if args.dry_run:
        print(f"Validated {len(records)} host/CO2/complex triplets and checkpoint presence")
        return
    if args.output.exists():
        raise FileExistsError(f"Existing result is preserved: {args.output}")
    calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                      device=args.device, dtype=args.dtype)
    results = []
    for record in records:
        energies = {}
        hashes = {}
        for part, path in record["paths"].items():
            atoms = read(path)
            atoms.calc = calc
            energies[part] = float(atoms.get_potential_energy())
            hashes[part] = sha256(path.read_bytes()).hexdigest()
        interaction = energies["host_co2"] - energies["host"] - energies["co2"]
        results.append({
            "prefix": record["prefix"],
            "source_sha256": hashes,
            "energy_eV": energies,
            "interaction_eV_per_CO2": interaction,
            "interaction_kcal_per_mol_CO2": interaction * EV_TO_KCAL_MOL,
        })
        print(f"{record['prefix']}: {interaction * EV_TO_KCAL_MOL:.6f} kcal/mol")
    output = {
        "model": "uMOF-MH", "head": "r2scan+d4", "dtype": args.dtype,
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "device": args.device,
        "method": "E(host+CO2)-E(host)-E(CO2), fixed coordinates and identical periodic cell",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
