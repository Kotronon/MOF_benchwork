#!/usr/bin/env python3
"""Single-point uMOF-MH diagnostic for a loaded Stracke snapshot."""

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

SOURCE = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_smallcell_block9_v1/start.extxyz"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_smallcell_block9_mh_probe_v1"
GPA_PER_EV_A3 = 160.21766208


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    source = args.source.resolve()
    atoms = read(source, format="cif" if source.suffix.lower() == ".cif" else "extxyz")
    al_atoms = sum(atom.symbol == "Al" for atom in atoms)
    if al_atoms == 4 and len(atoms) > 76 and (len(atoms) - 76) % 3 == 0:
        host_atoms, co2_molecules = 76, (len(atoms) - 76) // 3
    elif al_atoms == 48 and len(atoms) > 912 and (len(atoms) - 912) % 3 == 0:
        host_atoms, co2_molecules = 912, (len(atoms) - 912) // 3
    else:
        raise ValueError("Expected audited 85-atom crop or 912-host-atom full snapshot")
    if not atoms.pbc.all():
        raise ValueError("Expected a periodic model cell")
    if not CHECKPOINT.is_file():
        parser.error(f"Missing model: {CHECKPOINT}")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Existing MLIP result is preserved: {report_path}")
    atoms.calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                            device=args.device, dtype=args.dtype)
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
        raise ValueError("Non-finite MLIP output")
    result = {
        "status": "exploratory_single_point_not_np_validation",
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model": "uMOF-MH r2scan+d4",
        "device": args.device,
        "dtype": args.dtype,
        "atoms": len(atoms),
        "host_atoms": host_atoms,
        "co2_molecules": co2_molecules,
        "energy_eV": energy,
        "max_atom_force_norm_eV_A": float(np.linalg.norm(forces, axis=1).max()),
        "max_host_force_norm_eV_A": float(np.linalg.norm(forces[:host_atoms], axis=1).max()),
        "max_guest_force_norm_eV_A": float(np.linalg.norm(forces[host_atoms:], axis=1).max()),
        "mean_pressure_GPa": float(-np.trace(stress) / 3 * GPA_PER_EV_A3),
        "stress_GPa": (stress * GPA_PER_EV_A3).tolist(),
        "volume_A3_per_4Al": float(atoms.get_volume() / (al_atoms / 4)),
        "limitations": [
            "A cropped input repeats a thermally disordered block periodically; a full CIF does not.",
            "The MLIP differs from both the published Yaff potential and local QuickFF/TraPPE.",
            "A single point is not a relaxation, finite-temperature simulation or free-energy result.",
        ],
    }
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
