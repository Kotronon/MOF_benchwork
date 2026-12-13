#!/usr/bin/env python3
"""Select CO2 poses from completed classical LP runs, independently of MH."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.io import read, write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/module_d_cause_audit_2026-11-23/energy_poses_classical_selected"
Z_OF_TYPE = {1: 13, 2: 6, 3: 6, 4: 6, 5: 1, 6: 1, 7: 8, 8: 8, 9: 6, 10: 8}


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise FileExistsError(f"Existing selected pose differs: {path}")
    if not path.exists():
        path.write_text(content)


def main() -> None:
    records = []
    for pressure, index in ((5, 0), (7, 1)):
        label = f"rigid__p{index:03d}__seed12345"
        source = (ROOT / "outputs/module_D_mil53_co2/runs/classical_phase_lp_5_7bar_seed12345_v1"
                  / f"jobs/{label}/results/{label}/final.data")
        atoms = read(source, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
        ids = atoms.arrays["id"]
        types = atoms.arrays["type"]
        molecule_ids = atoms.arrays["mol-id"]
        if len(atoms) <= 1216 or not np.array_equal(ids[:1216], np.arange(1, 1217)):
            raise ValueError(f"Unexpected host atom IDs: {source}")
        if np.any(types[:1216] > 8) or np.any(types[1216:] < 9):
            raise ValueError(f"Host/guest atom types are not separated: {source}")
        host = atoms[:1216]
        oxygen_indices = np.where(types[:1216] == 7)[0]
        oxygen_indices = np.concatenate((oxygen_indices, np.where(types[:1216] == 8)[0]))
        scored = []
        for molecule_id in np.unique(molecule_ids[1216:]):
            guest_indices = np.where(molecule_ids == molecule_id)[0]
            if (len(guest_indices) != 3
                    or sorted(types[guest_indices].tolist()) != [9, 10, 10]):
                raise ValueError(f"Unexpected CO2 molecule {molecule_id}: {source}")
            carbon_index = int(guest_indices[types[guest_indices] == 9][0])
            carbon_to_host_O = float(np.min(atoms.get_distances(carbon_index, oxygen_indices, mic=True)))
            guest = atoms[guest_indices]
            guest_co = guest.get_distances(int(np.where(types[guest_indices] == 9)[0][0]),
                                           np.where(types[guest_indices] == 10)[0], mic=True)
            if np.max(np.abs(guest_co - 1.16)) > 0.02:
                raise ValueError(f"Broken CO2 molecule {molecule_id}: {source}")
            scored.append((carbon_to_host_O, int(molecule_id), guest_indices))
        scored.sort(key=lambda row: (row[0], row[1]))
        for rank, item in (("near_host_O", scored[0]),
                           ("median_host_O", scored[len(scored) // 2])):
            distance, molecule_id, indices = item
            guest = atoms[indices]
            prefix = f"classical_p{pressure}bar_{rank}"
            for suffix, structure in (("host", host), ("co2", guest),
                                      ("host_co2", host + guest)):
                target = OUT / f"{prefix}_{suffix}.extxyz"
                with TemporaryDirectory() as temp:
                    temporary = Path(temp) / target.name
                    write(temporary, structure, format="extxyz")
                    write_once(target, temporary.read_text())
            records.append({
                "prefix": prefix, "source": str(source.relative_to(ROOT)),
                "source_sha256": sha256(source.read_bytes()).hexdigest(),
                "guest_molecule_id": molecule_id,
                "nearest_host_O_to_CO2_C_A": distance,
                "cell_volume_A3": float(atoms.get_volume()),
                "selection": "Completed classical rigid-LP final snapshot; nearest and median CO2-C to framework-O distance",
                "energy_definition": "E(host_co2)-E(host)-E(co2), same fixed cell and coordinates",
            })
    write_once(OUT / "manifest.json", json.dumps(records, indent=2) + "\n")
    print(f"Prepared {len(records)} classically selected poses in {OUT}")


if __name__ == "__main__":
    main()
