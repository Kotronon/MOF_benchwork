#!/usr/bin/env python3
"""Extract fixed MIL-53(Al)/CO2 single-point geometries from archived MH runs."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/module_d_cause_audit_2026-11-23/energy_poses"


def read_flames_xyz(path: Path) -> tuple[Atoms, int]:
    # The archived FLAMES extxyz has unquoted bond fields; ASE cannot parse its
    # extra properties. The first four atom columns and Lattice are unambiguous.
    with path.open(encoding="utf-8") as handle:
        count = int(handle.readline())
        header = handle.readline()
        match = re.search(r'Lattice="([^"]+)"', header)
        if match is None:
            raise ValueError(f"Missing lattice: {path}")
        cell = np.array([float(x) for x in match.group(1).split()]).reshape(3, 3)
        rows = [handle.readline().split() for _ in range(count)]
    if len(rows) != count or any(len(row) < 4 for row in rows):
        raise ValueError(f"Incomplete coordinates: {path}")
    atoms = Atoms([row[0] for row in rows],
                  positions=[[float(x) for x in row[1:4]] for row in rows],
                  cell=cell, pbc=True)
    if len(atoms) < 1219 or (len(atoms) - 1216) % 3:
        raise ValueError(f"Unexpected host/guest atom count: {path}")
    if any(atoms[i:i + 3].get_chemical_formula() != "CO2"
           for i in range(1216, len(atoms), 3)):
        raise ValueError(f"Guest ordering is not consecutive CO2: {path}")
    return atoms, (len(atoms) - 1216) // 3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for pressure in (5, 7):
        source = (ROOT / "outputs/module_D_mil53_co2/flames_umof_hybrid_mh_gpu_float32_v1"
                  / f"mh_p{pressure}bar_seed12345/final_structure.extxyz")
        atoms, n_guest = read_flames_xyz(source)
        host = atoms[:1216]
        host_oxygens = [i for i, symbol in enumerate(host.get_chemical_symbols()) if symbol == "O"]
        distances = []
        for i in range(n_guest):
            guest = atoms[1216 + 3 * i:1219 + 3 * i]
            carbon = next(j for j, symbol in enumerate(guest.get_chemical_symbols()) if symbol == "C")
            d = atoms.get_distances(1216 + 3 * i + carbon, host_oxygens, mic=True)
            distances.append(float(np.min(d)))
        order = sorted(range(n_guest), key=lambda i: distances[i])
        for rank, index in (("near_host_O", order[0]), ("median_host_O", order[len(order) // 2])):
            guest = atoms[1216 + 3 * index:1219 + 3 * index]
            prefix = f"mh_p{pressure}bar_{rank}"
            for suffix, structure in (("host", host), ("co2", guest),
                                      ("host_co2", host + guest)):
                target = OUT / f"{prefix}_{suffix}.extxyz"
                write(target, structure, format="extxyz")
            records.append({"prefix": prefix, "source": str(source.relative_to(ROOT)),
                            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                            "guest_index_zero_based": index,
                            "nearest_host_O_to_CO2_C_A": distances[index],
                            "cell_volume_A3": float(atoms.get_volume()),
                            "energy_definition": "E(host_co2) - E(host) - E(co2), same fixed cell and coordinates"})
    (OUT / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Prepared {len(records)} fixed poses in {OUT}")


if __name__ == "__main__":
    main()
