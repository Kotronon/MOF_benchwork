#!/usr/bin/env python3
"""Import and audit the public Stracke/Evans MIL-53(Al)/CO2 snapshots.

Only named files are extracted. The CIFs are published simulation snapshots,
not experimental structures or validated starts for the local force field.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import md5, sha256
import json
from pathlib import Path
import re
import sys
from io import StringIO
from zipfile import ZipFile

import numpy as np
from ase.geometry import find_mic, get_distances
from ase.io import read


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/module_d/stracke_2025_co2_reference"
REPORT = ROOT / "reports/module_d_stracke_reference_2026-12-02/audit.json"
ARCHIVE_MD5 = "409d5ce37fda14ae2bbde4db33d3abd4"
CIFS = (
    "V_911.333_11.cif",
    "V_1067.33_20.cif",
    "V_1362_37.cif",
    "V_1500.66_45.cif",
)
FILES = {
    **{f"5-structure_files/CO2/300K/{name}": f"300K/{name}" for name in CIFS},
    "9-input/CO2/pars.txt": "source_model/pars.txt",
    "9-input/CO2/init_30.chk": "source_model/init_30.chk",
    "9-input/CO2/CO2.chk": "source_model/CO2.chk",
    "9-input/CO2/mcmd.py": "source_model/mcmd.py",
    "8-mcmd_code/mcmd.py": "source_model/osmotic_mcmd/mcmd.py",
    "8-mcmd_code/utilities.py": "source_model/osmotic_mcmd/utilities.py",
}
HOST_FORMULA = Counter({"Al": 48, "C": 384, "H": 240, "O": 240})
HOST_ATOMS = sum(HOST_FORMULA.values())


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def audit_cif(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    # One upstream Open Babel CIF writes all Al sites as "*". Its first 48
    # sites have the same ordering and count as the other three snapshots.
    bad_al = re.findall(r"(?m)^\s*\*\d+\s+\*\s+", raw)
    normalized_path = None
    if bad_al:
        if path.name != "V_1362_37.cif" or len(bad_al) != 48:
            raise ValueError(f"Unexpected unknown atom types in {path}")
        raw = re.sub(
            r"(?m)^(\s*)\*(\d+)(\s+)\*(\s+)",
            lambda match: f"{match[1]}Al{match[2]}{match[3]}Al{match[4]}",
            raw,
        )
        normalized_path = path.parent.parent / "derived" / "V_1362_37_Al_fixed.cif"
        normalized_path.parent.mkdir(parents=True, exist_ok=True)
        if normalized_path.exists() and normalized_path.read_text(encoding="utf-8") != raw:
            raise FileExistsError(f"Existing normalized CIF differs: {normalized_path}")
        if not normalized_path.exists():
            normalized_path.write_text(raw, encoding="utf-8")
    atoms = read(StringIO(raw), format="cif")
    symbols = atoms.get_chemical_symbols()
    host = atoms[:HOST_ATOMS]
    guests = atoms[HOST_ATOMS:]
    if Counter(host.get_chemical_symbols()) != HOST_FORMULA:
        raise ValueError(f"Host stoichiometry or atom order differs in {path}")
    if len(guests) == 0 or len(guests) % 3:
        raise ValueError(f"Expected complete CO2 triples in {path}")
    if any(symbols[i:i + 3] != ["O", "C", "O"]
           for i in range(HOST_ATOMS, len(atoms), 3)):
        raise ValueError(f"Expected O-C-O guest triples in {path}")

    distances = []
    angles = []
    for i in range(0, len(guests), 3):
        o1, c, o2 = guests.positions[i:i + 3]
        vectors, _ = find_mic(np.array([o1 - c, o2 - c]), atoms.cell, pbc=True)
        v1, v2 = vectors
        distances.extend((float(np.linalg.norm(v1)), float(np.linalg.norm(v2))))
        cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    _, host_guest_distances = get_distances(
        host.positions, guests.positions, cell=atoms.cell, pbc=True
    )
    volume = float(atoms.get_volume())
    return {
        "file": str(path.relative_to(ROOT)),
        "sha256": sha(path.read_bytes()),
        "upstream_al_symbol_repairs_for_parsing": len(bad_al),
        "derived_normalized_cif": str(normalized_path.relative_to(ROOT)) if normalized_path else None,
        "derived_normalized_sha256": sha(raw.encode()) if normalized_path else None,
        "host_atoms": HOST_ATOMS,
        "host_formula": dict(HOST_FORMULA),
        "co2_molecules": len(guests) // 3,
        "co2_loading_mol_per_kg_dry_host": 1000.0 * (len(guests) // 3) / float(host.get_masses().sum()),
        "total_atoms": len(atoms),
        "cell_volume_A3": volume,
        "cell_volume_A3_per_4Al": volume / 12,
        "co2_per_4Al": len(guests) / 36,
        "cell_lengths_A": [float(x) for x in atoms.cell.lengths()],
        "cell_angles_deg": [float(x) for x in atoms.cell.angles()],
        "co2_bond_length_range_A": [min(distances), max(distances)],
        "oco_angle_range_deg": [min(angles), max(angles)],
        "minimum_host_guest_distance_A": float(host_guest_distances.min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded Zenodo archive.zip")
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    archive = args.archive.resolve()
    archive_bytes = archive.read_bytes()
    checksum = md5(archive_bytes).hexdigest()
    if checksum != ARCHIVE_MD5:
        raise ValueError(f"Archive MD5 mismatch: {checksum}")

    extracted = []
    with ZipFile(archive) as source:
        for member, relative in FILES.items():
            data = source.read(member)
            target = args.destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise FileExistsError(f"Existing reference file differs: {target}")
            if not target.exists():
                target.write_bytes(data)
            extracted.append({"path": str(target.relative_to(ROOT)), "sha256": sha(data)})

    snapshots = [audit_cif(args.destination / "300K" / name) for name in CIFS]
    result = {
        "status": "public_simulation_snapshots_audited_not_local_model_validated",
        "source": {
            "dataset_doi": "10.5281/zenodo.14241826",
            "paper_doi": "10.1021/acs.jpcc.4c06893",
            "authors": "Konstantin Stracke and Jack D. Evans",
            "license": "CC-BY-4.0",
            "archive_md5": checksum,
        },
        "extracted": extracted,
        "snapshots": snapshots,
        "notes": [
            "300 K simulation snapshots; no pressure or equilibrium claim follows from a single CIF",
            "The source CO2 charges are +0.6512/-0.3256 e; local TraPPE uses +0.7/-0.35 e",
            "Source MC/MD code requires YAFF, molmod and compiled wrappers absent from the local environment",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "snapshots": snapshots}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
