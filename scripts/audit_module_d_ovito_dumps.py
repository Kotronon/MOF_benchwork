#!/usr/bin/env python3
"""Check real LAMMPS trajectory dumps prepared for OVITO viewing."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NARROW = ROOT / "outputs/module_D_mil53_co2/ovito_narrow_exploratory_2ps_v1"
LP = ROOT / "outputs/module_D_mil53_co2/runs/classical_phase_lp_5_7bar_seed12345_v1/jobs/rigid__p000__seed12345/results/rigid__p000__seed12345"
OUTPUT = ROOT / "reports/module_d_cause_audit_2026-11-23/ovito_actual_trajectories.json"


def scan(path: Path, *, fixed_guests: int | None = None) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    timesteps, atom_counts, guest_counts, columns = [], [], [], None
    digest = sha256()
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
    with path.open(encoding="utf-8") as handle:
        while line := handle.readline():
            if line.strip() != "ITEM: TIMESTEP":
                raise ValueError(f"Unexpected dump header in {path}: {line!r}")
            step = int(handle.readline())
            if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("Missing atom-count header")
            count = int(handle.readline())
            box_header = handle.readline()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Missing box-bounds header")
            for _ in range(3):
                bounds = [float(v) for v in handle.readline().split()]
                if len(bounds) not in (2, 3) or not all(map(math.isfinite, bounds)):
                    raise ValueError("Invalid box bounds")
            header = handle.readline().split()
            if header[:2] != ["ITEM:", "ATOMS"]:
                raise ValueError("Missing atom-column header")
            frame_columns = header[2:]
            if columns is None:
                columns = frame_columns
                for key in ("id", "mol", "type", "x", "y", "z", "ix", "iy", "iz"):
                    if key not in columns:
                        raise ValueError(f"Missing OVITO column {key}")
            elif columns != frame_columns:
                raise ValueError("Atom columns changed between frames")
            type_index = columns.index("type")
            id_index = columns.index("id")
            ids = set()
            guests = 0
            for _ in range(count):
                fields = handle.readline().split()
                if len(fields) != len(columns):
                    raise ValueError("Truncated or malformed atom row")
                atom_id = int(fields[id_index])
                if atom_id in ids:
                    raise ValueError("Duplicate atom ID in frame")
                ids.add(atom_id)
                atom_type = int(fields[type_index])
                if atom_type in (9, 10):
                    guests += 1
                elif not 1 <= atom_type <= 8:
                    raise ValueError(f"Unexpected atom type {atom_type}")
                if not all(math.isfinite(float(fields[columns.index(key)]))
                           for key in ("x", "y", "z")):
                    raise ValueError("Non-finite atom coordinate")
            if count != 1216 + guests or guests % 3:
                raise ValueError("Framework or CO2 atom count is inconsistent")
            molecules = guests // 3
            if fixed_guests is not None and molecules != fixed_guests:
                raise ValueError("Fixed-occupancy run changed its guest count")
            if timesteps and step <= timesteps[-1]:
                raise ValueError("Timesteps are not strictly increasing")
            timesteps.append(step)
            atom_counts.append(count)
            guest_counts.append(molecules)
    if not timesteps:
        raise ValueError("Dump has no frames")
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": digest.hexdigest(),
        "frames": len(timesteps),
        "first_step": timesteps[0],
        "last_step": timesteps[-1],
        "atom_count_range": [min(atom_counts), max(atom_counts)],
        "co2_molecule_count_range": [min(guest_counts), max(guest_counts)],
        "columns": columns,
    }


def main() -> None:
    narrow_manifest = json.loads((NARROW / "manifest.json").read_text())
    narrow_log = (NARROW / "trajectory.log").read_text()
    if "ERROR:" in narrow_log or "write_data trajectory_final.data" not in narrow_log:
        raise ValueError("Exploratory NPT trajectory did not complete")
    narrow = scan(NARROW / "trajectory.lammpstrj", fixed_guests=16)
    if narrow["frames"] != narrow_manifest["expected_dump_frames"]:
        raise ValueError("Narrow trajectory frame count differs from manifest")
    if narrow["first_step"] != 0 or narrow["last_step"] != narrow_manifest["steps"]:
        raise ValueError("Narrow trajectory time range differs from manifest")
    lp = scan(LP / "trajectory.lammpstrj")
    report = {
        "status": "real_lammps_dumps_checked_no_validated_np_lp_coexistence",
        "narrow_exploratory_npt_5bar": narrow,
        "lp_rigid_gcmc_5bar": lp,
        "notes": [
            "Both dumps are actual LAMMPS trajectories, but they are independent simulations.",
            "The narrow branch is a CP-to-LP-derived fixed-occupancy model and is not a validated CO2-NP phase.",
            "A side-by-side OVITO rendering must not be presented as coexistence in one crystal.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
