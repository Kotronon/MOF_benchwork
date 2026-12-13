#!/usr/bin/env python3
"""Scale an independent dry NP template to a published CO2-NP model volume.

This changes cell and coordinates uniformly, with QuickFF topology and
coefficients untouched. It creates an exploratory candidate, not an NP phase.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/module_d/mil53_phase_screen/np_candidate_pokora_2024_dft.data"
OUT = ROOT / "outputs/module_D_mil53_co2/np_pokora_2024_scaled_1031_v1"


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-volume", type=float, default=1030.68,
                        help="Å³ per four Al; default is Kurihara et al. 1-CO2 DFT cell")
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    if args.target_volume <= 0:
        parser.error("Target volume must be positive")
    source = SOURCE.read_text(encoding="utf-8")
    current = read(SOURCE, format="lammps-data", atom_style="full").get_volume() / 16
    factor = (args.target_volume / current) ** (1 / 3)
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip().endswith(("xlo xhi", "ylo yhi", "zlo zhi", "xy xz yz")):
            fields = line.split()
            if len(fields) not in (4, 6):
                raise ValueError(f"Unexpected box line: {line!r}")
            numbers = 2 if len(fields) == 4 else 3
            lines[i] = "    " + " ".join(f"{float(x) * factor:.15f}" for x in fields[:numbers]) \
                       + " " + " ".join(fields[numbers:]) + "\n"
    in_atoms = False
    changed = 0
    for i, line in enumerate(lines):
        if line.strip() == "Atoms":
            in_atoms = True
            continue
        if in_atoms and line.strip() == "Bonds":
            break
        if in_atoms and re.match(r"^\s*\d+\s", line):
            left, *comment = line.rstrip("\n").split("#", 1)
            fields = left.split()
            fields[4:7] = [f"{float(x) * factor:.12f}" for x in fields[4:7]]
            lines[i] = "    " + " ".join(fields) + (" #" + comment[0] if comment else "") + "\n"
            changed += 1
    if changed != 1216:
        raise ValueError(f"Expected 1216 scaled atoms; got {changed}")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "candidate.data"
    content = "".join(lines)
    if target.exists() and target.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Existing candidate differs: {target}")
    if not target.exists():
        target.write_text(content, encoding="utf-8")
    new_volume = read(target, format="lammps-data", atom_style="full").get_volume() / 16
    if not np.isclose(new_volume, args.target_volume, rtol=0, atol=1e-8):
        raise ValueError("Scaled candidate has the wrong volume")
    manifest = {
        "status": "exploratory_affine_scaled_dry_np_not_co2_np_validation",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha(SOURCE),
        "candidate": str(target.relative_to(ROOT)),
        "candidate_sha256": sha(target),
        "initial_volume_A3_per_4Al": current,
        "target_volume_A3_per_4Al": args.target_volume,
        "scale_factor_all_cell_vectors_and_atom_positions": factor,
        "reference": "Kurihara et al. 2025 supplementary Table S4, 1-CO2 DFT model volume",
        "limitation": "Volume only is matched; cell shape and atom positions are not the published CO2-NP structure.",
    }
    report = out / "manifest.json"
    report_content = json.dumps(manifest, indent=2) + "\n"
    if report.exists() and report.read_text(encoding="utf-8") != report_content:
        raise FileExistsError(f"Existing manifest differs: {report}")
    if not report.exists():
        report.write_text(report_content, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
