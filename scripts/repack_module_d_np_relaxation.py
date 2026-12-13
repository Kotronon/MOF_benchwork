#!/usr/bin/env python3
"""Put LAMMPS-relaxed coordinates into the original QuickFF data topology."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_d.mil53 import nonempty, source_sections  # noqa: E402

SOURCE = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relaxed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="Original QuickFF data file whose coefficients are retained")
    args = parser.parse_args()
    original = args.source.read_text(encoding="utf-8")
    relaxed = args.relaxed.read_text(encoding="utf-8")
    source = source_sections(original)
    target = source_sections(relaxed)
    for section in ("Bonds", "Angles", "Dihedrals", "Impropers"):
        source_items = Counter(tuple(row[1:]) for row in nonempty(source[section]))
        target_items = Counter(tuple(row[1:]) for row in nonempty(target[section]))
        if source_items != target_items:
            raise ValueError(f"LAMMPS output changed {section} connectivity")
    source_atoms = {int(row[0]): row for row in nonempty(source["Atoms"])}
    target_atoms = {int(row[0]): row for row in nonempty(target["Atoms"])}
    if source_atoms.keys() != target_atoms.keys():
        raise ValueError("LAMMPS output changed atom IDs")
    for atom_id in source_atoms:
        left, right = source_atoms[atom_id], target_atoms[atom_id]
        if left[1:3] != right[1:3] or abs(float(left[3]) - float(right[3])) > 1e-8:
            raise ValueError(f"LAMMPS output changed atom identity {atom_id}")

    lines = original.splitlines(keepends=True)
    for name in ("xlo xhi", "ylo yhi", "zlo zhi", "xy xz yz"):
        pattern = re.compile(rf"(?m)^\s*[^\n]*\s+{re.escape(name)}\s*$")
        match = pattern.search(relaxed)
        if match is None:
            raise ValueError(f"Missing relaxed box field {name}")
        indices = [i for i, line in enumerate(lines) if line.strip().endswith(name)]
        if len(indices) != 1:
            raise ValueError(f"Missing original box field {name}")
        lines[indices[0]] = match.group(0).strip() + "\n"
    in_atoms = False
    updated = 0
    for i, line in enumerate(lines):
        if line.strip() == "Atoms":
            in_atoms = True
            continue
        if in_atoms and line.strip() == "Bonds":
            break
        if in_atoms and line.strip() and line.lstrip()[0].isdigit():
            fields = line.split("#", 1)[0].split()
            atom_id = int(fields[0])
            fields[4:7] = target_atoms[atom_id][4:7]
            lines[i] = "    " + " ".join(fields) + "\n"
            updated += 1
    if updated != len(source_atoms):
        raise ValueError("Not all atom coordinates were replaced")
    output = "".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != output:
        raise FileExistsError(f"Existing repacked structure differs: {args.output}")
    if not args.output.exists():
        args.output.write_text(output, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
