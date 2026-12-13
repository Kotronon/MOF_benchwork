#!/usr/bin/env python3
"""Screen a published MIL-53(Al) CIF before any QuickFF atom mapping."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ase.io import read


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    args = parser.parse_args()
    structures = read(args.cif, index=":", format="cif")
    results = []
    for block_index, atoms in enumerate(structures):
        counts = Counter(atoms.get_chemical_symbols())
        al = counts.get("Al", 0)
        ratios = ({element: counts.get(element, 0) / al for element in ("C", "H", "O")}
                  if al else None)
        volume = float(atoms.get_volume())
        volume_per_four_al = volume * 4 / al if al else None
        # Dry Al(OH)(BDC) = Al C8 H5 O5. Missing H is reported, never inferred.
        required_heavy_atoms = bool(al and ratios["C"] == 8 and ratios["O"] == 5
                                    and set(counts) <= {"Al", "C", "H", "O"})
        results.append({
            "block_index": block_index,
            "atom_counts": dict(counts),
            "formula_ratios_per_Al": ratios,
            "cell_volume_A3": volume,
            "volume_per_four_Al_A3": volume_per_four_al,
            "cell_lengths_A": [float(x) for x in atoms.cell.lengths()],
            "cell_angles_deg": [float(x) for x in atoms.cell.angles()],
            "dry_framework_heavy_atom_stoichiometry": required_heavy_atoms,
            "hydrogens_complete": bool(ratios and ratios["H"] == 5),
            "near_published_dry_np_volume": bool(volume_per_four_al and 800 < volume_per_four_al < 1000),
        })
    print(json.dumps({"source": str(args.cif.resolve()), "blocks": results,
                      "note": "Screen only: atom mapping, geometry and force stability require separate validation."}, indent=2))
    if not any(item["dry_framework_heavy_atom_stoichiometry"]
               and item["hydrogens_complete"]
               and item["near_published_dry_np_volume"] for item in results):
        raise SystemExit("No complete dry NP block found; inspect chemistry and symmetry.")


if __name__ == "__main__":
    main()
