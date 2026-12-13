#!/usr/bin/env python3
"""Audit the exact NIST Boutin 298 K MIL-53(Al)/CO2 reference and units."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from ase.data import atomic_masses, atomic_numbers

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/module_d/mil53_reference/10.1021Jp108710h.isotherm11.json"
OUTPUT = ROOT / "reports/module_d_cause_audit_2026-11-23/nist_reference_audit.json"
URL = "https://raw.githubusercontent.com/NIST-ISODB/isodb-library/master/Library/10.1021jp108710h/10.1021Jp108710h.isotherm11.json"
UNIT_CELL = {"Al": 4, "C": 32, "H": 20, "O": 20}


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    expected = {
        "DOI": "10.1021/Jp108710h", "temperature": 298,
        "pressureUnits": "bar", "adsorptionUnits": "molecules/unitcell",
    }
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError("NIST record metadata differs from the expected 298 K record")
    if source.get("adsorbent", {}).get("name") != "MIL-53(Al)":
        raise ValueError("NIST record is not MIL-53(Al)")
    molar_mass = sum(count * atomic_masses[atomic_numbers[element]]
                     for element, count in UNIT_CELL.items())
    rows = [
        {"pressure_bar": float(point["pressure"]),
         "loading_molecules_per_unit_cell": float(point["total_adsorption"]),
         "loading_mol_per_kg_dry_framework": float(point["total_adsorption"] * 1000 / molar_mass)}
        for point in source["isotherm_data"]
    ]
    if not rows or any(b["pressure_bar"] <= a["pressure_bar"] for a, b in zip(rows, rows[1:])):
        raise ValueError("NIST pressures are empty or not strictly increasing")
    result = {
        "source_url": URL,
        "source_sha256": sha256(SOURCE.read_bytes()).hexdigest(),
        "doi": source["DOI"],
        "temperature_K": source["temperature"],
        "pressure_units": source["pressureUnits"],
        "original_loading_units": source["adsorptionUnits"],
        "unit_cell_formula": UNIT_CELL,
        "dry_unit_cell_molar_mass_g_mol": molar_mass,
        "conversion_mol_per_kg_per_molecule_unit_cell": 1000 / molar_mass,
        "adsorption_basis": "not specified in NIST record",
        "adsorption_or_desorption_branch": source.get("isotherm_type") or "not specified in NIST record",
        "rows": rows,
        "notes": [
            "mol/kg values assume the dry Al4C32H20O20 crystallographic unit cell used for the cited MIL-53(Al) structures.",
            "The NIST record does not identify absolute versus excess loading or adsorption versus desorption branch.",
            "Do not infer phase fractions by fitting this reference and then claim predictive validation against it.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != rendered:
        raise FileExistsError(f"Existing audit differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"{len(rows)} reference points; 5 bar ≈ {min(rows, key=lambda x: abs(x['pressure_bar']-5))['loading_mol_per_kg_dry_framework']:.4f} mol/kg; "
          f"7 bar ≈ {min(rows, key=lambda x: abs(x['pressure_bar']-7))['loading_mol_per_kg_dry_framework']:.4f} mol/kg")
    print(OUTPUT)


if __name__ == "__main__":
    main()
