#!/usr/bin/env python3
"""Compare fixed-pose QuickFF/TraPPE and uMOF-MH interaction energies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL = ROOT / "outputs/module_D_mil53_co2/pose_energy_classical_v1"
MH = ROOT / "reports/module_d_cause_audit_2026-11-23/pose_energy_mh.json"
OUT = ROOT / "reports/module_d_cause_audit_2026-11-23/pose_energy_comparison.json"
PATTERN = re.compile(r"CROSS_KCAL_PER_MOL\s+([-+0-9.eE]+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classical", type=Path, default=CLASSICAL)
    parser.add_argument("--mh", type=Path, default=MH)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.mh.is_file():
        parser.error(
            f"MH result is missing: {args.mh}. Run "
            "'python3 scripts/run_module_d_pose_energy_mh.py --device cuda' first "
            "(or pass --mh PATH)."
        )
    manifest = json.loads((args.classical / "manifest.json").read_text())
    ml = json.loads(args.mh.read_text())
    mh_by_prefix = {row["prefix"]: row for row in ml["results"]}
    expected_prefixes = {record["prefix"] for record in manifest}
    if (len(mh_by_prefix) != len(ml["results"])
            or set(mh_by_prefix) != expected_prefixes):
        raise ValueError("MH results do not match the prepared classical poses")
    rows = []
    for record in manifest:
        prefix = record["prefix"]
        log = args.classical / prefix / "cross_energy.log"
        log_text = log.read_text()
        matches = PATTERN.findall(log_text)
        if len(matches) != 1:
            errors = [line.strip() for line in log_text.splitlines() if re.search(r"\bERROR\b", line)]
            detail = f"; LAMMPS reported: {errors[-1]}" if errors else ""
            raise ValueError(
                f"Expected exactly one classical cross energy in {log}; found {len(matches)}{detail}"
            )
        classical = float(matches[0])
        mh_row = mh_by_prefix[prefix]
        if record["source_pose_sha256"] != mh_row["source_sha256"]["host_co2"]:
            raise ValueError(f"Classical and MH source poses differ: {prefix}")
        mh = float(mh_row["interaction_kcal_per_mol_CO2"])
        rows.append({"prefix": prefix, "classical_kcal_per_mol_CO2": classical,
                     "mh_kcal_per_mol_CO2": mh,
                     "mh_minus_classical_kcal_per_mol_CO2": mh - classical})
    result = {
        "method": "Identical fixed periodic host and CO2 geometry. Classical: LAMMPS group/group cross pair plus long-range kspace. MH: E(complex)-E(host)-E(CO2).",
        "limitation": "Model interaction differences do not establish an experimental reference or adsorption equilibrium; the host geometries are loaded MH endpoints, not validated dry phases.",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(f"{row['prefix']}: classical={row['classical_kcal_per_mol_CO2']:.5f}, "
              f"MH={row['mh_kcal_per_mol_CO2']:.5f}, "
              f"delta={row['mh_minus_classical_kcal_per_mol_CO2']:+.5f} kcal/mol")
    print(args.output)


if __name__ == "__main__":
    main()
