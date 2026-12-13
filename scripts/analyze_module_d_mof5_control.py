#!/usr/bin/env python3
"""Compare rigid MOF-5 classical and FLAMES/uMOF-MH absolute CO2 loadings."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "input_json_files/module_d_mof5_control/flames_mh_rigid.json"
CLASSICAL = ROOT / "outputs/module_A_co2_isotherm/runs/tao2022_conventional_seed12345"
REPORT = ROOT / "reports/module_d_mof5_control_v1/comparison.json"


def classical_point(summary: dict, pressure: float) -> dict:
    matches = [row for row in summary["results"] if float(row["pressure_bar"]) == pressure]
    if len(matches) != 1 or matches[0]["seeds"] != [12345]:
        raise ValueError(f"Expected one completed classical point at {pressure:g} bar, seed 12345")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check existing classical data and assets before FLAMES runs")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    framework = ROOT / config["system"]["framework"]["path"]
    classical_framework = CLASSICAL / "data/IRMOF-1.data"
    if sha256(framework.read_bytes()).digest() != sha256(classical_framework.read_bytes()).digest():
        raise ValueError("Classical and FLAMES framework files differ")
    atoms = read(framework, format="lammps-data", atom_style="full",
                 Z_of_type={int(k): int(v) for k, v in config["system"]["framework"]["atomic_number_by_lammps_type"].items()})
    mass_amu = float(sum(atoms.get_masses()))
    classical = json.loads((CLASSICAL / "isotherm_summary.json").read_text(encoding="utf-8"))
    if classical["status"] != "completed":
        raise ValueError("Classical run is incomplete")
    from run_module_d_mil53_flames_umof import config_digest, peng_robinson_phi

    rows = []
    flames_root = ROOT / config["execution"]["output_directory"]
    for pressure in config["conditions"]["reservoir_pressures_bar"]:
        pressure = float(pressure)
        baseline = classical_point(classical, pressure)
        coefficient = peng_robinson_phi(pressure * 100_000.0,
                                         float(config["conditions"]["temperature_K"]),
                                         config["system"]["adsorbate"]["eos"])
        input_path = CLASSICAL / f"inputs/gcmc_{pressure:g}bar.in"
        lammps_input = input_path.read_text(encoding="utf-8")
        import re
        match = re.search(r"\bfugacity_coeff\s+(\S+)", lammps_input)
        if match is None or abs(float(match.group(1)) - coefficient) > 1e-6:
            raise ValueError(f"Classical and FLAMES fugacity coefficients differ at {pressure:g} bar")
        row = {
            "pressure_bar": pressure,
            "temperature_K": float(config["conditions"]["temperature_K"]),
            "seed": 12345,
            "fugacity_coefficient": coefficient,
            "framework_mass_amu": mass_amu,
            "classical_mean_absolute_mol_kg": float(baseline["summary"]["mean_adsorbates"]) * 1000.0 / mass_amu,
            "classical_sample_count": int(baseline["summary"]["sample_count"]),
            "flames_mean_absolute_mol_kg": None,
            "flames_sd_absolute_mol_kg": None,
            "flames_equilibrated_flag": None,
            "flames_equilibration_t0": None,
            "flames_mean_block_end_absolute_mol_kg": None,
            "flames_production_blocks": None,
            "relative_flames_minus_classical": None,
        }
        case = flames_root / f"mh_p{pressure:g}bar_seed12345"
        metadata_path = case / "run_metadata.json"
        samples_path = case / "hybrid_cycle_summary.csv"
        if metadata_path.exists() and samples_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("status") != "pilot_completed_not_convergence_claim"
                    or metadata.get("config_sha256") != config_digest(config)
                    or metadata.get("reservoir_pressure_bar") != pressure
                    or metadata.get("seed") != 12345
                    or abs(float(metadata["fugacity_coefficient"]) - coefficient) > 1e-10):
                raise ValueError(f"FLAMES case metadata does not match: {case}")
            with samples_path.open(newline="", encoding="utf-8") as handle:
                samples = list(csv.DictReader(handle))
            blocks = [sample for sample in samples if sample["block"] != "final_gcmc"]
            if len(blocks) != int(config["pilot"]["hybrid_blocks"]):
                raise ValueError(f"Incomplete FLAMES block series: {case}")
            production = blocks[int(config["pilot"]["discard_blocks"]):]
            values = [int(sample["co2_molecules_at_block_end"]) * 1000.0 / mass_amu
                      for sample in production]
            row["flames_mean_block_end_absolute_mol_kg"] = sum(values) / len(values)
            row["flames_production_blocks"] = len(values)
            result_files = list(case.glob("results_*.json"))
            if len(result_files) != 1:
                raise ValueError(f"Expected one FLAMES results file in {case}")
            raw = json.loads(result_files[0].read_text(encoding="utf-8"))
            uptake = raw["results"]["CO2"]["absolute_uptake"]["mol/kg"]
            row["flames_mean_absolute_mol_kg"] = float(uptake["mean"])
            row["flames_sd_absolute_mol_kg"] = float(uptake["sd"])
            row["flames_equilibrated_flag"] = bool(raw["equilibration"].get("equilibrated", False))
            row["flames_equilibration_t0"] = int(raw["equilibration"]["t0"])
            row["relative_flames_minus_classical"] = (
                row["flames_mean_absolute_mol_kg"] / row["classical_mean_absolute_mol_kg"] - 1.0)
        rows.append(row)
    result = {
        "status": "baseline_checked" if any(row["flames_production_blocks"] is None for row in rows) else "paired_screen_complete",
        "interpretation": "Same rigid host coordinates, CO2 geometry, temperature, pressures, fugacity and absolute mol/kg basis; different UFF/DDEC and uMOF-MH potentials, cutoffs and sampling lengths. Primary FLAMES estimate is its reported post-equilibration absolute mean; block-end mean is a coarse diagnostic. Neither establishes cross-model convergence.",
        "classical_source": str(CLASSICAL.relative_to(ROOT)),
        "framework_sha256": sha256(framework.read_bytes()).hexdigest(),
        "rows": rows,
    }
    print(json.dumps(result, indent=2))
    if not args.check and result["status"] != "paired_screen_complete":
        raise SystemExit("FLAMES results are not complete; use --check for the prepared baseline")
    if not args.check:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
