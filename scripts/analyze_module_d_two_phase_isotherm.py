#!/usr/bin/env python3
"""Compare rigid LP with the pressure-induced CP geometry from CCDC 1004911."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/module_D_mil53_co2/runs"
DEFAULT_LP = RUNS / "classical_phase_lp_5_7bar_seed12345_v1"
DEFAULT_CP = RUNS / "classical_np_rigid_cif1004911_5_7bar_seed12345_v1"
DEFAULT_OUTPUT = ROOT / "reports/module_d_cause_audit_2026-11-23/lp_cp_geometry_diagnostic.json"


def read_branch(directory: Path) -> dict:
    path = directory / "evaluation/module_d_report.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        plan_path = directory / "module_d_plan.json"
        if not plan_path.is_file():
            raise FileNotFoundError(f"Missing branch plan: {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        cases = []
        potential = None
        for case in plan["cases"]:
            if case["variant"] != "rigid":
                continue
            job = directory / "jobs" / case["case_id"]
            status_path = job / "results/status.json"
            job_report_path = job / "evaluation/module_d_report.json"
            if not status_path.is_file() or not job_report_path.is_file():
                raise FileNotFoundError(f"Missing completed rigid case: {job}")
            status = json.loads(status_path.read_text(encoding="utf-8"))
            job_report = json.loads(job_report_path.read_text(encoding="utf-8"))
            if status.get("status") != "complete" or job_report.get("status") != "complete":
                raise ValueError(f"Incomplete rigid case: {job}")
            if len(job_report.get("cases", [])) != 1 or job_report["cases"][0]["case_id"] != case["case_id"]:
                raise ValueError(f"Case report does not match plan: {job}")
            if potential is not None and potential != job_report.get("potential"):
                raise ValueError(f"Potential differs within branch: {job}")
            potential = job_report.get("potential")
            cases.extend(job_report["cases"])
        report = {"status": "complete", "potential": potential, "cases": cases}
    if report.get("status") != "complete" or not report.get("cases"):
        raise ValueError(f"Incomplete branch report: {path}")
    cases = report["cases"]
    if any(not case.get("complete") or case.get("variant") != "rigid" for case in cases):
        raise ValueError(f"Expected only complete rigid cases: {path}")
    if len({(case["pressure_bar"], case["seed"]) for case in cases}) != len(cases):
        raise ValueError(f"Duplicate pressure/seed pair: {path}")
    return report


def pair_branches(lp: dict, cp: dict) -> dict:
    if lp.get("potential") != cp.get("potential"):
        raise ValueError("LP and CP reports use different potential definitions")
    lp_cases = {(case["pressure_bar"], case["seed"]): case for case in lp["cases"]}
    cp_cases = {(case["pressure_bar"], case["seed"]): case for case in cp["cases"]}
    if lp_cases.keys() != cp_cases.keys():
        raise ValueError("LP and CP reports have different pressure/seed pairs")
    rows = []
    for key in sorted(lp_cases):
        a, b = lp_cases[key], cp_cases[key]
        for field in ("temperature_K", "fugacity_bar", "expected_cycles", "retained_cycles"):
            if not math.isclose(float(a[field]), float(b[field]), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"LP/CP mismatch at {key}: {field}")
        lp_uptake = float(a["mean_uptake_mol_kg"])
        cp_uptake = float(b["mean_uptake_mol_kg"])
        if not all(math.isfinite(value) and value >= 0 for value in (lp_uptake, cp_uptake)):
            raise ValueError(f"Invalid uptake at {key}")
        rows.append({
            "pressure_bar": key[0],
            "fugacity_bar": a["fugacity_bar"],
            "temperature_K": a["temperature_K"],
            "seed": key[1],
            "lp_uptake_mol_kg": lp_uptake,
            "cp_uptake_mol_kg": cp_uptake,
            "lp_stationarity": a["stationarity"],
            "cp_stationarity": b["stationarity"],
        })
    return {
        "status": "lp_cp_geometry_diagnostic_only",
        "cp_phase_assignment": "pressure_induced_closed_pore_Yot_2014_CCDC_1004911",
        "rows": rows,
        "notes": [
            "CCDC 1004911 is the pressure-induced closed-pore (CP) structure, not a validated CO2-loaded narrow-pore (NP) phase.",
            "The CP zero uptake cannot be used to infer NP uptake, LP/NP mixing fractions, or a phase-equilibrium curve.",
            "Passing a two-window stationarity check does not establish equilibrium or adequate GCMC sampling.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lp", type=Path, default=DEFAULT_LP)
    parser.add_argument("--cp", type=Path, default=DEFAULT_CP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = pair_branches(read_branch(args.lp), read_branch(args.cp))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    result["source_lp"] = str(args.lp)
    result["source_cp"] = str(args.cp)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Paired {len(result['rows'])} pressure/seed points: {args.output}")


if __name__ == "__main__":
    main()
