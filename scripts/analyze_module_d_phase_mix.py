#!/usr/bin/env python3
"""Diagnose a two-branch MIL-53/CO2 mixture without fitting a phase model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "outputs/module_D_mil53_co2/yaff_automatic_46h_v2"
DEFAULT_OUTPUT = ROOT / "reports/module_d_phase_mix_diagnostic_2026-12-07"
NIST = ROOT / "reports/module_d_cause_audit_2026-11-23/nist_reference_audit.json"
PRESSURES = (0.5, 3.0, 5.0, 6.0, 7.0, 9.0)
SEEDS = (666, 667)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def analyze(run_dir: Path, output_dir: Path) -> None:
    status = load(run_dir / "status.json")
    if status.get("status") != "completed" or status.get("failures"):
        raise ValueError("The source campaign is incomplete or has failed cases")
    reference = load(NIST)
    xref = np.array([row["pressure_bar"] for row in reference["rows"]])
    yref = np.array([row["loading_mol_per_kg_dry_framework"]
                     for row in reference["rows"]])
    if min(PRESSURES) < min(xref) or max(PRESSURES) > max(xref):
        raise ValueError("Reference interpolation would extrapolate")

    rows = []
    for pressure in PRESSURES:
        branch = {}
        for phase in ("narrow", "open"):
            values = [load(run_dir / "isotherm" / phase /
                           f"p{pressure:g}_seed{seed}" / "result.json")["mean_uptake_mol_kg"]
                      for seed in SEEDS]
            branch[phase] = float(np.mean(values))
            branch[f"{phase}_seed_range"] = [float(min(values)), float(max(values))]
        measured = float(np.interp(pressure, xref, yref))
        gap = branch["open"] - branch["narrow"]
        inferred = (measured - branch["narrow"]) / gap if gap > 0 else None
        rows.append({"pressure_bar": pressure,
                     "narrow_mol_kg": branch["narrow"],
                     "narrow_seed_range_mol_kg": branch["narrow_seed_range"],
                     "open_mol_kg": branch["open"],
                     "open_seed_range_mol_kg": branch["open_seed_range"],
                     "reference_interpolated_mol_kg": measured,
                     "open_fraction_inferred_from_reference": inferred})

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "diagnostic_only_not_a_phase_transition_prediction",
        "source_run": str(run_dir.relative_to(ROOT)),
        "reference": str(NIST.relative_to(ROOT)),
        "temperature_K": 298,
        "model": "q_mix(P) = (1-f_open(P))*q_narrow(P) + f_open(P)*q_open(P)",
        "phase_fraction_source": "algebraically inferred from NIST reference at each pressure; not independently simulated",
        "structure_limit": "narrow CIF is a published simulated snapshot; its fixed-host GCMC branch is not mechanically validated as a persistent NP phase",
        "reference_limit": "NIST record does not specify absolute/excess uptake or adsorption/desorption branch",
        "rows": rows,
    }
    (output_dir / "mixture_diagnostic.json").write_text(json.dumps(payload, indent=2) + "\n")

    x = np.array(PRESSURES)
    narrow = np.array([row["narrow_mol_kg"] for row in rows])
    open_ = np.array([row["open_mol_kg"] for row in rows])
    ref = np.array([row["reference_interpolated_mol_kg"] for row in rows])
    fractions = np.array([row["open_fraction_inferred_from_reference"] for row in rows])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1]})
    ax.plot(xref, yref, "ko", markersize=3, label="NIST/Boutin, 298 K")
    ax.plot(x, narrow, "o-", label="Yaff, rigid narrow-pore framework")
    ax.plot(x, open_, "o-", label="Yaff, rigid large-pore framework")
    for fraction, style in ((0.2, "--"), (0.5, ":"), (0.8, "-.")):
        ax.plot(x, (1 - fraction) * narrow + fraction * open_, style,
                label=f"fixed {fraction:.0%} open-pore fraction")
    ax.set(ylabel="CO₂ uptake (mol/kg dry framework)",
           title="Mixture diagnostic: fixed fractions do not simulate a transition")
    ax.legend(fontsize=8, ncol=2)
    bx.plot(x, fractions, "s-", color="tab:purple")
    bx.set(xlabel="CO₂ pressure (bar)", ylabel="Open-pore fraction\ninferred from reference",
           ylim=(0, 1))
    bx.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "mixture_diagnostic.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analyze(args.run_dir.resolve(), args.output_dir.resolve())
