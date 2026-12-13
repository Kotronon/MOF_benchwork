#!/usr/bin/env python3
"""Summarize and plot the bounded Stracke/uMOF-MH cell relaxations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/module_D_mil53_co2"
STAGES = (
    "stracke_2025_1067_full_mh_cell5bar_v1",
    "stracke_2025_1067_full_mh_cell5bar_continue_v1",
    "stracke_2025_1067_full_mh_cell5bar_continue2_v1",
    "stracke_2025_1067_full_mh_cell5bar_continue3_v1",
)
OUT = ROOT / "reports/module_d_stracke_reference_2026-12-03"


def main() -> None:
    offset = 0
    stages = []
    points = []
    for name in STAGES:
        directory = BASE / name
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        with (directory / "cell_history.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or int(rows[0]["step"]) != 0:
            raise ValueError(f"Missing initial history in {directory}")
        for row in rows:
            points.append({
                "step": offset + int(row["step"]),
                "volume_A3_per_4Al": float(row["volume_A3_per_4Al"]),
                "mean_pressure_GPa": float(row["mean_pressure_GPa"]),
            })
        stages.append({
            "directory": str(directory.relative_to(ROOT)),
            "steps": report["steps"],
            "converged_filter": report["converged_filter"],
            "start_volume_A3_per_4Al": report["initial"]["volume_A3_per_4Al"],
            "end_volume_A3_per_4Al": report["final"]["volume_A3_per_4Al"],
            "end_max_abs_stress_residual_GPa": report["max_abs_stress_residual_GPa"],
        })
        offset += report["steps"]
    final_report = json.loads((BASE / STAGES[-1] / "report.json").read_text(encoding="utf-8"))
    last_rows = [p for p in points if p["step"] >= offset - 50]
    result = {
        "status": "zero_K_fixed_guest_count_not_298K_np_validation",
        "total_cell_steps": offset,
        "stages": stages,
        "last_50_step_volume_change_A3_per_4Al": (
            last_rows[-1]["volume_A3_per_4Al"] - last_rows[0]["volume_A3_per_4Al"]
        ),
        "final": final_report["final"],
        "final_stress_residual_GPa": final_report["max_abs_stress_residual_GPa"],
        "limitations": [
            "uMOF-MH is a different potential from the published Yaff model and local QuickFF/TraPPE.",
            "The test is a 0-K cell minimization with 38 fixed CO2 molecules in 12 cells.",
            "No finite-temperature persistence, exchange acceptance or phase free energy was tested.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    steps = [p["step"] for p in points]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6), sharex=True, constrained_layout=True)
    axes[0].plot(steps, [p["volume_A3_per_4Al"] for p in points], color="#22577a")
    axes[0].set_ylabel(r"Volume per Al$_4$ cell (Å$^3$)")
    axes[1].plot(steps, [p["mean_pressure_GPa"] for p in points], color="#a44a3f")
    axes[1].axhline(0.0005, color="black", linewidth=0.8, linestyle="--", label="5 bar target")
    axes[1].set_ylabel("Mean pressure (GPa)")
    axes[1].set_xlabel("Cumulative FIRE cell steps")
    axes[1].legend(frameon=False)
    boundary = 0
    for stage in stages[:-1]:
        boundary += stage["steps"]
        for ax in axes:
            ax.axvline(boundary, color="#888888", linewidth=0.8, linestyle=":")
    fig.suptitle("Loaded MIL-53(Al), uMOF-MH, 0 K, fixed 38 CO₂")
    fig.savefig(OUT / "volume_pressure.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"analysis": str((OUT / 'analysis.json').relative_to(ROOT)),
                      "total_cell_steps": offset,
                      "last_50_step_volume_change_A3_per_4Al": result["last_50_step_volume_change_A3_per_4Al"],
                      "final_stress_residual_GPa": result["final_stress_residual_GPa"]}, indent=2))


if __name__ == "__main__":
    main()
