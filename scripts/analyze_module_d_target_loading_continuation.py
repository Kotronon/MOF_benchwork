#!/usr/bin/env python3
"""Audit the 4-ps rethermalized 43-CO2 continuation and plot volume drift."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_module_d_loaded_np_probe import (  # noqa: E402
    bond_lengths, guest_geometry, minimum_host_guest_distance, thermo_rows,
)
from audit_module_d_ovito_dumps import scan  # noqa: E402
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, section_rows  # noqa: E402

DIR = ROOT / "outputs/module_D_mil53_co2/loaded_narrow_43guest_continue4ps_v1"
SOURCE = ROOT / "outputs/module_D_mil53_co2/loaded_narrow_43guest_seed12345_v1"
REPORT = ROOT / "reports/module_d_cause_audit_2026-11-23/loaded_narrow_43guest_continue4ps_v1.json"
PLOT = REPORT.with_suffix(".png")


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def main() -> None:
    manifest = json.loads((DIR / "manifest.json").read_text())
    start_path, final_path = DIR / "continuation_start.data", DIR / "continuation_final.data"
    log_path, dump_path = DIR / "continuation.log", DIR / "continuation.lammpstrj"
    for path in (start_path, final_path, log_path, dump_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    start_text = start_path.read_text(encoding="utf-8")
    if sha256(start_text.encode()).hexdigest() != manifest["start_sha256"]:
        raise ValueError("Continuation start differs from manifest")
    log = log_path.read_text(encoding="utf-8")
    if "ERROR:" in log or "write_data continuation_final.data" not in log:
        raise ValueError("Continuation did not complete")
    rows = thermo_rows(log_path)
    if rows[0]["Step"] != 0 or rows[-1]["Step"] != manifest["steps"]:
        raise ValueError("Unexpected time range")
    start = read(start_path, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    final = read(final_path, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    if len(start) != len(final) or len(final) != 1216 + 43 * 3:
        raise ValueError("Atom count changed")
    initial_bonds = section_rows(start_text, "Bonds")
    final_bonds = section_rows(final_path.read_text(), "Bonds")
    def connectivity(bonds: list[list[str]]) -> set[tuple]:
        return {(int(row[1]), frozenset((int(row[2]), int(row[3])))) for row in bonds}
    if connectivity(initial_bonds) != connectivity(final_bonds):
        raise ValueError("Bond topology changed")
    covalent = np.asarray([[int(row[2]) - 1, int(row[3]) - 1]
                           for row in initial_bonds if 1 <= int(row[1]) <= 8], dtype=int)
    lengths = bond_lengths(final, covalent)
    dump = scan(dump_path, fixed_guests=43)
    if dump["frames"] != manifest["steps"] // 100 + 1:
        raise ValueError("Incomplete trajectory dump")
    half = len(rows) // 2
    report = {
        "status": "exploratory_43co2_mechanical_test_not_np_validation",
        "source_endpoint": manifest["source_endpoint"],
        "source_endpoint_sha256": manifest["source_endpoint_sha256"],
        "guest_count_fixed": 43,
        "duration_ps": manifest["duration_ps"],
        "initial_volume_A3_per_4Al": float(start.get_volume() / 16),
        "final_volume_A3_per_4Al": float(final.get_volume() / 16),
        "first_half_mean_volume_A3_per_4Al": mean(rows[:half], "Volume") / 16,
        "second_half_mean_volume_A3_per_4Al": mean(rows[half:], "Volume") / 16,
        "first_half_mean_temperature_K": mean(rows[:half], "Temp"),
        "second_half_mean_temperature_K": mean(rows[half:], "Temp"),
        "first_half_mean_pressure_atm": mean(rows[:half], "Press"),
        "second_half_mean_pressure_atm": mean(rows[half:], "Press"),
        "final_thermo": rows[-1],
        "final_max_covalent_host_bond_A": float(lengths.max()),
        "final_covalent_host_bonds_over_2_5_A": int(np.count_nonzero(lengths > 2.5)),
        "final_min_host_guest_distance_A": minimum_host_guest_distance(final),
        "final_guest_geometry": guest_geometry(final),
        "trajectory": dump,
        "limitations": [
            "Source is a CO2-loaded CP-to-LP interpolation, not a validated NP structure.",
            "Velocities were recreated from saved coordinates between the 2-ps and 4-ps segments.",
            "Fixed guest count, one host potential, and finite time do not establish phase free energy.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    first = thermo_rows(SOURCE / "loaded_npt_target.log")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot([row["Step"] * .00025 for row in first],
            [row["Volume"] / 16 for row in first], label="2 ps ab 43 CO₂-Start")
    ax.plot([2 + row["Step"] * .00025 for row in rows],
            [row["Volume"] / 16 for row in rows], label="4 ps rethermalisiert")
    ax.axhline(1046, color="tab:orange", ls="--", lw=1,
               label="Literatur-NP-Modellvolumen")
    ax.axhline(1486, color="tab:gray", ls=":", lw=1,
               label="Literatur-LP-Modellvolumen")
    ax.set(xlabel="aneinandergereihte NPT-Zeit (ps)", ylabel="Zellvolumen (Å³ pro 4 Al)",
           title="MIL-53(Al) mit 43 CO₂: explorativer Volumenverlauf")
    fig.text(.5, .012, "Geschwindigkeiten bei 2 ps neu initialisiert; keine freie Energie",
             ha="center", fontsize=8, color="dimgray")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.2)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(PLOT)
    plt.close(fig)
    print(REPORT)
    print(PLOT)


if __name__ == "__main__":
    main()
