#!/usr/bin/env python3
"""Prepare a real LAMMPS dump of the exploratory CO2-loaded narrow cell.

This source is a CP-to-LP interpolation and must not be labelled a validated
NP phase. Velocities are newly sampled because the previous run saved data.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_loaded_np_probe import repack_loaded  # noqa: E402

SOURCE = ROOT / "outputs/module_D_mil53_co2/loaded_np_rethermalized_2ps_v1"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/ovito_narrow_exploratory_2ps_v1"


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing file differs: {path}")
        return
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--dump-every", type=int, default=100)
    parser.add_argument("--framework-seed", type=int, default=240101)
    parser.add_argument("--guest-seed", type=int, default=240102)
    args = parser.parse_args()
    if (args.steps < 1 or args.dump_every < 1 or args.steps % args.dump_every
            or args.framework_seed == args.guest_seed):
        parser.error("Require positive steps divisible by dump interval and distinct seeds")

    source_data = SOURCE / "rethermalized_start.data"
    endpoint = SOURCE / "rethermalized_final.data"
    original_input = SOURCE / "rethermalized_npt.in"
    for path in (source_data, endpoint, original_input):
        if not path.is_file():
            parser.error(f"Missing prior probe output: {path}")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repacked = repack_loaded(source_data.read_text(encoding="utf-8"),
                             endpoint.read_text(encoding="utf-8"))
    write_once(out / "trajectory_start.data", repacked)

    asset_source = SOURCE / "assets/potential"
    asset_target = out / "assets/potential"
    asset_target.mkdir(parents=True, exist_ok=True)
    for source in asset_source.iterdir():
        if source.is_file():
            target = asset_target / source.name
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise FileExistsError(f"Potential table changed: {target}")
            if not target.exists():
                shutil.copyfile(source, target)

    commands = original_input.read_text(encoding="utf-8")
    replacements = {
        "read_data rethermalized_start.data": "read_data trajectory_start.data",
        "velocity framework create 298.0 230101": f"velocity framework create 298.0 {args.framework_seed}",
        "velocity guest create 298.0 230102": f"velocity guest create 298.0 {args.guest_seed}",
        "write_data rethermalized_final.data": "write_data trajectory_final.data",
    }
    for old, new in replacements.items():
        if commands.count(old) != 1:
            raise ValueError(f"Expected exactly one command: {old}")
        commands = commands.replace(old, new)
    if commands.count("run 8000") != 1:
        raise ValueError("Expected exactly one original MD run")
    commands = commands.replace(
        "run 8000",
        f"dump trajectory all custom {args.dump_every} trajectory.lammpstrj "
        "id mol type q x y z ix iy iz\n"
        "dump_modify trajectory sort id first yes format float %.16g\n"
        f"run {args.steps}\n"
        "undump trajectory",
    )
    commands = commands.replace(
        "# Rethermalized fixed-occupancy mechanical probe; not a validated NP phase",
        "# OVITO trajectory: exploratory narrow host; not a validated NP phase",
    )
    write_once(out / "trajectory.in", commands)
    manifest = {
        "status": "actual_lammps_trajectory_exploratory_narrow_not_np_validated",
        "source_endpoint": str(endpoint.relative_to(ROOT)),
        "source_endpoint_sha256": sha256(endpoint.read_bytes()).hexdigest(),
        "start_sha256": sha256(repacked.encode()).hexdigest(),
        "steps": args.steps,
        "timestep_fs": 0.25,
        "duration_ps": args.steps * 0.00025,
        "dump_every_steps": args.dump_every,
        "expected_dump_frames": args.steps // args.dump_every + 1,
        "framework_velocity_seed": args.framework_seed,
        "guest_velocity_seed": args.guest_seed,
        "guest_count_fixed": 16,
        "atom_type_map": {"1": "Al", "2": "C", "3": "C", "4": "C",
                          "5": "H", "6": "H", "7": "O", "8": "O",
                          "9": "C (CO2)", "10": "O (CO2)"},
        "limitations": [
            "The narrow host derives from a CP-to-LP interpolation and is not a validated CO2-NP phase.",
            "Fixed guest count and reinitialized velocities: this is NPT MD, not GCMC or an equilibrium isotherm.",
            "The trajectory contains one spatially uniform simulation cell, not NP/LP coexistence domains.",
        ],
    }
    write_once(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(out / "trajectory.in")


if __name__ == "__main__":
    main()
