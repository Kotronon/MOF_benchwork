#!/usr/bin/env python3
"""Rethermalize and extend a 43-CO2 narrow-cell NPT probe for 4 ps.

The preceding run wrote coordinates but no restart. Velocities are recreated;
this is an independent NPT segment, not a continuous trajectory restart.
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

DEFAULT_SOURCE = ROOT / "outputs/module_D_mil53_co2/loaded_narrow_43guest_seed12345_v1"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/loaded_narrow_43guest_continue4ps_v1"


def replace_once(value: str, old: str, new: str) -> str:
    if value.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return value.replace(old, new)


def write_once(path: Path, value: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise FileExistsError(f"Existing file differs: {path}")
        return
    path.write_text(value, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--framework-seed", type=int, default=34567)
    parser.add_argument("--guest-seed", type=int, default=45678)
    args = parser.parse_args()
    if args.steps < 1 or args.steps % 100 or args.framework_seed == args.guest_seed:
        parser.error("Require steps divisible by 100 and distinct velocity seeds")
    source, out = args.source.resolve(), args.directory.resolve()
    initial = source / "loaded_shakedown_with_images.data"
    endpoint = source / "loaded_npt_target.data"
    base_input = source / "loaded_npt_target.in"
    for path in (initial, endpoint, base_input):
        if not path.is_file():
            parser.error(f"Missing prior run file: {path}")
    out.mkdir(parents=True, exist_ok=True)
    repacked = repack_loaded(initial.read_text(encoding="utf-8"),
                             endpoint.read_text(encoding="utf-8"))
    write_once(out / "continuation_start.data", repacked)
    assets = out / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for table in (source / "assets/potential").iterdir():
        if table.is_file():
            target = assets / table.name
            if target.exists() and target.read_bytes() != table.read_bytes():
                raise FileExistsError(f"Potential table changed: {target}")
            if not target.exists():
                shutil.copyfile(table, target)
    commands = base_input.read_text(encoding="utf-8")
    commands = replace_once(commands, "read_data loaded_shakedown_with_images.data",
                            "read_data continuation_start.data")
    commands = replace_once(commands, "velocity framework create 298.0 117075",
                            f"velocity framework create 298.0 {args.framework_seed}")
    commands = replace_once(commands, "velocity guest create 298.0 12345",
                            f"velocity guest create 298.0 {args.guest_seed}")
    commands = replace_once(commands, "run 8000\nundump trajectory",
                            f"run {args.steps}\nundump trajectory\n"
                            "write_restart continuation_final.restart")
    commands = replace_once(commands, "write_data loaded_npt_target.data",
                            "write_data continuation_final.data")
    commands = replace_once(commands, "npt_target.lammpstrj",
                            "continuation.lammpstrj")
    write_once(out / "continuation.in", commands)
    manifest = {
        "status": "exploratory_43co2_rethermalized_not_validated_np",
        "source_endpoint": str(endpoint.relative_to(ROOT)),
        "source_endpoint_sha256": sha256(endpoint.read_bytes()).hexdigest(),
        "start_sha256": sha256(repacked.encode()).hexdigest(),
        "steps": args.steps,
        "timestep_fs": 0.25,
        "duration_ps": args.steps * 0.00025,
        "guest_count_fixed": 43,
        "framework_velocity_seed": args.framework_seed,
        "guest_velocity_seed": args.guest_seed,
        "note": "Velocities recreated from saved coordinates. Fixed guest count, no CO2 reservoir.",
    }
    write_once(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(out / "continuation.in")


if __name__ == "__main__":
    main()
