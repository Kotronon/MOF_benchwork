#!/usr/bin/env python3
"""Prepare a rethermalized NPT probe of the exploratory CO2-loaded narrow cell.

The source is a CP-to-LP interpolation and is not an independently validated
CO2-loaded NP phase. This is a fixed-occupancy mechanical probe, not GCMC.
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

SOURCE = ROOT / "outputs/module_D_mil53_co2/loaded_np_seed_probe_clearance250_v1"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/loaded_np_rethermalized_2ps_v1"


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
    parser.add_argument("--framework-seed", type=int, default=230101)
    parser.add_argument("--guest-seed", type=int, default=230102)
    args = parser.parse_args()
    if args.steps < 1 or args.framework_seed == args.guest_seed:
        parser.error("Steps must be positive and velocity seeds must differ")
    source_data = SOURCE / "loaded_shakedown_with_images.data"
    endpoint = SOURCE / "loaded_npt_0p25ps.data"
    original_input = SOURCE / "loaded_npt_with_images.in"
    for path in (source_data, endpoint, original_input):
        if not path.is_file():
            parser.error(f"Missing prior probe output: {path}")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repacked = repack_loaded(source_data.read_text(encoding="utf-8"),
                             endpoint.read_text(encoding="utf-8"))
    write_once(out / "rethermalized_start.data", repacked)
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
    changes = {
        "read_data loaded_shakedown_with_images.data": "read_data rethermalized_start.data",
        "velocity framework create 298.0 117075": f"velocity framework create 298.0 {args.framework_seed}",
        "velocity guest create 298.0 12345": f"velocity guest create 298.0 {args.guest_seed}",
        "run 1000": f"run {args.steps}",
        "write_data loaded_npt_0p25ps.data": "write_data rethermalized_final.data",
    }
    for old, new in changes.items():
        if commands.count(old) != 1:
            raise ValueError(f"Expected exactly one input command: {old}")
        commands = commands.replace(old, new)
    commands = commands.replace(
        "# Exploratory loaded variable-cell tendency from full-coefficient data",
        "# Rethermalized fixed-occupancy mechanical probe; not a validated NP phase",
    )
    write_once(out / "rethermalized_npt.in", commands)
    manifest = {
        "status": "exploratory_fixed_occupancy_not_validated_np",
        "source_endpoint": str(endpoint.relative_to(ROOT)),
        "source_endpoint_sha256": sha256(endpoint.read_bytes()).hexdigest(),
        "repacked_start_sha256": sha256(repacked.encode()).hexdigest(),
        "steps": args.steps,
        "timestep_fs": 0.25,
        "duration_ps": args.steps * 0.00025,
        "framework_velocity_seed": args.framework_seed,
        "guest_velocity_seed": args.guest_seed,
        "note": "Velocities were recreated because the preceding probe saved write_data, not a restart. Fixed guest count: 16 CO2 per 16 four-Al cells.",
    }
    write_once(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(out / "rethermalized_npt.in")


if __name__ == "__main__":
    main()
