#!/usr/bin/env python3
"""Prepare LP isotherm input; CP is available only as a geometry diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_module_d_mil53_phase_screen import (  # noqa: E402
    CONFIG_DIR,
    LP_PATH,
    ASSET_DIR,
    eos,
    make_classical,
    peng_robinson_phi,
    write_once,
)

PRESSURES_BAR = (0.1, 0.5, 1.0, 2.0, 5.0, 7.0, 10.0)
TEMPERATURE_K = 298.0
CP_GEOMETRY = ASSET_DIR / "np_candidate_ccdc1004911.data"  # Legacy path name.


def branch(phase: str, structure: Path) -> dict:
    config = make_classical(phase, structure)
    config["conditions"] = {
        "temperature_K": TEMPERATURE_K,
        "pressures_bar": list(PRESSURES_BAR),
    }
    config["simulation"]["seeds"] = [12345]
    config["output"]["run_id"] = f"classical_{phase}_rigid_298K_7p_seed12345_pilot_v1"
    protocol = config["benchmark"]["flexibility"]
    protocol["variants"] = ["rigid"]
    protocol["sr_cycles"] = 800
    protocol["discard_cycles"] = 200
    protocol["reservoir"]["fugacities_bar"] = [
        p * peng_robinson_phi(p * 100_000.0, TEMPERATURE_K, eos())
        for p in PRESSURES_BAR
    ]
    protocol["reservoir"]["source"] = (
        "Pure CO2 Peng-Robinson vapor root at 298 K; same EOS and potential "
        "for both fixed-phase pilot branches."
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-cp-diagnostic", action="store_true",
                        help="also generate a rigid pressure-induced CP input; not an NP branch")
    args = parser.parse_args()
    if not LP_PATH.is_file() or (args.include_cp_diagnostic and not CP_GEOMETRY.is_file()):
        raise FileNotFoundError("LP source or CCDC 1004911 CP geometry is missing")
    branches = [("lp", LP_PATH)]
    if args.include_cp_diagnostic:
        branches.append(("cp_cif_geometry_diagnostic", CP_GEOMETRY))
    for phase, structure in branches:
        path = CONFIG_DIR / f"classical_{phase}_rigid_298K_7p_pilot.json"
        write_once(path, json.dumps(branch(phase, structure), indent=2, ensure_ascii=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
