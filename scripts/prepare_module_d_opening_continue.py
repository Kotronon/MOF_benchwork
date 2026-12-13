#!/usr/bin/env python3
"""Repack and continue the two unfinished fixed-cell opening minimizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_opening_probe import write_once  # noqa: E402

CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/opening_probe_v1"
REPACK = ROOT / "scripts/repack_module_d_np_relaxation.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.directory.resolve()
    potential = json.loads(CONFIG.read_text())["benchmark"]["flexibility"]["potential"]
    coefficients = potential["coefficients"]
    pre_data = [line for line in coefficients if line.startswith(("special_bonds ", "pair_modify "))]
    post_data = [line for line in coefficients if line not in pre_data]
    for label in ("open_025", "open_050"):
        relaxed = out / f"{label}_minimized.data"
        if not relaxed.is_file():
            raise FileNotFoundError(f"Run the first fixed-cell minimization before continuing: {relaxed}")
        repacked = out / f"{label}_minimized_quickff.data"
        subprocess.run([sys.executable, str(REPACK), str(relaxed), str(repacked)], check=True)
        commands = [
            f"# Continue {label} at the same fixed cell; original QuickFF coefficients restored",
            "units real", "atom_style full", "boundary p p p", "dielectric 1",
            *potential["styles"], "box tilt large", *pre_data,
            f"read_data {repacked.name}", *post_data,
            "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
            "thermo 100",
            "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol",
            "run 0", "min_style fire", "minimize 0.0 1.0e-3 5000 50000",
            f"write_data {label}_continued.data", "",
        ]
        write_once(out / f"{label}_continue.in", "\n".join(commands))
    print(out)


if __name__ == "__main__":
    main()
