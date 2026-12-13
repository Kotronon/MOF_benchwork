#!/usr/bin/env python3
"""Prepare a fixed-cell QuickFF force probe for the independent dry NP CIF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "data/module_d/mil53_phase_screen/np_candidate_pokora_2024_dft.data"
POTENTIAL = ROOT / "data/module_d/mil53_co2_pilot"
CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
OUTPUT = ROOT / "outputs/module_D_mil53_co2/np_pokora_2024_force_probe_v1"


def copy_once(source: Path, target: Path) -> None:
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise FileExistsError(f"Existing asset differs: {target}")
    if not target.exists():
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--description", default="Independent guest-free DFT NP geometry",
                        help="Provenance label in the LAMMPS input comments")
    args = parser.parse_args()
    candidate, output = args.candidate.resolve(), args.directory.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    assets = output / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("lammps.table", "eibonded.table", "co2_cross.table"):
        copy_once(POTENTIAL / name, assets / name)
    copy_once(candidate, output / "candidate.data")
    potential = json.loads(CONFIG.read_text(encoding="utf-8"))["benchmark"]["flexibility"]["potential"]
    pre = [line for line in potential["coefficients"]
           if line.startswith(("special_bonds ", "pair_modify "))]
    post = [line for line in potential["coefficients"] if line not in pre]
    commands = [
        f"# {args.description}: exploratory QuickFF force audit",
        "units real", "atom_style full", "boundary p p p", "dielectric 1",
        *potential["styles"], "box tilt large", *pre,
        "read_data candidate.data", *post,
        "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
        "thermo 100",
        "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol lx ly lz xy xz yz",
        "run 0", "min_style fire", "minimize 1.0e-6 1.0e-4 2000 20000",
        "write_data fixed_cell_minimized.data", "",
    ]
    target = output / "force_probe.in"
    content = "\n".join(commands)
    if target.exists() and target.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Existing input differs: {target}")
    if not target.exists():
        target.write_text(content, encoding="utf-8")
    cell_commands = commands[:commands.index("run 0")]
    cell_commands[0] = f"# {args.description}: exploratory 1-bar QuickFF cell relaxation"
    cell_commands[cell_commands.index("read_data candidate.data")] = (
        "read_data fixed_cell_quickff.data")
    cell_commands += [
        "run 0", "fix cell all box/relax tri 0.986923 vmax 0.001 nreset 100",
        "min_style cg", "min_modify line quadratic",
        "minimize 0.0 1.0e-3 3000 30000", "unfix cell",
        "write_data cell_minimized.data", "",
    ]
    cell_target = output / "cell_probe.in"
    cell_content = "\n".join(cell_commands)
    if cell_target.exists() and cell_target.read_text(encoding="utf-8") != cell_content:
        raise FileExistsError(f"Existing input differs: {cell_target}")
    if not cell_target.exists():
        cell_target.write_text(cell_content, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
