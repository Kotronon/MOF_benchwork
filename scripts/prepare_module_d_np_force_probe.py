#!/usr/bin/env python3
"""Package a fixed-cell QuickFF force probe for the CCDC 1004911 NP candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"
POTENTIAL = ROOT / "data/module_d/mil53_co2_pilot"
CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
DEFAULT_OUTPUT = ROOT / "outputs/module_D_mil53_co2/np_force_probe_ccdc1004911"


def write_once(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Existing probe differs: {path}")
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not CANDIDATE.exists():
        raise FileNotFoundError(f"Prepare the NP candidate first: {CANDIDATE}")
    root = args.directory.resolve()
    assets = root / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for filename in ("lammps.table", "eibonded.table", "co2_cross.table"):
        target = assets / filename
        source = POTENTIAL / filename
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Existing force-field table differs: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    target = root / "np_candidate.data"
    if target.exists() and target.read_bytes() != CANDIDATE.read_bytes():
        raise FileExistsError(f"Existing candidate differs: {target}")
    if not target.exists():
        shutil.copyfile(CANDIDATE, target)

    potential = json.loads(CONFIG.read_text(encoding="utf-8"))["benchmark"]["flexibility"]["potential"]
    coefficients = potential["coefficients"]
    pre_data = [line for line in coefficients if line.startswith(("special_bonds ", "pair_modify "))]
    post_data = [line for line in coefficients if line not in pre_data]
    commands = [
        "# CCDC 1004911 dry NP: QuickFF force and fixed-cell relaxation probe",
        "units real", "atom_style full", "boundary p p p", "dielectric 1",
        *potential["styles"], "box tilt large", *pre_data,
        "read_data np_candidate.data", *post_data,
        "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
        "thermo 100", "thermo_style custom step pe fmax fnorm press vol lx ly lz xy xz yz",
        "run 0", "min_style fire", "minimize 1.0e-6 1.0e-4 2000 20000",
        "write_data np_fixed_cell_minimized.data", "",
    ]
    write_once(root / "force_probe.in", "\n".join(commands))
    cell_commands = commands[:]
    cell_commands[0] = "# CCDC 1004911 dry NP: exploratory 1-bar variable-cell QuickFF minimization"
    cell_commands[cell_commands.index("read_data np_candidate.data")] = (
        "read_data np_fixed_cell_quickff.data")
    first = cell_commands.index("run 0")
    cell_commands[first:] = [
        "run 0", "fix cell all box/relax tri 0.986923 vmax 0.001",
        "min_style cg", "minimize 1.0e-6 1.0e-4 5000 50000",
        "unfix cell", "write_data np_cell_minimized.data", "",
    ]
    write_once(root / "cell_probe.in", "\n".join(cell_commands))
    continue_commands = cell_commands[:]
    continue_commands[0] = "# Continue CCDC 1004911 variable-cell relaxation without early energy stopping"
    continue_commands[continue_commands.index("read_data np_fixed_cell_quickff.data")] = (
        "read_data np_cell_quickff.data")
    continue_commands[continue_commands.index("thermo 100")] = "thermo 50"
    continue_commands[continue_commands.index(
        "thermo_style custom step pe fmax fnorm press vol lx ly lz xy xz yz")] = (
        "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol lx ly lz xy xz yz")
    continue_commands[continue_commands.index(
        "fix cell all box/relax tri 0.986923 vmax 0.001")] = (
        "fix cell all box/relax tri 0.986923 vmax 0.001 nreset 100")
    continue_commands.insert(continue_commands.index("min_style cg") + 1,
                             "min_modify line quadratic")
    continue_commands[continue_commands.index(
        "minimize 1.0e-6 1.0e-4 5000 50000")] = (
        "minimize 0.0 1.0e-3 1500 15000")
    continue_commands[continue_commands.index(
        "write_data np_cell_minimized.data")] = "write_data np_cell_continued.data"
    write_once(root / "cell_continue.in", "\n".join(continue_commands))
    npt_commands = continue_commands[:continue_commands.index("run 0")]
    npt_commands[0] = "# Dry CCDC 1004911 NP: short 298 K NPT mechanical tendency probe"
    npt_commands[npt_commands.index("read_data np_cell_quickff.data")] = (
        "read_data np_cell_continued_quickff.data")
    npt_commands[npt_commands.index("thermo 50")] = "thermo 100"
    npt_commands[npt_commands.index(
        "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol lx ly lz xy xz yz")] = (
        "thermo_style custom step time temp pe etotal press pxx pyy pzz pxy pxz pyz vol lx ly lz xy xz yz")
    npt_commands += [
        "timestep 0.25", "velocity all create 298.0 12345 mom yes rot yes dist gaussian",
        "fix thermal all npt temp 298.0 298.0 100.0 tri 0.986923 0.986923 1000.0",
        "dump traj all custom 1000 np_npt_1ps.lammpstrj id type x y z",
        "dump_modify traj sort id", "run 4000", "unfix thermal", "undump traj",
        "write_data np_npt_1ps.data", "",
    ]
    write_once(root / "npt_1ps_probe.in", "\n".join(npt_commands))
    write_once(root / "README.txt", (
        "Run from this directory: lmp -in force_probe.in -log force_probe.log\n"
        "Inspect initial and final potential energy, fmax/fnorm, warnings, and the minimized geometry.\n"
        "This fixed-cell minimization tests only local force relaxation. It does not establish\n"
        "that the dry NP pore is mechanically stable or thermodynamically preferred.\n"
    ))
    write_once(root / "CELL_PROBE_README.txt", (
        "After the fixed-cell probe, repack the LAMMPS output with\n"
        "python3 scripts/repack_module_d_np_relaxation.py <probe>/np_fixed_cell_minimized.data <probe>/np_fixed_cell_quickff.data\n"
        "Then, from the probe directory, run: lmp -in cell_probe.in -log cell_probe.log\n"
        "This is an exploratory zero-temperature variable-cell relaxation at 1 bar.\n"
        "Compare final volume and pore shape with the 893.49 A^3 per-four-Al\n"
        "CCDC narrow-pore cell and inspect forces, stress, warnings, and geometry.\n"
        "A 298 K NPT trajectory is still needed before claiming phase stability.\n"
    ))
    print(root)


if __name__ == "__main__":
    main()
