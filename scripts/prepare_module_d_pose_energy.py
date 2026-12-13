#!/usr/bin/env python3
"""Prepare exact fixed-pose classical host-CO2 interaction energy inputs."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys

from ase.calculators.lammps.coordinatetransform import Prism
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from prepare_module_d_opening_probe import Z_OF_TYPE, replace_geometry, write_once  # noqa: E402
from modules.module_d.mil53 import nonempty, source_sections  # noqa: E402

POSES = ROOT / "reports/module_d_cause_audit_2026-11-23/energy_poses"
HOST_SOURCE = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
POTENTIAL = ROOT / "data/module_d/mil53_co2_pilot"
CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/pose_energy_classical_v1"


def write_pose_data_once(path: Path, content: str) -> None:
    """Accept sub-picometre coordinate rounding in an existing LAMMPS data file."""
    if not path.exists():
        write_once(path, content)
        return
    existing = path.read_text()
    if existing == content:
        return
    old_lines, new_lines = existing.splitlines(), content.splitlines()
    if len(old_lines) != len(new_lines):
        raise FileExistsError(f"Existing file differs: {path}")
    in_atoms = False
    for old, new in zip(old_lines, new_lines):
        if old == new:
            if old.strip() == "Atoms":
                in_atoms = True
            elif old.strip() == "Bonds":
                in_atoms = False
            continue
        old_fields, new_fields = old.split(), new.split()
        if (not in_atoms or len(old_fields) != 7 or len(new_fields) != 7
                or old_fields[:4] != new_fields[:4]
                or not all(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
                           for a, b in zip(old_fields[4:], new_fields[4:]))):
            raise FileExistsError(f"Existing file differs: {path}")


def add_guest(host_data: str, guest, cell) -> str:
    """Guest has no bonds: group/group evaluates only host-guest interactions."""
    lines = host_data.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "1216 atoms":
            lines[index] = line.replace("1216 atoms", "1219 atoms")
            break
    else:
        raise ValueError("Unexpected QuickFF host atom count")
    sections = source_sections(host_data)
    host_rows = nonempty(sections["Atoms"])
    molecule = max(int(row[1]) for row in host_rows) + 1
    prism = Prism(cell)
    positions = prism.vector_to_lammps(guest.positions, wrap=True)
    guest_rows = []
    for index, (symbol, position) in enumerate(zip(guest.get_chemical_symbols(), positions), start=1217):
        atom_type, charge = (9, 0.7) if symbol == "C" else (10, -0.35)
        guest_rows.append(f"    {index} {molecule} {atom_type} {charge:.8g} "
                          + " ".join(f"{coordinate:.15g}" for coordinate in position))
    if sorted(guest.get_chemical_symbols()) != ["C", "O", "O"]:
        raise ValueError("Expected one CO2 molecule")
    for index, line in enumerate(lines):
        if line.strip() == "Bonds":
            while index > 0 and not lines[index - 1].strip():
                index -= 1
            lines[index:index] = guest_rows
            break
    else:
        raise ValueError("No Bonds section in QuickFF data")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--poses", type=Path, default=POSES,
                        help="Directory with pose manifest and host/CO2/complex extxyz triplets")
    args = parser.parse_args()
    out = args.directory.resolve()
    poses = args.poses.resolve()
    potential = json.loads(CONFIG.read_text())["benchmark"]["flexibility"]["potential"]
    coefficients = potential["coefficients"]
    pre_data = [line for line in coefficients if line.startswith(("special_bonds ", "pair_modify "))]
    post_data = [line for line in coefficients if line not in pre_data]
    assets = out / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for filename in ("lammps.table", "eibonded.table", "co2_cross.table"):
        source, target = POTENTIAL / filename, assets / filename
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Potential table changed: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    source = HOST_SOURCE.read_text()
    source_atoms = read(HOST_SOURCE, format="lammps-data", atom_style="full",
                        Z_of_type=Z_OF_TYPE)
    manifest = json.loads((poses / "manifest.json").read_text())
    records = []
    for record in manifest:
        prefix = record["prefix"]
        case = out / prefix
        case_assets = case / "assets/potential"
        case_assets.mkdir(parents=True, exist_ok=True)
        for filename in ("lammps.table", "eibonded.table", "co2_cross.table"):
            source_table = assets / filename
            target_table = case_assets / filename
            if target_table.exists() and target_table.read_bytes() != source_table.read_bytes():
                raise FileExistsError(f"Potential table changed: {target_table}")
            if not target_table.exists():
                shutil.copyfile(source_table, target_table)
        host_path = poses / f"{prefix}_host.extxyz"
        guest_path = poses / f"{prefix}_co2.extxyz"
        complex_path = poses / f"{prefix}_host_co2.extxyz"
        host, guest, complex_atoms = read(host_path), read(guest_path), read(complex_path)
        if (len(host) != 1216 or len(guest) != 3 or len(complex_atoms) != 1219
                or host.get_chemical_symbols() + guest.get_chemical_symbols()
                != complex_atoms.get_chemical_symbols()):
            raise ValueError(f"Unexpected pose composition: {prefix}")
        if host.get_chemical_symbols() != source_atoms.get_chemical_symbols():
            raise ValueError(f"Host atom ordering differs from QuickFF topology: {prefix}")
        if (host.positions != complex_atoms.positions[:1216]).any() or (
                guest.positions != complex_atoms.positions[1216:]).any():
            raise ValueError(f"Host and guest positions differ from complex: {prefix}")
        if (host.cell.array != guest.cell.array).any() or (
                host.cell.array != complex_atoms.cell.array).any():
            raise ValueError(f"Cell mismatch: {prefix}")
        host_data = replace_geometry(source, host.positions, host.cell.array)
        write_pose_data_once(case / "host.data", host_data)
        write_pose_data_once(case / "host_co2.data", add_guest(host_data, guest, host.cell.array))
        commands = [
            f"# {prefix}: fixed-geometry QuickFF/TraPPE host-CO2 cross energy",
            "units real", "atom_style full", "boundary p p p", "dielectric 1",
            *potential["styles"], "box tilt large", *pre_data,
            "read_data host_co2.data", *post_data,
            "group framework type 1:8", "group guest type 9:10",
            "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
            "compute cross_pair framework group/group guest pair yes kspace no",
            "compute cross_kspace framework group/group guest pair no kspace yes",
            "variable E_cross equal c_cross_pair+c_cross_kspace",
            "thermo_style custom step pe c_cross_pair c_cross_kspace v_E_cross",
            "run 0", 'print "CROSS_KCAL_PER_MOL ${E_cross}"', "",
        ]
        write_once(case / "cross_energy.in", "\n".join(commands))
        records.append({"prefix": prefix, "source_pose_sha256": sha256(complex_path.read_bytes()).hexdigest(),
                        "source_cell_volume_A3": float(host.get_volume()),
                        "energy_unit": "kcal/mol CO2", "status": "prepared_not_run"})
    write_once(out / "manifest.json", json.dumps(records, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
