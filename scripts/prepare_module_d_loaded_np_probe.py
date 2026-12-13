#!/usr/bin/env python3
"""Seed CO2 in a narrow exploratory MIL-53 geometry for a force probe.

The source is a fixed-cell relaxed point on the CP-to-LP interpolation path.
This does not create or validate a CO2-loaded NP phase.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from ase.io import read
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_module_d_np_from_ccdc import Z_OF_TYPE, section_rows  # noqa: E402
from prepare_module_d_opening_probe import write_once  # noqa: E402
from modules.module_d.mil53 import nonempty, source_sections  # noqa: E402

SOURCE = ROOT / "outputs/module_D_mil53_co2/opening_probe_v1/open_025_minimized.data"
POTENTIAL = ROOT / "data/module_d/mil53_co2_pilot"
CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/loaded_np_seed_probe_clearance250_v1"


def place_guests(host, count: int, trials: int, seed: int,
                 host_clearance: float, guest_clearance: float) -> tuple[np.ndarray, dict]:
    if count < 1 or trials < count:
        raise ValueError("Guest count and trial count must be positive")
    rng = np.random.default_rng(seed)
    cell = np.asarray(host.cell.array)
    host_positions = host.get_positions(wrap=True)
    images = np.concatenate([host_positions + np.asarray(shift) @ cell
                             for shift in product((-1, 0, 1), repeat=3)])
    tree = cKDTree(images)
    accepted: list[np.ndarray] = []
    attempts = 0
    sterically_clear = 0
    min_host = float("inf")
    min_guest = float("inf")
    while attempts < trials and len(accepted) < count:
        batch = min(2048, trials - attempts)
        attempts += batch
        centers = rng.random((batch, 3)) @ cell
        axes = rng.normal(size=(batch, 3))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        positions = np.stack((centers, centers + 1.16 * axes,
                              centers - 1.16 * axes), axis=1)
        fractional = positions @ np.linalg.inv(cell)
        inside = np.all((fractional >= 0) & (fractional < 1), axis=(1, 2))
        nearest = tree.query(positions.reshape((-1, 3)), k=1, workers=1)[0]
        nearest = nearest.reshape((batch, 3)).min(axis=1)
        clear = np.flatnonzero(inside & (nearest >= host_clearance))
        sterically_clear += len(clear)
        for index in clear:
            trial = positions[index]
            if accepted:
                other = np.concatenate(accepted)
                delta = (trial[:, None, :] - other[None, :, :]) @ np.linalg.inv(cell)
                delta -= np.rint(delta)
                distance = np.linalg.norm(delta @ cell, axis=-1)
                closest = float(distance.min())
                if closest < guest_clearance:
                    continue
                min_guest = min(min_guest, closest)
            accepted.append(trial)
            min_host = min(min_host, float(nearest[index]))
            if len(accepted) == count:
                break
    if len(accepted) != count:
        raise RuntimeError(f"Placed {len(accepted)}/{count} CO2 in {attempts} trials; "
                           f"{sterically_clear} passed host clearance. "
                           "Try a lower count or a different starting geometry.")
    return np.stack(accepted), {
        "attempted_random_poses": attempts,
        "host_clear_poses": sterically_clear,
        "minimum_host_atom_distance_A": min_host,
        "minimum_interguest_atom_distance_A": None if count == 1 else min_guest,
    }


def insert_guests(host_data: str, guests: np.ndarray) -> str:
    lines = host_data.splitlines()
    atoms = section_rows(host_data, "Atoms")
    bonds = section_rows(host_data, "Bonds")
    if len(atoms) != 1216 or len(bonds) != 5888:
        raise ValueError("Expected 1216 host atoms and 5888 QuickFF bonds")
    molecule_id = max(int(row[1]) for row in atoms)
    count = len(guests)
    for old, new in (("1216 atoms", f"{1216 + 3 * count} atoms"),
                     ("5888 bonds", f"{5888 + 3 * count} bonds")):
        hits = [i for i, line in enumerate(lines) if line.strip() == old]
        if len(hits) != 1:
            raise ValueError(f"Expected one {old} header")
        lines[hits[0]] = lines[hits[0]].replace(old, new)
    atom_rows = []
    bond_rows = []
    for molecule, positions in enumerate(guests, start=1):
        atom_ids = [1216 + 3 * (molecule - 1) + k for k in (1, 2, 3)]
        for atom_id, atom_type, charge, position in zip(
                atom_ids, (9, 10, 10), (0.7, -0.35, -0.35), positions):
            atom_rows.append(f"{atom_id} {molecule_id + molecule} {atom_type} {charge:.8f} "
                             + " ".join(f"{x:.12f}" for x in position))
        for pair in ((0, 1), (0, 2), (1, 2)):
            bond_rows.append(f"{5888 + len(bond_rows) + 1} 26 "
                             f"{atom_ids[pair[0]]} {atom_ids[pair[1]]}")
    atom_section, bond_section = lines.index("Atoms"), lines.index("Bonds")
    atom_indices = [i for i in range(atom_section + 1, bond_section)
                    if re.match(r"^\s*\d+\s", lines[i])]
    if len(atom_indices) != 1216:
        raise ValueError("Unexpected Atoms section layout")
    lines[atom_indices[-1] + 1:atom_indices[-1] + 1] = atom_rows
    bond_section, angle_section = lines.index("Bonds"), lines.index("Angles")
    bond_indices = [i for i in range(bond_section + 1, angle_section)
                    if re.match(r"^\s*\d+\s", lines[i])]
    if len(bond_indices) != 5888:
        raise ValueError("Unexpected Bonds section layout")
    lines[bond_indices[-1] + 1:bond_indices[-1] + 1] = bond_rows
    return "\n".join(lines) + "\n"


def repack_loaded(source: str, relaxed: str) -> str:
    """Keep full QuickFF/TraPPE coefficients while updating all atom coordinates."""
    original_sections = source_sections(source)
    relaxed_sections = source_sections(relaxed)
    original_atoms = {int(row[0]): row for row in nonempty(original_sections["Atoms"])}
    relaxed_atoms = {int(row[0]): row for row in nonempty(relaxed_sections["Atoms"])}
    if original_atoms.keys() != relaxed_atoms.keys():
        raise ValueError("Guest shakedown changed atom IDs")
    for atom_id in original_atoms:
        old, new = original_atoms[atom_id], relaxed_atoms[atom_id]
        if old[1:3] != new[1:3] or abs(float(old[3]) - float(new[3])) > 1e-6:
            raise ValueError(f"Guest shakedown changed atom identity {atom_id}")
    old_bonds = {(int(row[1]), frozenset((int(row[2]), int(row[3]))))
                 for row in nonempty(original_sections["Bonds"])}
    new_bonds = {(int(row[1]), frozenset((int(row[2]), int(row[3]))))
                 for row in nonempty(relaxed_sections["Bonds"])}
    if old_bonds != new_bonds:
        raise ValueError("Guest shakedown changed bond topology")
    lines = source.splitlines(keepends=True)
    for name in ("xlo xhi", "ylo yhi", "zlo zhi", "xy xz yz"):
        match = re.search(rf"(?m)^\s*[^\n]*\s+{re.escape(name)}\s*$", relaxed)
        indices = [i for i, line in enumerate(lines) if line.strip().endswith(name)]
        if match is None or len(indices) != 1:
            raise ValueError(f"Missing box field {name}")
        lines[indices[0]] = match.group(0).strip() + "\n"
    in_atoms = False
    changed = 0
    for i, line in enumerate(lines):
        if line.strip() == "Atoms":
            in_atoms = True
            continue
        if in_atoms and line.strip() == "Bonds":
            break
        if in_atoms and re.match(r"^\s*\d+\s", line):
            fields = line.split("#", 1)[0].split()
            target = relaxed_atoms[int(fields[0])]
            fields[4:7] = target[4:7]
            if len(target) >= 10:
                fields = fields[:7] + target[7:10]
            lines[i] = "    " + " ".join(fields) + "\n"
            changed += 1
    if changed != len(original_atoms):
        raise ValueError("Not all guest shakedown coordinates were transferred")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--guests", type=int, default=16,
                        help="initial test occupancy; 16 guests means one CO2 per four-Al cell")
    parser.add_argument("--trials", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--host-clearance", type=float, default=2.5)
    parser.add_argument("--guest-clearance", type=float, default=2.4)
    parser.add_argument("--source-data", type=Path,
                        help="Full-coefficient QuickFF host data; skips the legacy CCDC repack")
    parser.add_argument("--source-description", type=str,
                        default="pressure_induced_CP_to_LP_interpolation_25_percent_fixed_cell_relaxed")
    args = parser.parse_args()
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repacked = out / "narrow_host_quickff.data"
    source_path = args.source_data.resolve() if args.source_data else SOURCE
    if args.source_data:
        write_once(repacked, source_path.read_text(encoding="utf-8"))
    else:
        subprocess.run([sys.executable, str(ROOT / "scripts/repack_module_d_np_relaxation.py"),
                        str(SOURCE), str(repacked)], check=True)
    host = read(repacked, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    guests, placement = place_guests(host, args.guests, args.trials, args.seed,
                                     args.host_clearance, args.guest_clearance)
    write_once(out / "loaded_start.data", insert_guests(repacked.read_text(), guests))
    assets = out / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("lammps.table", "eibonded.table", "co2_cross.table"):
        source = POTENTIAL / name
        target = assets / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Potential table changed: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    potential = json.loads(CONFIG.read_text())["benchmark"]["flexibility"]["potential"]
    coefficients = potential["coefficients"]
    pre_data = [line for line in coefficients if line.startswith(("special_bonds ", "pair_modify "))]
    post_data = [line for line in coefficients if line not in pre_data]
    commands = [
        ("# Exploratory CO2-loaded narrow cell from a CP-to-LP interpolation; NOT a validated NP phase"
         if not args.source_data else
         "# Exploratory CO2-loaded narrow cell from an independent dry NP template; NOT a validated NP phase"),
        "units real", "atom_style full", "boundary p p p", "dielectric 1",
        *potential["styles"], "box tilt large", *pre_data,
        "read_data loaded_start.data", *post_data,
        "group framework type 1:8", "group guest type 9:10",
        "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
        "compute cross_pair framework group/group guest pair yes kspace no",
        "compute cross_kspace framework group/group guest pair no kspace yes",
        "variable E_cross equal c_cross_pair+c_cross_kspace",
        "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol v_E_cross",
        "thermo 1", "run 0", "",
    ]
    write_once(out / "singlepoint.in", "\n".join(commands))
    shakedown = commands[:-2] + [
        "thermo 20", "run 0", "timestep 0.25",
        "velocity guest create 298.0 12345 mom yes rot yes dist gaussian",
        "fix guestmd guest rigid/nvt/small molecule temp 298.0 298.0 100.0 reinit no",
        "run 200", "unfix guestmd", "write_data guest_shakedown.data", "",
    ]
    write_once(out / "guest_shakedown.in", "\n".join(shakedown))
    shakedown_data = out / "guest_shakedown.data"
    if shakedown_data.is_file():
        write_once(out / "loaded_shakedown_with_images.data",
                   repack_loaded((out / "loaded_start.data").read_text(),
                                 shakedown_data.read_text()))
        from_data = [
            "# Exploratory loaded variable-cell tendency from full-coefficient data",
            "units real", "atom_style full", "boundary p p p", "dielectric 1",
            *potential["styles"], "box tilt large", *pre_data,
            "read_data loaded_shakedown_with_images.data", *post_data,
            "group framework type 1:8", "group guest type 9:10",
            "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
            "compute cross_pair framework group/group guest pair yes kspace no",
            "compute cross_kspace framework group/group guest pair no kspace yes",
            "variable E_cross equal c_cross_pair+c_cross_kspace",
            "timestep 0.25",
            "velocity framework create 298.0 117075 mom yes rot no dist gaussian",
            "velocity guest create 298.0 12345 mom yes rot yes dist gaussian",
            "fix guestmd guest rigid/nvt/small molecule temp 298.0 298.0 100.0 reinit no",
            "fix hostmd framework npt temp 298.0 298.0 100.0 tri 4.934616 4.934616 1000.0 dilate all mtk yes flip no",
            "compute globaltemp all temp", "compute_modify globaltemp dynamic/dof yes",
            "compute globalpress all pressure globaltemp", "fix_modify hostmd press globalpress",
            "thermo_style custom step temp pe fmax press pxx pyy pzz pxy pxz pyz vol v_E_cross",
            "thermo 100", "thermo_modify lost error flush yes",
            "run 1000", "unfix guestmd", "unfix hostmd",
            "write_data loaded_npt_0p25ps.data", "",
        ]
        write_once(out / "loaded_npt_with_images.in", "\n".join(from_data))
    manifest = {
        "status": "exploratory_loaded_seed_not_validated_np",
        "source": str(source_path.relative_to(ROOT)),
        "source_sha256": sha256(source_path.read_bytes()).hexdigest(),
        "source_phase_path": args.source_description,
        "reference_np_model_volume_A3_per_4Al": 1046.0,
        "host_volume_A3_per_4Al": float(host.get_volume() / 16),
        "guest_count": args.guests,
        "guests_per_4Al_cell": args.guests / 16,
        "random_seed": args.seed,
        "host_clearance_A": args.host_clearance,
        "guest_clearance_A": args.guest_clearance,
        "placement": placement,
        "loaded_start_sha256": sha256((out / "loaded_start.data").read_bytes()).hexdigest(),
        "limitations": ["Steric placement is not an adsorption equilibrium or a free-energy calculation.",
                        "The starting host is mechanically strained and phase identity remains unverified."],
    }
    write_once(out / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
