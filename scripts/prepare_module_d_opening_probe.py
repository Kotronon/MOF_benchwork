#!/usr/bin/env python3
"""Prepare fixed-cell QuickFF probes along exploratory CP-to-LP path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from ase.calculators.lammps.coordinatetransform import Prism
from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_d.mil53 import nonempty, source_sections  # noqa: E402

NP = ROOT / "data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data"  # CP; legacy filename.
LP = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
POTENTIAL = ROOT / "data/module_d/mil53_co2_pilot"
CONFIG = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
DEFAULT_OUT = ROOT / "outputs/module_D_mil53_co2/opening_probe_v1"
Z_OF_TYPE = {1: 13, 2: 6, 3: 6, 4: 6, 5: 1, 6: 1, 7: 8, 8: 8, 9: 6, 10: 8}


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise FileExistsError(f"Existing file differs: {path}")
    if not path.exists():
        path.write_text(content)


def replace_geometry(source: str, positions: np.ndarray, cell: np.ndarray) -> str:
    """Preserve the QuickFF topology and coefficients; rotate the ASE cell for LAMMPS."""
    prism = Prism(cell)
    lx, ly, lz, xy, xz, yz = prism.get_lammps_prism()
    coordinates = prism.vector_to_lammps(positions, wrap=True)
    bounds = {
        "xlo xhi": f"0 {lx:.15g} xlo xhi",
        "ylo yhi": f"0 {ly:.15g} ylo yhi",
        "zlo zhi": f"0 {lz:.15g} zlo zhi",
        "xy xz yz": f"{xy:.15g} {xz:.15g} {yz:.15g} xy xz yz",
    }
    section = "header"
    updated = set()
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped in {"Atoms", "Bonds"}:
            section = stripped
        suffix = next((label for label in bounds if stripped.endswith(label)), None)
        if section == "header" and suffix is not None:
            lines.append(bounds[suffix])
            continue
        if section == "Atoms" and re.match(r"^\d+\s", stripped):
            fields = line.split("#", 1)[0].split()
            atom_id = int(fields[0])
            if atom_id < 1 or atom_id > len(positions) or atom_id in updated:
                raise ValueError(f"Unexpected atom ID {atom_id}")
            fields[4:7] = [f"{x:.15g}" for x in coordinates[atom_id - 1]]
            lines.append("    " + " ".join(fields))
            updated.add(atom_id)
        else:
            lines.append(line)
    if updated != set(range(1, len(positions) + 1)):
        raise ValueError("Atom IDs do not follow the expected QuickFF order")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.directory.resolve()
    np_source, lp_source = NP.read_text(), LP.read_text()
    np_ids = [(r[0], r[1], r[2], r[3]) for r in nonempty(source_sections(np_source)["Atoms"])]
    lp_ids = [(r[0], r[1], r[2], r[3]) for r in nonempty(source_sections(lp_source)["Atoms"])]
    if np_ids != lp_ids:
        raise ValueError("CP and LP atom IDs, molecule IDs, types or charges differ")
    a = read(NP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    b = read(LP, format="lammps-data", atom_style="full", Z_of_type=Z_OF_TYPE)
    start = a.get_scaled_positions(wrap=True)
    delta = b.get_scaled_positions(wrap=True) - start
    delta -= np.rint(delta)
    potential = json.loads(CONFIG.read_text())["benchmark"]["flexibility"]["potential"]
    coefficients = potential["coefficients"]
    pre_data = [line for line in coefficients if line.startswith(("special_bonds ", "pair_modify "))]
    post_data = [line for line in coefficients if line not in pre_data]
    assets = out / "assets/potential"
    assets.mkdir(parents=True, exist_ok=True)
    for filename in ("lammps.table", "eibonded.table", "co2_cross.table"):
        source, target = POTENTIAL / filename, assets / filename
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"Existing potential table differs: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    manifest = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        label = f"open_{round(alpha * 100):03d}"
        cell = (1 - alpha) * a.cell.array + alpha * b.cell.array
        positions = ((start + alpha * delta) % 1) @ cell
        write_once(out / f"{label}.data", replace_geometry(np_source, positions, cell))
        commands = [
            f"# Exploratory NP-to-LP path, alpha={alpha:g}; fixed coordinates and cell",
            "units real", "atom_style full", "boundary p p p", "dielectric 1",
            *potential["styles"], "box tilt large", *pre_data,
            f"read_data {label}.data", *post_data,
            "neighbor 2.0 multi", "neigh_modify every 1 delay 0 check yes",
            "thermo_style custom step pe fmax fnorm press pxx pyy pzz pxy pxz pyz vol",
            "thermo 1", "run 0", "",
        ]
        write_once(out / f"{label}_singlepoint.in", "\n".join(commands))
        if alpha in (0.25, 0.5):
            relaxed = commands[:-1] + [
                "min_style fire", "minimize 0.0 1.0e-3 2000 20000",
                f"write_data {label}_minimized.data", "",
            ]
            relaxed[0] = f"# Exploratory alpha={alpha:g}; fixed-cell atomic relaxation"
            write_once(out / f"{label}_fixedcell_min.in", "\n".join(relaxed))
        manifest.append({"label": label, "alpha_np_to_lp": alpha,
                         "volume_per_four_al_A3": float(abs(np.linalg.det(cell)) / 16),
                         "status": "exploratory_unrelaxed_not_a_validated_phase"})
    write_once(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
