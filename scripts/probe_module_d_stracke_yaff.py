#!/usr/bin/env python3
"""Evaluate public MIL-53(Al)/CO2 snapshots with their published Yaff parameters.

This is a fixed-geometry diagnostic, not an osmotic MC/MD simulation. The
published checkpoint supplies host atom types and bonds; the CIFs retain its
atom order, followed by O-C-O guest triples.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy

# Yaff 1.6 imports scipy.random, removed from recent SciPy. This local alias
# leaves the installed NumPy/SciPy distributions and files untouched.
if not hasattr(scipy, "random"):
    scipy.random = np.random

from ase.io import read  # noqa: E402
from molmod.units import angstrom, bar, kjmol  # noqa: E402
from yaff import ForceField, System, log  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/module_d/stracke_2025_co2_reference"
SOURCE = REFERENCE / "source_model"
SNAPSHOTS = (
    "V_911.333_11.cif",
    "V_1067.33_20.cif",
    "V_1362_37.cif",
    "V_1500.66_45.cif",
)


def build_system(cif: Path, host: System, guest: System) -> tuple[System, int]:
    atoms = read(cif)
    if len(host.numbers) != 912 or len(guest.numbers) != 3:
        raise ValueError("Unexpected source checkpoint atom count")
    if (len(atoms) - host.natom) % 3:
        raise ValueError("CIF does not contain complete CO2 triples")
    count = (len(atoms) - host.natom) // 3
    expected = np.concatenate((host.numbers, np.tile(guest.numbers, count)))
    if not np.array_equal(atoms.numbers, expected):
        raise ValueError("CIF atom order differs from published checkpoints")
    host_types = host.ffatypes[host.ffatype_ids]
    guest_types = guest.ffatypes[guest.ffatype_ids]
    types = np.concatenate((host_types, np.tile(guest_types, count)))
    # Supplying explicit ids avoids Yaff 1.6's list-to-array copy=False path,
    # which raises under NumPy 2 even though the force-field data are valid.
    unique_types, type_ids = np.unique(types, return_inverse=True)
    bonds = [host.bonds]
    for i in range(count):
        offset = host.natom + i * 3
        bonds.append(guest.bonds + offset)
    system = System(
        expected,
        np.asarray(atoms.positions) * angstrom,
        ffatypes=unique_types,
        ffatype_ids=type_ids,
        bonds=np.vstack(bonds),
        rvecs=np.asarray(atoms.cell) * angstrom,
    )
    return system, count


def evaluate(cif: Path, host: System, guest: System, rcut_angstrom: float) -> dict:
    parsed_cif = (REFERENCE / "derived/V_1362_37_Al_fixed.cif"
                  if cif.name == "V_1362_37.cif" else cif)
    system, count = build_system(parsed_cif, host, guest)
    ff = ForceField.generate(system, str(SOURCE / "pars.txt"), rcut=rcut_angstrom * angstrom)
    gradient = np.zeros_like(system.pos)
    virial = np.zeros((3, 3))
    energy = ff.compute(gpos=gradient, vtens=virial)
    volume = system.cell.volume
    pressure_bar = -float(np.trace(virial)) / (3.0 * volume * bar)
    return {
        "cif": str(cif.relative_to(ROOT)),
        "sha256": sha256(cif.read_bytes()).hexdigest(),
        "parsed_cif": str(parsed_cif.relative_to(ROOT)),
        "host_atoms": host.natom,
        "co2_count": count,
        "cell_volume_A3_per_4Al": float(volume / angstrom**3 / 12),
        "energy_kJmol_supercell": float(energy / kjmol),
        "max_host_force_kJmol_A": float(np.max(np.linalg.norm(gradient[:host.natom], axis=1)) * angstrom / kjmol),
        "max_guest_force_kJmol_A": float(np.max(np.linalg.norm(gradient[host.natom:], axis=1)) * angstrom / kjmol),
        "instantaneous_configurational_pressure_GPa": pressure_bar * 1e-4,
        "parts_kJmol_supercell": {part.name: float(part.energy / kjmol) for part in ff.parts},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/module_d_stracke_yaff_2026-12-06/one_point.json")
    parser.add_argument("--rcut-A", type=float, default=15.0)
    args = parser.parse_args()
    if args.rcut_A <= 0:
        parser.error("--rcut-A must be positive")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Existing result is preserved: {output}")
    log.set_level(log.silent)
    host = System.from_file(str(SOURCE / "init_30.chk"))
    guest = System.from_file(str(SOURCE / "CO2.chk"))
    results = [evaluate(REFERENCE / "300K" / name, host, guest, args.rcut_A) for name in SNAPSHOTS]
    report = {
        "model": "Stracke/Evans 2025 published Yaff pars.txt, init_30.chk, CO2.chk",
        "parameter_sha256": sha256((SOURCE / "pars.txt").read_bytes()).hexdigest(),
        "rcut_A": args.rcut_A,
        "temperature_K": None,
        "method": "fixed-geometry force/energy/virial evaluation; no thermal equilibration",
        "results": results,
        "limitations": [
            "Different CO2 counts prevent direct energy comparison between snapshots.",
            "Instantaneous configurational virial omits kinetic pressure and is not an equilibrium pressure.",
            "The CIFs are published simulated snapshots, not independently equilibrated local trajectories.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "results": results}, indent=2))


if __name__ == "__main__":
    main()
