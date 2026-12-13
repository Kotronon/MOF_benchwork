#!/usr/bin/env python3
"""Short native-Yaff, fixed-loading, free-volume MIL-53/CO2 MD smoke test.

No compiled MC/MD wrappers or LAMMPS bridge are used. This is intentionally a
bounded integrator check; it cannot establish a phase transition or isotherm.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import scipy

if not hasattr(scipy, "random"):
    scipy.random = np.random

from molmod.units import angstrom, bar, femtosecond, kelvin, kjmol  # noqa: E402
from yaff import (ForceField, MTKBarostat, NHCThermostat, System,  # noqa: E402
                  TBCombination, VerletIntegrator, log)

from probe_module_d_stracke_yaff import REFERENCE, ROOT, SOURCE, build_system  # noqa: E402


PHASES = {
    "np": REFERENCE / "300K/V_911.333_11.cif",
    "lp": REFERENCE / "300K/V_1500.66_45.cif",
}


def run_phase(name: str, host: System, guest: System, args: argparse.Namespace) -> dict:
    path = PHASES[name]
    system, count = build_system(path, host, guest)
    system.set_standard_masses()
    ff = ForceField.generate(system, str(SOURCE / "pars.txt"), rcut=15 * angstrom)
    initial_volume = system.cell.volume / angstrom**3 / 12
    initial_energy = ff.compute() / kjmol
    np.random.seed(args.seed + (0 if name == "np" else 1))
    thermostat = NHCThermostat(temp=args.temperature_K * kelvin,
                               timecon=100 * femtosecond, chainlength=3)
    barostat = MTKBarostat(ff, temp=args.temperature_K * kelvin,
                           press=args.pressure_bar * bar,
                           timecon=1000 * femtosecond,
                           anisotropic=True, vol_constraint=False)
    start = time.monotonic()
    integrator = VerletIntegrator(ff, args.timestep_fs * femtosecond,
                                  hooks=[TBCombination(thermostat, barostat)],
                                  temp0=args.temperature_K * kelvin)
    integrator.run(args.steps)
    elapsed = time.monotonic() - start
    final_volume = system.cell.volume / angstrom**3 / 12
    final_energy = ff.compute() / kjmol
    if not np.all(np.isfinite(system.pos)) or not np.isfinite(final_volume) or final_volume <= 0:
        raise ValueError(f"Non-finite or invalid {name} state")
    return {
        "phase_start": name,
        "source_cif": str(path.relative_to(ROOT)),
        "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "co2_count": count,
        "steps": integrator.counter,
        "elapsed_s": elapsed,
        "initial_volume_A3_per_4Al": float(initial_volume),
        "final_volume_A3_per_4Al": float(final_volume),
        "initial_potential_kJmol_supercell": float(initial_energy),
        "final_potential_kJmol_supercell": float(final_energy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--temperature-K", type=float, default=300.0)
    parser.add_argument("--pressure-bar", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/module_d_stracke_yaff_2026-12-06/npt_probe.json")
    args = parser.parse_args()
    if args.steps <= 0 or args.timestep_fs <= 0 or args.temperature_K <= 0 or args.pressure_bar < 0:
        parser.error("Steps, timestep and temperature must be positive; pressure cannot be negative")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Existing result is preserved: {output}")
    log.set_level(log.silent)
    host = System.from_file(str(SOURCE / "init_30.chk"))
    guest = System.from_file(str(SOURCE / "CO2.chk"))
    results = [run_phase(phase, host, guest, args) for phase in PHASES]
    report = {
        "model": "Stracke/Evans 2025 published Yaff parameters",
        "method": "native Yaff NHC/MTK NPT, anisotropic, unconstrained volume, fixed guest count",
        "temperature_K": args.temperature_K,
        "pressure_bar": args.pressure_bar,
        "timestep_fs": args.timestep_fs,
        "seed": args.seed,
        "results": results,
        "limitations": ["Short smoke test only; no equilibrium phase assignment.",
                        "Guest number is held fixed and differs between NP and LP."],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "results": results}, indent=2))


if __name__ == "__main__":
    main()
