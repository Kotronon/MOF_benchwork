#!/usr/bin/env python3
"""Short 298 K NVT/NPT smoke test of the full loaded Stracke MIL-53 cell.

This uses uMOF-MH, a different potential from the published Yaff model and
the project's QuickFF/TraPPE model. It is not a phase or isotherm validation.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase import Atoms, units
from ase.calculators.lammps.coordinatetransform import Prism
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

SOURCE = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_full_mh_cell5bar_continue3_v1/cell_final.extxyz"
CHECKPOINT = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/stracke_2025_1067_full_mh_298K_seed12345_v1"
GPA_PER_EV_A3 = 160.21766208


def triangularize(atoms: Atoms) -> Atoms:
    prism = Prism(atoms.cell.array)
    lx, ly, lz, xy, xz, yz = prism.get_lammps_prism()
    cell = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])
    positions = prism.vector_to_lammps(atoms.positions, wrap=True)
    result = Atoms(atoms.get_chemical_symbols(), positions=positions, cell=cell, pbc=True)
    if not np.isclose(result.get_volume(), atoms.get_volume(), rtol=1e-10):
        raise ValueError("Cell rotation changed the volume")
    for i, j in ((0, 1), (76, 77), (912, 913), (913, 914)):
        if not np.isclose(result.get_distance(i, j, mic=True),
                          atoms.get_distance(i, j, mic=True), atol=1e-6):
            raise ValueError(f"Cell rotation changed distance {i}-{j}")
    return result


def measures(atoms: Atoms) -> dict:
    forces = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    result = {
        "temperature_K": float(atoms.get_temperature()),
        "volume_A3_per_4Al": float(atoms.get_volume() / 12),
        "mean_pressure_GPa": float(-np.trace(stress) / 3 * GPA_PER_EV_A3),
        "max_abs_stress_component_GPa": float(np.abs(stress * GPA_PER_EV_A3).max()),
        "max_force_norm_eV_A": float(np.linalg.norm(forces, axis=1).max()),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Non-finite MD observable")
    if not 700.0 < result["volume_A3_per_4Al"] < 2000.0:
        raise ValueError(f"Cell volume left the exploratory safety interval: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--temperature-K", type=float, default=298.0)
    parser.add_argument("--pressure-bar", type=float, default=5.0)
    parser.add_argument("--timestep-fs", type=float, default=0.25)
    parser.add_argument("--nvt-steps", type=int, default=400)
    parser.add_argument("--npt-steps", type=int, default=400)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--nvt-friction-per-fs", type=float, default=0.01)
    parser.add_argument("--npt-thermostat-time-fs", type=float, default=50.0)
    parser.add_argument("--npt-barostat-time-fs", type=float, default=500.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.temperature_K <= 0 or args.pressure_bar < 0 or args.timestep_fs <= 0
            or min(args.nvt_steps, args.npt_steps, args.sample_every) < 1
            or min(args.nvt_friction_per_fs, args.npt_thermostat_time_fs,
                   args.npt_barostat_time_fs) <= 0):
        parser.error("Temperature, timestep and step counts must be positive; pressure nonnegative")
    source = args.source.resolve()
    atoms = read(source, format="cif" if source.suffix.lower() == ".cif" else "extxyz")
    if sum(atom.symbol == "Al" for atom in atoms) != 48 or len(atoms) < 912 or (len(atoms) - 912) % 3:
        raise ValueError("Expected full 912-host-atom model cell with whole CO2 molecules")
    co2_molecules = (len(atoms) - 912) // 3
    atoms = triangularize(atoms)
    setup = {
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "atoms": len(atoms),
        "co2_molecules": co2_molecules,
        "temperature_K": args.temperature_K,
        "pressure_bar": args.pressure_bar,
        "timestep_fs": args.timestep_fs,
        "nvt_steps": args.nvt_steps,
        "npt_steps": args.npt_steps,
        "seed": args.seed,
        "nvt_friction_per_fs": args.nvt_friction_per_fs,
        "npt_thermostat_time_fs": args.npt_thermostat_time_fs,
        "npt_barostat_time_fs": args.npt_barostat_time_fs,
        "initial_volume_A3_per_4Al": float(atoms.get_volume() / 12),
        "triangular_cell_A": atoms.cell.array.tolist(),
    }
    if args.dry_run:
        print(json.dumps({"status": "input_check_only", **setup}, indent=2))
        return
    if not CHECKPOINT.is_file():
        parser.error(f"Missing model: {CHECKPOINT}")
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Existing MD result is preserved: {report_path}")
    atoms.calc = calculator(CHECKPOINT, model="mh", head="r2scan+d4",
                            device=args.device, dtype=args.dtype)
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature_K, rng=rng)
    Stationary(atoms)
    timestep = args.timestep_fs * units.fs
    history = out / "history.csv"
    history.write_text("phase,step,time_ps,temperature_K,volume_A3_per_4Al,mean_pressure_GPa,max_abs_stress_component_GPa,max_force_norm_eV_A\n")
    trajectory = out / "trajectory.extxyz"

    def save(phase: str, step: int) -> None:
        m = measures(atoms)
        with history.open("a", encoding="utf-8") as handle:
            handle.write(f"{phase},{step},{step * args.timestep_fs / 1000:.7f},"
                         f"{m['temperature_K']:.5f},{m['volume_A3_per_4Al']:.7f},"
                         f"{m['mean_pressure_GPa']:.7f},"
                         f"{m['max_abs_stress_component_GPa']:.7f},"
                         f"{m['max_force_norm_eV_A']:.7f}\n")
        write(trajectory, atoms, format="extxyz", append=True)

    initial = measures(atoms)
    save("nvt", 0)
    nvt = Langevin(atoms, timestep, temperature_K=args.temperature_K,
                   friction=args.nvt_friction_per_fs / units.fs, rng=rng)
    nvt.attach(lambda: save("nvt", nvt.nsteps), interval=args.sample_every)
    nvt.run(args.nvt_steps)
    after_nvt = measures(atoms)
    write(out / "after_nvt.extxyz", atoms, format="extxyz")

    # A gentle barostat for a smoke test; these timescales are not validated
    # for MIL-53 and must be varied before using any equilibrium result.
    ptime = args.npt_barostat_time_fs * units.fs
    bulk_modulus = 0.05  # eV/A^3, exploratory numerical coupling only
    npt = NPT(atoms, timestep, temperature_K=args.temperature_K,
              externalstress=args.pressure_bar * units.bar,
              ttime=args.npt_thermostat_time_fs * units.fs,
              pfactor=ptime * ptime * bulk_modulus,
              mask=(1, 1, 1), logfile=str(out / "npt.log"),
              loginterval=args.sample_every)
    save("npt", 0)
    npt.attach(lambda: save("npt", npt.nsteps), interval=args.sample_every)
    npt.run(args.npt_steps)
    final = measures(atoms)
    write(out / "after_npt.extxyz", atoms, format="extxyz")
    report = {
        "status": "short_298K_NVT_NPT_smoke_not_phase_validation",
        "setup": setup,
        "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "model": "uMOF-MH r2scan+d4",
        "device": args.device,
        "dtype": args.dtype,
        "nvt_friction_per_fs": args.nvt_friction_per_fs,
        "npt_thermostat_time_fs": args.npt_thermostat_time_fs,
        "npt_barostat_time_fs": args.npt_barostat_time_fs,
        "npt_assumed_bulk_modulus_eV_A3": bulk_modulus,
        "initial": initial,
        "after_nvt": after_nvt,
        "after_npt": final,
        "limitations": [
            "The source cell was not validated as an equilibrium state under this ML potential.",
            f"This run fixes {co2_molecules} CO2 molecules and has no gas reservoir or exchange moves.",
            "Short trajectories and uncalibrated barostat timescales do not establish NP persistence.",
            "uMOF-MH differs from the published Yaff and local QuickFF/TraPPE potentials.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(report_path), "initial": initial,
                      "after_nvt": after_nvt, "after_npt": final}, indent=2))


if __name__ == "__main__":
    main()
