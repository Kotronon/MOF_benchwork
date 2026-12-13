#!/usr/bin/env python3
"""One continuous CO2-loaded MIL-53 MD with imposed NP-to-LP cell opening.

This is a mechanical, finite-rate driving experiment. It does not simulate
adsorption, nor does it locate a spontaneous equilibrium phase transition.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.module_c_mlips.umof_profiles import calculator  # noqa: E402

SOURCE = ROOT / "outputs/module_D_mil53_co2/stracke_2025_980_full_mh_298K_np_quick_v1/after_npt.extxyz"
TARGET = ROOT / "data/module_d/stracke_2025_co2_reference/300K/V_1500.66_45.cif"
MODEL = ROOT / "external/umof_models/uMOF-MH.model"
OUT = ROOT / "outputs/module_D_mil53_co2/np_lp_driven_opening_298K_v1"
GPA_PER_EV_A3 = 160.21766208


def observe(atoms) -> dict:
    force = np.asarray(atoms.get_forces(), dtype=float)
    stress = np.asarray(atoms.get_stress(voigt=False), dtype=float)
    result = {
        "temperature_K": float(atoms.get_temperature()),
        "volume_A3_per_4Al": float(atoms.get_volume() / 12),
        "pressure_GPa": float(-np.trace(stress) / 3 * GPA_PER_EV_A3),
        "max_force_eV_A": float(np.linalg.norm(force, axis=1).max()),
        "energy_eV": float(atoms.get_potential_energy()),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError(f"Non-finite MD observable: {result}")
    if not 700 < result["volume_A3_per_4Al"] < 2000:
        raise ValueError(f"Volume left the monitored interval: {result}")
    if result["temperature_K"] > 3000 or result["max_force_eV_A"] > 100:
        raise ValueError(f"Unstable driven trajectory: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--stages", type=int, default=20)
    parser.add_argument("--steps-per-stage", type=int, default=6)
    parser.add_argument("--release-steps", type=int, default=80)
    parser.add_argument("--release-sample-every", type=int, default=10)
    parser.add_argument("--timestep-fs", type=float, default=0.25)
    parser.add_argument("--driving-friction-per-fs", type=float, default=0.05)
    parser.add_argument("--guest-strain-mode", choices=("molecule_center", "affine"),
                        default="molecule_center")
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.stages, args.steps_per_stage, args.release_steps,
           args.release_sample_every) < 1 or args.timestep_fs <= 0 or args.driving_friction_per_fs <= 0:
        parser.error("All step counts and the timestep must be positive")
    atoms = read(SOURCE, format="extxyz")
    target = read(TARGET, format="cif")
    if len(atoms) != 1026 or len(target) != 1194 or sum(a.symbol == "Al" for a in atoms) != 48:
        raise ValueError("Expected full 38-CO2 NP cell and 94-CO2 LP reference")
    start_cell = atoms.cell.array.copy()
    end_cell = target.cell.array.copy()
    if not np.allclose(start_cell[np.triu_indices(3, 1)], 0, atol=1e-8):
        raise ValueError("NP cell is not in lower-triangular orientation")
    if not np.allclose(end_cell[np.triu_indices(3, 1)], 0, atol=1e-8):
        raise ValueError("LP target cell is not in lower-triangular orientation")
    setup = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE.read_bytes()).hexdigest(),
        "target": str(TARGET.relative_to(ROOT)),
        "target_sha256": sha256(TARGET.read_bytes()).hexdigest(),
        "atoms": len(atoms), "co2_molecules_fixed": 38,
        "temperature_setpoint_K": 298.0, "release_pressure_bar": 5.0,
        "start_volume_A3_per_4Al": float(atoms.get_volume() / 12),
        "target_volume_A3_per_4Al": float(target.get_volume() / 12),
        "stages": args.stages, "steps_per_stage": args.steps_per_stage,
        "release_steps": args.release_steps, "timestep_fs": args.timestep_fs,
        "driving_friction_per_fs": args.driving_friction_per_fs,
        "guest_strain_mode": args.guest_strain_mode,
        "seed": args.seed,
    }
    if args.dry_run:
        print(json.dumps({"status": "input_check_only", **setup}, indent=2))
        return
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise FileExistsError("Existing result is preserved")
    atoms.calc = calculator(MODEL, model="mh", head="r2scan+d4",
                            device=args.device, dtype="float32")
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=298.0, rng=rng)
    Stationary(atoms)
    dt = args.timestep_fs * units.fs
    history = out / "history.csv"
    history.write_text("segment,step,progress,time_fs,temperature_K,volume_A3_per_4Al,pressure_GPa,max_force_eV_A,energy_eV\n")
    trajectory = out / "trajectory.extxyz"
    records = []

    def save(segment: str, step: int, progress: float, elapsed_fs: float) -> None:
        result = observe(atoms)
        result.update(segment=segment, step=step, progress=progress, time_fs=elapsed_fs)
        records.append(result)
        with history.open("a", encoding="utf-8") as handle:
            handle.write(f"{segment},{step},{progress:.6f},{elapsed_fs:.5f},"
                         f"{result['temperature_K']:.5f},{result['volume_A3_per_4Al']:.7f},"
                         f"{result['pressure_GPa']:.7f},{result['max_force_eV_A']:.7f},"
                         f"{result['energy_eV']:.7f}\n")
        atoms.info["segment"] = segment
        atoms.info["opening_progress"] = progress
        atoms.info["time_fs"] = elapsed_fs
        write(trajectory, atoms, format="extxyz", append=trajectory.exists())
        print(f"{segment} {step}: V={result['volume_A3_per_4Al']:.2f} A3/4Al, "
              f"T={result['temperature_K']:.1f} K, Fmax={result['max_force_eV_A']:.2f} eV/A", flush=True)

    save("driven", 0, 0.0, 0.0)
    dynamics = Langevin(atoms, dt, temperature_K=298.0,
                        friction=args.driving_friction_per_fs / units.fs, rng=rng)
    for stage in range(1, args.stages + 1):
        progress = stage / args.stages
        if args.guest_strain_mode == "molecule_center":
            guest_rel = [(start, atoms.get_distance(start + 1, start, mic=True, vector=True),
                          atoms.get_distance(start + 1, start + 2, mic=True, vector=True))
                         for start in range(912, len(atoms), 3)]
        atoms.set_cell((1 - progress) * start_cell + progress * end_cell,
                       scale_atoms=True)
        if args.guest_strain_mode == "molecule_center":
            for start, left, right in guest_rel:
                atoms.positions[start] = atoms.positions[start + 1] + left
                atoms.positions[start + 2] = atoms.positions[start + 1] + right
        dynamics.run(args.steps_per_stage)
        save("driven", stage, progress, stage * args.steps_per_stage * args.timestep_fs)
    write(out / "after_driving.extxyz", atoms, format="extxyz")

    # Release the prescribed strain and observe the immediate response at 5 bar.
    ptime = 500 * units.fs
    barostat = NPT(atoms, dt, temperature_K=298.0,
                   externalstress=5 * units.bar, ttime=50 * units.fs,
                   pfactor=ptime * ptime * 0.05, mask=(1, 1, 1))
    for step in range(args.release_sample_every, args.release_steps + 1,
                      args.release_sample_every):
        barostat.run(min(args.release_sample_every, args.release_steps - barostat.nsteps))
        save("released", barostat.nsteps, 1.0,
             (args.stages * args.steps_per_stage + barostat.nsteps) * args.timestep_fs)
    if barostat.nsteps < args.release_steps:
        barostat.run(args.release_steps - barostat.nsteps)
        save("released", barostat.nsteps, 1.0,
             (args.stages * args.steps_per_stage + barostat.nsteps) * args.timestep_fs)
    write(out / "after_release.extxyz", atoms, format="extxyz")
    report = {
        "status": "completed_driven_opening_not_spontaneous_phase_transition",
        "setup": setup,
        "model": "uMOF-MH r2scan+d4 float32",
        "model_sha256": sha256(MODEL.read_bytes()).hexdigest(),
        "initial": records[0], "after_driving": next(r for r in reversed(records) if r["segment"] == "driven"),
        "after_release": records[-1],
        "trajectory_frames": len(records),
        "limitations": [
            "The NP-to-LP cell path is externally imposed; no spontaneous transition is observed.",
            "The CO2 count is fixed at 38; adsorption and desorption are absent.",
            "The short release cannot establish LP metastability or equilibrium.",
            "The source NP geometry and uMOF-MH potential were not phase validated.",
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(out / "report.json"), "after_driving": report["after_driving"],
                      "after_release": report["after_release"]}, indent=2))


if __name__ == "__main__":
    main()
