#!/usr/bin/env python3
"""Unattended, time-bounded MIL-53(Al)/CO2 Yaff pilot in a tmux session.

GCMC samples a fixed host; the subsequent free-cell MD is a staged pressure
jump, not a validated osmotic-ensemble simulation. No phase is fitted to the
experimental isotherm.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time

import numpy as np
import scipy

if not hasattr(scipy, "random"):
    scipy.random = np.random
if not hasattr(np, "unicode"):
    np.unicode = np.str_

from ase.io import read  # noqa: E402
import h5py  # noqa: E402
from molmod.units import angstrom, bar, femtosecond, kelvin  # noqa: E402
from yaff import (ForceField, MTKBarostat, NHCThermostat,  # noqa: E402
                  System, TBCombination, VerletIntegrator, log)
from yaff.pes.eos import PREOS  # noqa: E402
from yaff.sampling.mc import GCMC  # noqa: E402
from yaff.sampling.io import RestartWriter  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/module_d/stracke_2025_co2_reference"
SOURCE = REFERENCE / "source_model"
DEFAULT_DIR = ROOT / "outputs/module_D_mil53_co2/yaff_automatic_46h_v1"
NIST = ROOT / "reports/module_d_cause_audit_2026-11-23/nist_reference_audit.json"
HOST_ATOMS = 912
AL4_CELLS = 12
MOL_KG_PER_CO2 = 1.201319307123136 / AL4_CELLS
MC_CHUNK = 10_000
MAX_OUTPUT_BYTES = 5 * 1024**3
PRESSURES = (5.0, 7.0, 6.0, 3.0, 9.0, 0.5)
SEEDS = (666, 667)
PHASE_CIFS = {
    "narrow": REFERENCE / "300K/V_911.333_11.cif",
    "intermediate": REFERENCE / "300K/V_1067.33_20.cif",
    "open": REFERENCE / "300K/V_1500.66_45.cif",
}


# Yaff 1.6 used numpy.array(copy=False) for lists, which NumPy 2 now rejects.
# Scope the old NumPy behavior to Yaff's atom-type initialization only.
_original_init_types = System._init_derived_ffatypes


def _init_types_compat(self):
    original_array = np.array

    def array_compat(*args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs["copy"] = None
        return original_array(*args, **kwargs)

    np.array = array_compat
    try:
        return _original_init_types(self)
    finally:
        np.array = original_array


System._init_derived_ffatypes = _init_types_compat
log.set_level(log.silent)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def check_output_quota(path: Path) -> None:
    campaign = next((parent for parent in (path, *path.parents)
                     if (parent / "run_config.json").exists()), None)
    if campaign is None:
        return
    used = sum(entry.stat().st_size for root, _, files in os.walk(campaign)
               for name in files if (entry := Path(root) / name).is_file())
    if used > MAX_OUTPUT_BYTES:
        raise RuntimeError(f"Campaign output quota exceeded: {used} bytes")
    if shutil.disk_usage(campaign).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB free disk space")


def gpu_snapshot() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=10, check=True)
        rows = []
        for line in result.stdout.splitlines():
            index, name, free, utilization = [item.strip() for item in line.split(",", 3)]
            rows.append(dict(index=int(index), name=name, free_MiB=int(free),
                             utilization_percent=int(utilization)))
        return {"backend": "cpu", "reason": "Yaff GCMC/MD has no GPU backend", "devices": rows}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"backend": "cpu", "reason": "Yaff GCMC/MD has no GPU backend",
                "gpu_query_error": str(exc)}


def input_manifest() -> dict:
    paths = [SOURCE / "pars.txt", SOURCE / "init_30.chk", SOURCE / "CO2.chk",
             *PHASE_CIFS.values(), NIST]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def load_phase(phase: str) -> tuple[System, System, System]:
    atoms = read(PHASE_CIFS[phase])
    host = System.from_file(str(SOURCE / "init_30.chk"))
    guest = System.from_file(str(SOURCE / "CO2.chk"))
    count = (len(atoms) - HOST_ATOMS) // 3
    if len(atoms) != HOST_ATOMS + 3 * count or count < 0:
        raise ValueError(f"Invalid CO2 count in {phase}")
    if not np.array_equal(atoms.numbers[:HOST_ATOMS], host.numbers):
        raise ValueError(f"Host atom order differs in {phase}")
    if not np.array_equal(atoms.numbers[HOST_ATOMS:], np.tile(guest.numbers, count)):
        raise ValueError(f"Guest atom order differs in {phase}")
    host.pos[:] = atoms.positions[:HOST_ATOMS] * angstrom
    host.cell.update_rvecs(np.asarray(atoms.cell) * angstrom)
    guest.cell.update_rvecs(host.cell.rvecs)
    initial = System(
        np.tile(guest.numbers, count),
        atoms.positions[HOST_ATOMS:] * angstrom,
        ffatypes=guest.ffatypes.copy(),
        ffatype_ids=np.tile(guest.ffatype_ids, count),
        bonds=np.vstack([guest.bonds + 3 * i for i in range(count)]),
        charges=np.tile(guest.charges, count),
        radii=np.tile(guest.radii, count),
        rvecs=host.cell.rvecs,
    )
    return host, guest, initial


def rng_json() -> list:
    state = np.random.get_state()
    return [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])]


def restore_rng(value: list) -> None:
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32),
                         int(value[2]), int(value[3]), float(value[4])))


def mc_case(directory: Path, phase: str, pressure: float, seed: int,
            equil: int = 100_000, production: int = 200_000,
            deadline: datetime | None = None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    host, guest, initial = load_phase(phase)
    setup = {"phase": phase, "pressure_bar": pressure, "seed": seed,
             "equilibration_moves": equil, "production_moves": production,
             "source_cif_sha256": digest(PHASE_CIFS[phase]),
             "pars_sha256": digest(SOURCE / "pars.txt")}
    state_path = directory / "checkpoint.json"
    state = read_json(state_path)
    if state is not None and state["setup"] != setup:
        raise ValueError(f"Changed MC setup: {directory}")
    if state is None:
        np.random.seed(seed)
        completed, energy, production_sum = 0, 0.0, 0.0
        production_count = 0
        current = initial
        records = []
    else:
        completed = int(state["completed_moves"])
        energy = float(state["relative_energy_au"])
        production_sum = float(state["production_N_sum"])
        production_count = int(state["production_count"])
        current_path = directory / state["guest_checkpoint"]
        if digest(current_path) != state["guest_checkpoint_sha256"]:
            raise ValueError(f"Changed MC checkpoint: {current_path}")
        current = System.from_file(str(current_path))
        restore_rng(state["numpy_rng_state"])
        records = state["records"]
    mc = GCMC.from_files(guest, str(SOURCE / "pars.txt"), host=host,
                         rcut=15 * angstrom, reci_ei="ewald_interaction",
                         tailcorrections=True,
                         nguests=max(10, current.natom // 3 + 2))
    fugacity = PREOS.from_name("carbondioxide").calculate_fugacity(298 * kelvin,
                                                                     pressure * bar)
    mc.set_external_conditions(298 * kelvin, fugacity)
    total = equil + production
    start = time.monotonic()
    while completed < total:
        check_output_quota(directory)
        if deadline is not None and now_utc() >= deadline:
            raise TimeoutError(f"Deadline reached during MC case {directory}")
        steps = min(MC_CHUNK, (equil - completed) if completed < equil else (total - completed))
        acceptance = mc.run(steps, initial=current, einit=energy)
        current = mc.current_configuration
        energy = float(mc.energy)
        completed += steps
        if completed > equil:
            sample_steps = min(steps, completed - equil)
            # Chunk boundaries align with equilibration in the production protocol.
            if sample_steps != steps:
                raise ValueError("MC chunk crossed equilibration boundary")
            production_sum += float(mc.Nmean) * steps
            production_count += steps
        checkpoint_name = f"guest_{completed:09d}.chk"
        temporary = directory / f"guest_{completed:09d}.tmp.chk"
        current.to_file(str(temporary))
        os.replace(temporary, directory / checkpoint_name)
        record = {"moves": completed, "N_end": int(mc.N), "N_mean_chunk": float(mc.Nmean),
                  "accepted": acceptance[:, 0].astype(int).tolist(),
                  "attempted": acceptance[:, 1].astype(int).tolist(),
                  "guest_checkpoint": checkpoint_name}
        records.append(record)
        state = {"setup": setup, "completed_moves": completed,
                 "relative_energy_au": energy, "production_N_sum": production_sum,
                 "production_count": production_count, "numpy_rng_state": rng_json(),
                 "guest_checkpoint": checkpoint_name,
                 "guest_checkpoint_sha256": digest(directory / checkpoint_name),
                 "records": records, "updated_utc": iso(now_utc())}
        atomic_json(state_path, state)
    mean_N = production_sum / production_count if production_count else float(mc.N)
    candidates = [row for row in records if row["moves"] > equil + production // 2]
    if not candidates:
        candidates = records[-1:]
    selected = min(candidates, key=lambda row: (abs(row["N_end"] - mean_N),
                                                  -row["moves"]))
    shutil.copyfile(directory / selected["guest_checkpoint"], directory / "selected_guest.chk")
    output = {"setup": setup, "fugacity_bar": float(fugacity / bar),
              "mean_N": mean_N, "mean_uptake_mol_kg": mean_N * MOL_KG_PER_CO2,
              "end_N": int(mc.N), "selected_N": selected["N_end"],
              "selected_guest": "selected_guest.chk", "elapsed_s_last_attempt": time.monotonic()-start,
              "records": records, "status": "completed_fixed_host_gcmc"}
    atomic_json(result_path, output)
    return output


def full_from_guest(guest_path: Path) -> System:
    host, _guest, _initial = load_phase("intermediate")
    guests = System.from_file(str(guest_path))
    if not np.allclose(host.cell.rvecs, guests.cell.rvecs, atol=1e-8):
        raise ValueError("Guest checkpoint cell differs from source host")
    full = host.merge(guests)
    full.set_standard_masses()
    return full


def md_case(directory: Path, guest_path: Path, pressure: float, seed: int,
            nvt_steps: int = 1000, npt_steps: int = 30_000,
            deadline: datetime | None = None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    source_sha = digest(guest_path)
    full = full_from_guest(guest_path)
    count = (full.natom - HOST_ATOMS) // 3
    initial_volume = full.cell.volume / angstrom**3 / AL4_CELLS
    ff = ForceField.generate(full, str(SOURCE / "pars.txt"), rcut=15 * angstrom,
                             tailcorrections=True)
    nvt_state = directory / "nvt_final.chk"
    vel_path = directory / "nvt_final_vel.npy"
    if nvt_state.exists() and vel_path.exists():
        nvt = System.from_file(str(nvt_state))
        ff.update_pos(nvt.pos)
        ff.update_rvecs(nvt.cell.rvecs)
        initial_vel = np.load(vel_path)
    else:
        np.random.seed(seed + 100_000)
        thermo = NHCThermostat(temp=298 * kelvin, timecon=100 * femtosecond,
                               chainlength=3)
        integ = VerletIntegrator(ff, 0.5 * femtosecond, hooks=[thermo],
                                 temp0=298 * kelvin)
        integ.run(nvt_steps)
        full.to_file(str(nvt_state))
        np.save(vel_path, integ.vel)
        initial_vel = integ.vel.copy()
    history_path = directory / "npt_history.csv"
    if not history_path.exists():
        history_path.write_text("step,time_ps,volume_A3_per_4Al,temperature_K,pressure_GPa\n")
    previous_files = sorted(directory.glob("npt_part*.h5"))
    restart_file = None
    for candidate in reversed(previous_files):
        try:
            with h5py.File(candidate, "r") as handle:
                if ("restart/timestep" in handle and "trajectory/counter" in handle
                        and len(handle["trajectory/counter"]) > 0):
                    restart_file = candidate
                    break
        except (OSError, KeyError):
            continue
    next_part = len(previous_files)
    output_h5 = directory / f"npt_part{next_part:02d}.h5"
    source_h5 = h5py.File(restart_file, "r") if restart_file is not None else None
    try:
      with h5py.File(output_h5, "w") as h5out:
        writer = RestartWriter(h5out, step=500)
        if restart_file is None:
            np.random.seed(seed + 200_000)
            thermo = NHCThermostat(temp=298 * kelvin, timecon=100 * femtosecond,
                                   chainlength=3)
            baro = MTKBarostat(ff, temp=298 * kelvin, press=pressure * bar,
                                timecon=1000 * femtosecond, anisotropic=True,
                                vol_constraint=False)
            integ = VerletIntegrator(ff, 0.5 * femtosecond,
                                     hooks=[TBCombination(thermo, baro), writer],
                                     vel0=initial_vel)
        else:
            integ = VerletIntegrator(ff, timestep=None, hooks=[writer],
                                     restart_h5=source_h5)
        start = time.monotonic()
        while integ.counter < npt_steps:
            check_output_quota(directory)
            if deadline is not None and now_utc() >= deadline:
                raise TimeoutError(f"Deadline reached during MD case {directory}")
            integ.run(min(500, npt_steps - integ.counter))
            h5out.flush()
            volume = full.cell.volume / angstrom**3 / AL4_CELLS
            temperature = 2 * integ.ekin / (integ.ndof * 3.166811563e-6)
            ptens = np.asarray(integ.ptens)
            pressure_gpa = float(np.trace(ptens) / 3 / bar * 1e-4)
            if not all(math.isfinite(v) for v in (volume, temperature, pressure_gpa)):
                raise ValueError(f"Non-finite MD observables in {directory}")
            if not 600 < volume < 2500 or temperature > 1500:
                raise ValueError(f"Unstable MD in {directory}: V={volume}, T={temperature}")
            with history_path.open("a") as handle:
                handle.write(f"{integ.counter},{integ.counter * 0.0005:.6f},"
                             f"{volume:.9f},{temperature:.5f},{pressure_gpa:.7f}\n")
    finally:
        if source_h5 is not None:
            source_h5.close()
    full.to_file(str(directory / "npt_final.chk"))
    rows = list(csv.DictReader(history_path.open()))
    output = {"status": "completed_staged_free_cell_md", "pressure_bar": pressure,
              "seed": seed, "co2_count_fixed_during_md": count,
              "source_guest_sha256": source_sha, "nvt_steps": nvt_steps,
              "npt_steps": npt_steps, "initial_volume_A3_per_4Al": initial_volume,
              "final_volume_A3_per_4Al": float(full.cell.volume / angstrom**3 / AL4_CELLS),
              "last_2ps_mean_volume_A3_per_4Al": float(np.mean([
                  float(row["volume_A3_per_4Al"]) for row in rows
                  if float(row["time_ps"]) >= npt_steps * 0.0005 - 2.0])),
              "elapsed_s_last_attempt": time.monotonic() - start,
              "model": "published Stracke/Evans Yaff pars.txt"}
    atomic_json(result_path, output)
    return output


def update_status(directory: Path, **fields) -> None:
    path = directory / "status.json"
    state = read_json(path, {})
    state.update(fields, updated_utc=iso(now_utc()))
    atomic_json(path, state)


def case_attempt(directory: Path, label: str, fn, *args, **kwargs):
    errors = []
    for attempt in range(2):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            errors.append(f"attempt {attempt+1}: {type(exc).__name__}: {exc}")
            update_status(directory, active_case=label, last_error=errors[-1])
            print(f"{label}: {errors[-1]}", flush=True)
    return {"status": "failed", "errors": errors}


def plot_isotherm_comparison(directory: Path, output_path: Path,
                            coupled_directory: Path | None = None) -> tuple[list, list]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    branches = []
    for phase in ("narrow", "open"):
        for pressure in PRESSURES:
            for seed in SEEDS:
                path = directory / "isotherm" / phase / f"p{pressure:g}_seed{seed}" / "result.json"
                result = read_json(path)
                if result is not None:
                    branches.append({"phase": phase, "pressure_bar": pressure,
                                     "seed": seed, "uptake_mol_kg": result["mean_uptake_mol_kg"]})
    nist = read_json(NIST)
    reference = sorted(nist["rows"], key=lambda row: row["pressure_bar"])
    ref_pressure = np.array([row["pressure_bar"] for row in reference])
    ref_uptake = np.array([row["loading_mol_per_kg_dry_framework"] for row in reference])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ref_pressure, ref_uptake, "ko-", ms=3, label="NIST/Boutin, 298 K")
    for phase, color in (("narrow", "tab:blue"), ("open", "tab:orange")):
        for seed in SEEDS:
            subset = sorted((row for row in branches if row["phase"] == phase and row["seed"] == seed),
                            key=lambda row: row["pressure_bar"])
            if subset:
                ax.plot([row["pressure_bar"] for row in subset],
                        [row["uptake_mol_kg"] for row in subset], "o-", color=color,
                        alpha=0.55, label=f"Yaff {phase}, rigid framework" if seed == SEEDS[0] else None)
    coupled_rows = []
    if coupled_directory is not None:
        for seed, color in zip(SEEDS, ("tab:purple", "tab:green")):
            seed_rows = []
            for pressure in (5.0, 7.0):
                case_dir = coupled_directory / f"narrow_p{pressure:g}_seed{seed}"
                result = read_json(case_dir / "result.json")
                state = read_json(case_dir / "checkpoint.json")
                if result is None or state is None:
                    continue
                setup = state["setup"]
                total_ps = setup["cycles"] * setup["md_steps_per_cycle"] * 0.0005
                last_rows = [row for row in state["trajectory"]
                             if row["time_ps"] >= total_ps - 2.0]
                if not last_rows:
                    raise ValueError(f"Missing final 2 ps for {case_dir}")
                mean_n = float(np.mean([row["co2_count"] for row in last_rows]))
                if not ref_pressure[0] <= pressure <= ref_pressure[-1]:
                    raise ValueError(f"Reference interpolation would extrapolate at {pressure} bar")
                uptake = mean_n * MOL_KG_PER_CO2
                ref_value = float(np.interp(pressure, ref_pressure, ref_uptake))
                row = {"pressure_bar": pressure, "seed": seed,
                       "mean_N_last_2ps": mean_n,
                       "uptake_mol_kg_last_2ps": uptake,
                       "reference_mol_kg_interpolated": ref_value,
                       "difference_mol_kg": uptake - ref_value,
                       "sample_type": "CO2 snapshots after coupled MC/MD blocks; not an equilibrium GCMC mean"}
                seed_rows.append(row)
                coupled_rows.append(row)
            if seed_rows:
                seed_rows.sort(key=lambda row: row["pressure_bar"])
                ax.plot([row["pressure_bar"] for row in seed_rows],
                        [row["uptake_mol_kg_last_2ps"] for row in seed_rows],
                        "^--", color=color, ms=7,
                        label=f"Coupled pilot, seed {seed} (last 2 ps)")
    title = ("MIL-53(Al)/CO₂: coupled pilot, rigid branches and reference"
             if coupled_directory is not None else
             "MIL-53(Al)/CO₂: rigid-framework branches and reference")
    ax.set(xlabel="CO₂ pressure (bar)", ylabel="Uptake (mol/kg dry framework)",
           title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return branches, coupled_rows


def report(directory: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jump = {}
    for seed in SEEDS:
        for pressure in (5.0, 7.0):
            key = f"p{pressure:g}_seed{seed}"
            jump[key] = {
                "gcmc": read_json(directory / "pressure_jump" / key / "gcmc/result.json"),
                "md": read_json(directory / "pressure_jump" / key / "md/result.json"),
            }
    branches, _ = plot_isotherm_comparison(directory, directory / "isotherm_comparison.png")
    nist = read_json(NIST)
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        for pressure, color in ((5.0, "tab:blue"), (7.0, "tab:red")):
            key = f"p{pressure:g}_seed{seed}"
            path = directory / "pressure_jump" / key / "md/npt_history.csv"
            if not path.exists():
                continue
            rows = list(csv.DictReader(path.open()))
            ax.plot([float(row["time_ps"]) for row in rows],
                    [float(row["volume_A3_per_4Al"]) for row in rows],
                    color=color, alpha=0.65, label=f"{pressure:g} bar" if seed == SEEDS[0] else None)
    ax.set(xlabel="NPT time (ps)", ylabel="Cell volume (Å³ per Al₄)",
           title="Pressure jump after Yaff GCMC; flexible cell")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "pressure_jump_volume.png", dpi=160)
    plt.close(fig)
    outcomes = []
    for seed in SEEDS:
        low = jump[f"p5_seed{seed}"]
        high = jump[f"p7_seed{seed}"]
        if all(x is not None for x in (low["gcmc"], high["gcmc"], low["md"], high["md"])):
            outcomes.append({"seed": seed,
                "co2_gain_7_minus_5": high["gcmc"]["selected_N"] - low["gcmc"]["selected_N"],
                "volume_5bar_last2ps": low["md"]["last_2ps_mean_volume_A3_per_4Al"],
                "volume_7bar_last2ps": high["md"]["last_2ps_mean_volume_A3_per_4Al"]})
    observed = len(outcomes) == len(SEEDS) and all(
        row["co2_gain_7_minus_5"] > 0 and row["volume_7bar_last2ps"] >= 1350
        and row["volume_5bar_last2ps"] <= 1150 for row in outcomes)
    summary = {"status": "exploratory_pressure_jump_observed" if observed else "no_confirmed_pressure_jump",
               "method": "fixed-host Yaff GCMC followed by fixed-N free-cell Yaff MD; not osmotic equilibrium",
               "gpu": read_json(directory / "run_config.json")["gpu"],
               "pressure_jump": jump, "paired_outcomes": outcomes,
               "rigid_host_isotherm_rows": branches,
               "reference": str(NIST.relative_to(ROOT)),
               "reference_basis_warning": nist["adsorption_basis"],
               "limitations": ["No fitted phase fractions or transition pressure.",
                   "Fixed-host GCMC branches are not a flexible-framework total isotherm.",
                   "One pressure-step GCMC stage precedes fixed-loading NPT; this is exploratory, not a validated osmotic-ensemble sampler."]}
    atomic_json(directory / "summary.json", summary)
    lines = ["# Module D: automatischer Yaff-Drucksprung und Isothermenvergleich", "",
             f"Status: **{summary['status']}**", "",
             "Modell: veröffentlichte Stracke/Evans-Parameter, 298 K.",
             "GCMC mit festem Gerüst; danach NPT mit frei beweglicher Zelle und festem CO₂-Bestand.",
             "Das ist ein explorativer Stufentest, kein osmotisches Gleichgewichtsensemble.", "",
             "![Drucksprung](pressure_jump_volume.png)", "",
             "![Isothermenvergleich](isotherm_comparison.png)", "",
             "| Seed | ΔN (7−5 bar) | V 5 bar, letzte 2 ps | V 7 bar, letzte 2 ps |",
             "|---:|---:|---:|---:|"]
    for row in outcomes:
        lines.append(f"| {row['seed']} | {row['co2_gain_7_minus_5']} | "
                     f"{row['volume_5bar_last2ps']:.1f} | {row['volume_7bar_last2ps']:.1f} |")
    lines += ["", "Die NIST-Datei legt absolute/Überschussaufnahme und Adsorptions-/Desorptionszweig nicht fest.",
              "Eine Übereinstimmung wird nicht durch Anpassung an die Referenz erzeugt.",
              "Alle unvollständigen und fehlgeschlagenen Fälle bleiben im Status und in den Rohverzeichnissen sichtbar."]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary


def worker(directory: Path) -> None:
    config = read_json(directory / "run_config.json")
    if config is None:
        raise FileNotFoundError("Missing run_config.json")
    if input_manifest() != config["inputs"]:
        raise ValueError("Inputs changed since campaign start")
    deadline = parse_iso(config["deadline_utc"])
    launch_cutoff = deadline - timedelta(hours=8)
    update_status(directory, status="running", deadline_utc=iso(deadline),
                  gpu_backend="cpu", active_case="preflight")
    failures = []
    try:
        # A tiny full-stack case is the technical gate for every later stage.
        smoke_dir = directory / "smoke"
        smoke = case_attempt(directory, "smoke_gcmc", mc_case,
                             smoke_dir / "gcmc", "intermediate", 5.0, 12345,
                             equil=20, production=20, deadline=deadline)
        if smoke.get("status") == "failed":
            raise RuntimeError("Yaff GCMC smoke test failed: " + str(smoke["errors"]))
        md_smoke = case_attempt(directory, "smoke_md", md_case,
                                smoke_dir / "md", smoke_dir / "gcmc/selected_guest.chk",
                                5.0, 12345, nvt_steps=2, npt_steps=2, deadline=deadline)
        if md_smoke.get("status") == "failed":
            raise RuntimeError("Yaff MD smoke test failed: " + str(md_smoke["errors"]))
        for seed in SEEDS:
            for pressure in (5.0, 7.0):
                if now_utc() >= launch_cutoff:
                    break
                key = f"p{pressure:g}_seed{seed}"
                base = directory / "pressure_jump" / key
                update_status(directory, active_case=f"jump_gcmc_{key}")
                result = case_attempt(directory, f"jump_gcmc_{key}", mc_case,
                    base / "gcmc", "intermediate", pressure, seed, deadline=launch_cutoff)
                if result.get("status") == "failed":
                    failures.append(f"jump_gcmc_{key}")
                    continue
                update_status(directory, active_case=f"jump_md_{key}")
                result = case_attempt(directory, f"jump_md_{key}", md_case,
                    base / "md", base / "gcmc/selected_guest.chk", pressure, seed,
                    deadline=launch_cutoff)
                if result.get("status") == "failed":
                    failures.append(f"jump_md_{key}")
        for pressure in PRESSURES:
            for phase in ("narrow", "open"):
                for seed in SEEDS:
                    if now_utc() >= launch_cutoff:
                        break
                    label = f"isotherm_{phase}_p{pressure:g}_seed{seed}"
                    update_status(directory, active_case=label)
                    path = directory / "isotherm" / phase / f"p{pressure:g}_seed{seed}"
                    result = case_attempt(directory, label, mc_case, path, phase,
                                          pressure, seed, deadline=launch_cutoff)
                    if result.get("status") == "failed":
                        failures.append(label)
        update_status(directory, active_case="reporting", failures=failures)
        summary = report(directory)
        update_status(directory, status="completed", active_case=None,
                      failures=failures, scientific_status=summary["status"],
                      report=str(directory / "REPORT.md"))
    except BaseException as exc:
        update_status(directory, status="failed", active_case=None,
                      failure=f"{type(exc).__name__}: {exc}")
        try:
            report(directory)
        except Exception as report_exc:
            print(f"Report after failure also failed: {report_exc}", flush=True)
        raise


def start(directory: Path, hours: float) -> None:
    if hours <= 8:
        raise ValueError("Deadline must allow at least eight hours for the final report")
    directory = directory.resolve()
    if directory.exists():
        raise FileExistsError(f"Existing run directory is preserved: {directory}")
    usage = shutil.disk_usage(ROOT)
    if usage.free < 10 * 1024**3:
        raise RuntimeError("At least 10 GiB of free disk is required")
    directory.mkdir(parents=True)
    session = "module_d_46h"
    config = {"created_utc": iso(now_utc()),
              "deadline_utc": iso(now_utc() + timedelta(hours=hours)),
              "hours": hours, "session": session, "inputs": input_manifest(),
              "gpu": gpu_snapshot(), "python": sys.executable,
              "source_script_sha256": digest(Path(__file__))}
    atomic_json(directory / "run_config.json", config)
    update_status(directory, status="starting", deadline_utc=config["deadline_utc"],
                  gpu_backend="cpu", session=session)
    command = (f"cd {shlex.quote(str(ROOT))} && exec {shlex.quote(sys.executable)} "
               f"{shlex.quote(str(Path(__file__).resolve()))} worker --directory "
               f"{shlex.quote(str(directory))} >> {shlex.quote(str(directory / 'runner.log'))} 2>&1")
    subprocess.run(["tmux", "new-session", "-d", "-s", session, command], check=True)
    print(json.dumps({"session": session, "directory": str(directory),
                      "deadline_utc": config["deadline_utc"], "gpu": config["gpu"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "worker", "status", "smoke"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--hours", type=float, default=46.0)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.stage == "start":
        start(directory, args.hours)
    elif args.stage == "worker":
        worker(directory)
    elif args.stage == "status":
        print(json.dumps(read_json(directory / "status.json", {"status": "not_started"}), indent=2))
    else:
        directory.mkdir(parents=True, exist_ok=True)
        mc = mc_case(directory / "gcmc", "intermediate", 5.0, 12345,
                     equil=20, production=20)
        md = md_case(directory / "md", directory / "gcmc/selected_guest.chk",
                     5.0, 12345, nvt_steps=2, npt_steps=2)
        print(json.dumps({"gcmc": mc["status"], "md": md["status"]}, indent=2))


if __name__ == "__main__":
    main()
