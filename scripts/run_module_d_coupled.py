#!/usr/bin/env python3
"""Time-bounded exploratory CO2 GCMC/NPT coupling for MIL-53(Al)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from run_module_d_46h import (AL4_CELLS, HOST_ATOMS, MOL_KG_PER_CO2,
    PHASE_CIFS, ROOT, SOURCE, ForceField, GCMC, MTKBarostat, NHCThermostat,
    PREOS, System, TBCombination, VerletIntegrator, angstrom, atomic_json,
    bar, check_output_quota, digest, femtosecond, gpu_snapshot, iso, kelvin,
    load_phase, now_utc, parse_iso, plot_isotherm_comparison, read_json)


BASELINE = ROOT / "outputs/module_D_mil53_co2/yaff_automatic_46h_v2"
DEFAULT_DIR = ROOT / "outputs/module_D_mil53_co2/yaff_coupled_2026-12-07"
DEADLINE = "2026-12-08T13:09:38Z"
SESSION = "module_d_coupled"
SEEDS = (666, 667)
PRESSURES = (5.0, 7.0)
MAIN_CYCLES = 15
MAIN_MC_MOVES = 20_000
MD_STEPS_PER_CYCLE = 2_000


def initial_system(phase: str, pressure: float, seed: int, dry: bool) -> System:
    host, _, _ = load_phase(phase)
    if dry:
        full = host
    else:
        path = (BASELINE / "isotherm" / phase / f"p{pressure:g}_seed{seed}"
                / "selected_guest.chk")
        guests = System.from_file(str(path))
        if not np.allclose(host.cell.rvecs, guests.cell.rvecs, atol=1e-8):
            raise ValueError(f"Guest/host cell mismatch: {path}")
        full = host.merge(guests)
    full.set_standard_masses()
    return full


def observables(integ, full: System, counter: int, co2_count: int) -> dict:
    volume = float(full.cell.volume / angstrom**3 / AL4_CELLS)
    temp = float(2 * integ.ekin / (integ.ndof * 3.166811563e-6))
    pressure = float(np.trace(np.asarray(integ.ptens)) / 3 / bar * 1e-4)
    if not all(map(math.isfinite, (volume, temp, pressure))):
        raise ValueError("Non-finite MD observable")
    if not 600 < volume < 2500 or not 1 < temp < 1500:
        raise ValueError(f"Unstable MD: V={volume:.2f} A3/Al4, T={temp:.1f} K")
    return {"md_step": counter, "time_ps": counter * 0.0005,
            "co2_count": co2_count, "volume_A3_per_4Al": volume,
            "temperature_K": temp, "pressure_GPa": pressure}


def run_case(directory: Path, phase: str, pressure: float, seed: int,
             cycles: int, mc_moves: int, md_steps: int, dry: bool = False,
             deadline: datetime | None = None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    setup = {"phase": phase, "pressure_bar": pressure, "seed": seed,
             "cycles": cycles, "mc_moves_per_cycle": mc_moves,
             "md_steps_per_cycle": md_steps, "dry_control": dry,
             "temperature_K": 298, "rcut_A": 15, "tailcorrections": True,
             "barostat_timecon_fs": 1000, "thermostat_timecon_fs": 100,
             "time_step_fs": 0.5}
    state_path = directory / "checkpoint.json"
    state = read_json(state_path)
    if state is None:
        np.random.seed(seed + (300_000 if dry else 0))
        full = initial_system(phase, pressure, seed, dry)
        initial_N = (full.natom - HOST_ATOMS) // 3
        initial_V = full.cell.volume / angstrom**3 / AL4_CELLS
        completed = 0
        trajectory = []
    else:
        if state["setup"] != setup:
            raise ValueError("Case setup changed since checkpoint")
        checkpoint = directory / state["full_checkpoint"]
        if digest(checkpoint) != state["full_checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum changed")
        full = System.from_file(str(checkpoint))
        full.set_standard_masses()
        initial_N = int(state["initial_N"])
        initial_V = float(state["initial_V_A3_per_4Al"])
        completed = int(state["completed_cycles"])
        trajectory = state["trajectory"]
        rng = state["numpy_rng_state"]
        np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32),
                             int(rng[2]), int(rng[3]), float(rng[4])))
    if full.natom < HOST_ATOMS or (full.natom - HOST_ATOMS) % 3:
        raise ValueError("Invalid framework or CO2 atom count")

    eos = PREOS.from_name("carbondioxide")
    fugacity = eos.calculate_fugacity(298 * kelvin, pressure * bar)
    start = time.monotonic()
    while completed < cycles:
        check_output_quota(directory)
        if deadline is not None and now_utc() >= deadline:
            raise TimeoutError("Campaign calculation cutoff reached")
        host = full.subsystem(np.arange(HOST_ATOMS))
        host.bonds = np.asarray(host.bonds, dtype=int).reshape(-1, 2)
        guest_indexes = np.arange(HOST_ATOMS, full.natom)
        guests = full.subsystem(guest_indexes) if len(guest_indexes) else None
        if guests is not None:
            guests.bonds = np.asarray(guests.bonds, dtype=int).reshape(-1, 2)
        acceptance = None
        nmean = None
        if mc_moves:
            guest_template = System.from_file(str(SOURCE / "CO2.chk"))
            guest_template.cell.update_rvecs(host.cell.rvecs)
            mc = GCMC.from_files(guest_template, str(SOURCE / "pars.txt"),
                host=host, rcut=15 * angstrom, reci_ei="ewald_interaction",
                tailcorrections=True,
                nguests=max(10, (0 if guests is None else guests.natom // 3) + 2))
            mc.set_external_conditions(298 * kelvin, fugacity)
            accepted = mc.run(mc_moves, initial=guests, einit=0.0)
            acceptance = {"accepted": accepted[:, 0].astype(int).tolist(),
                          "attempted": accepted[:, 1].astype(int).tolist()}
            nmean = float(mc.Nmean)
            guests = mc.current_configuration
        full = host if guests is None or guests.natom == 0 else host.merge(guests)
        full.set_standard_masses()
        nco2 = (full.natom - HOST_ATOMS) // 3
        ff = ForceField.generate(full, str(SOURCE / "pars.txt"),
                                 rcut=15 * angstrom, tailcorrections=True)
        thermo = NHCThermostat(temp=298 * kelvin, timecon=100 * femtosecond,
                               chainlength=3)
        baro = MTKBarostat(ff, temp=298 * kelvin, press=pressure * bar,
                           timecon=1000 * femtosecond, anisotropic=True,
                           vol_constraint=False)
        integ = VerletIntegrator(ff, 0.5 * femtosecond,
                                 hooks=[TBCombination(thermo, baro)],
                                 temp0=298 * kelvin)
        rows = []
        for offset in range(0, md_steps, 500):
            integ.run(min(500, md_steps - offset))
            rows.append(observables(integ, full,
                       completed * md_steps + integ.counter, nco2))
        completed += 1
        trajectory.extend(rows)
        checkpoint_name = f"full_cycle{completed:03d}.chk"
        tmp = directory / f"full_cycle{completed:03d}.tmp.chk"
        full.to_file(str(tmp))
        os.replace(tmp, directory / checkpoint_name)
        rng = np.random.get_state()
        state = {"setup": setup, "initial_N": initial_N,
                 "initial_V_A3_per_4Al": initial_V,
                 "completed_cycles": completed,
                 "full_checkpoint": checkpoint_name,
                 "full_checkpoint_sha256": digest(directory / checkpoint_name),
                 "numpy_rng_state": [rng[0], rng[1].tolist(), int(rng[2]),
                                      int(rng[3]), float(rng[4])],
                 "last_mc_acceptance": acceptance,
                 "last_mc_Nmean": nmean,
                 "last_fugacity_bar": float(fugacity / bar),
                 "trajectory": trajectory, "updated_utc": iso(now_utc())}
        atomic_json(state_path, state)
        with (directory / "trajectory.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trajectory[0]))
            writer.writeheader()
            writer.writerows(trajectory)
        print(f"{directory.name}: cycle {completed}/{cycles}, N={nco2}, "
              f"V={rows[-1]['volume_A3_per_4Al']:.1f} A3/Al4", flush=True)

    last2 = [row for row in trajectory
             if row["time_ps"] >= cycles * md_steps * 0.0005 - 2]
    output = {"status": "completed_exploratory_coupled_gcmc_npt",
              "setup": setup, "initial_N": initial_N,
              "initial_V_A3_per_4Al": initial_V,
              "final_N": trajectory[-1]["co2_count"],
              "final_volume_A3_per_4Al": trajectory[-1]["volume_A3_per_4Al"],
              "last_2ps_mean_volume_A3_per_4Al": float(np.mean(
                  [row["volume_A3_per_4Al"] for row in last2])),
              "max_N_before_opening": max((row["co2_count"] for row in trajectory
                    if row["volume_A3_per_4Al"] < 1350), default=initial_N),
              "elapsed_s_last_attempt": time.monotonic() - start,
              "method_limit": "Alternating fixed-host GCMC and finite NPT-MD blocks; "
                              "velocities and barostat momenta are resampled per block; "
                              "not a validated osmotic-equilibrium sampler"}
    atomic_json(result_path, output)
    return output


def cases() -> list[dict]:
    main = [{"label": f"narrow_p{pressure:g}_seed{seed}",
             "phase": "narrow", "pressure": pressure, "seed": seed,
             "cycles": MAIN_CYCLES, "mc_moves": MAIN_MC_MOVES,
             "md_steps": MD_STEPS_PER_CYCLE, "dry": False}
            for seed in SEEDS for pressure in (7.0, 5.0)]
    controls = [
        {"label": "dry_narrow_p7_seed666", "phase": "narrow",
         "pressure": 7.0, "seed": 666, "cycles": 5, "mc_moves": 0,
         "md_steps": MD_STEPS_PER_CYCLE, "dry": True},
        {"label": "open_p7_seed666", "phase": "open",
         "pressure": 7.0, "seed": 666, "cycles": 5, "mc_moves": 0,
         "md_steps": MD_STEPS_PER_CYCLE, "dry": False},
    ]
    return main + controls


def campaign_inputs() -> dict:
    paths = [SOURCE / "pars.txt", SOURCE / "init_30.chk", SOURCE / "CO2.chk",
             PHASE_CIFS["narrow"], PHASE_CIFS["open"]]
    for seed in SEEDS:
        for pressure in PRESSURES:
            paths.append(BASELINE / "isotherm/narrow" /
                         f"p{pressure:g}_seed{seed}/selected_guest.chk")
    paths.append(BASELINE / "isotherm/open/p7_seed666/selected_guest.chk")
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def update_status(directory: Path, **fields) -> None:
    path = directory / "status.json"
    current = read_json(path, {})
    current.update(fields, updated_utc=iso(now_utc()))
    atomic_json(path, current)


def write_report(directory: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {case["label"]: read_json(directory / case["label"] / "result.json")
               for case in cases()}
    histories = {}
    for case in cases():
        data = read_json(directory / case["label"] / "checkpoint.json")
        histories[case["label"]] = data["trajectory"] if data else []
    dry = results["dry_narrow_p7_seed666"]
    complete_main = all(results[f"narrow_p{p:g}_seed{s}"] is not None
                        for p in (5.0, 7.0) for s in SEEDS)
    paired = []
    for seed in SEEDS:
        low = results[f"narrow_p5_seed{seed}"]
        high = results[f"narrow_p7_seed{seed}"]
        if low and high:
            high_rows = histories[f"narrow_p7_seed{seed}"]
            first_open = next((i for i, row in enumerate(high_rows)
                               if row["volume_A3_per_4Al"] >= 1350), None)
            n_before_open = max((row["co2_count"] for row in high_rows[:first_open + 1]
                                 ), default=high["initial_N"]) if first_open is not None else high["initial_N"]
            paired.append({"seed": seed,
                "V5_last2ps": low["last_2ps_mean_volume_A3_per_4Al"],
                "V7_last2ps": high["last_2ps_mean_volume_A3_per_4Al"],
                "N7_initial": high["initial_N"],
                "N7_max_before_open": n_before_open,
                "opened_after_uptake": (first_open is not None
                                        and n_before_open > high["initial_N"])})
    observed = (complete_main and len(paired) == len(SEEDS) and dry is not None
                and dry["last_2ps_mean_volume_A3_per_4Al"] <= 1150
                and all(row["V5_last2ps"] <= 1150
                        and row["V7_last2ps"] >= 1350
                        and row["opened_after_uptake"] for row in paired))
    status = ("exploratory_co2_associated_opening_observed" if observed else
              "no_confirmed_co2_associated_opening" if complete_main else
              "incomplete_coupled_pilot")
    _, coupled_isotherm_rows = plot_isotherm_comparison(
        BASELINE, directory / "coupled_isotherm_comparison.png",
        coupled_directory=directory)
    payload = {"status": status, "results": results, "paired": paired,
               "coupled_isotherm_rows": coupled_isotherm_rows,
               "method": "Alternating fixed-host Yaff GCMC and free-cell fixed-N NPT MD",
               "limitations": ["No volume bias or fitted phase fraction was applied.",
                   "Finite, short MC/MD blocks are not a validated osmotic equilibrium sample.",
                   "The narrow source CIF is a simulated snapshot, not an experimentally validated persistent NP phase.",
                   "The NIST uptake basis and branch are not specified in the reference record.",
                   "Coupled uptake points are mean CO2 snapshots from the final 2 ps at 5 and 7 bar only, not a full equilibrium isotherm."]}
    atomic_json(directory / "summary.json", payload)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for case in cases():
        rows = histories[case["label"]]
        if not rows:
            continue
        phase = "dry narrow" if case["dry"] else case["phase"]
        label = f"{phase}, {case['pressure']:g} bar, seed {case['seed']}"
        x = [row["time_ps"] for row in rows]
        ax.plot(x, [row["volume_A3_per_4Al"] for row in rows], label=label)
        bx.plot(x, [row["co2_count"] for row in rows], label=label)
    ax.axhline(1350, color="gray", ls="--", lw=0.8)
    ax.set(ylabel="Cell volume (Å³ per Al₄)", title="Coupled CO₂ GCMC/NPT pilot")
    bx.set(xlabel="MD time (ps)", ylabel="CO₂ molecules per 12 Al₄ cells")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(directory / "coupled_trajectories.png", dpi=170)
    plt.close(fig)
    lines = ["# Module D: gekoppelter CO2-GCMC/NPT-Pilot", "",
             f"Status: **{status}**", "",
             "298 K; Stracke/Evans-Kraftfeld; alternierende GCMC- und freie NPT-Bloecke.",
             "Keine Volumen-Bias und keine an NIST angepassten Phasenanteile.",
             "Die Methode ist explorativ und kein validiertes osmotisches Gleichgewichtsensemble.",
             "", "![Trajektorien](coupled_trajectories.png)", "",
             "## Isothermenvergleich", "",
             "![Vergleich mit NIST](coupled_isotherm_comparison.png)", "",
             "Die gekoppelten Punkte sind Mittelwerte der CO2-Snapshots der letzten 2 ps nach "
             "MC/MD-Bloecken, keine konvergierte Gleichgewichtsisotherme. Es wurden nur 5 und 7 bar gekoppelt gerechnet.",
             "Die NIST-Referenz nennt weder absolute/Exzessaufnahme noch Adsorptions-/Desorptionszweig.",
             "", "| Druck (bar) | Seed 666 | Seed 667 | Gekoppelt: Mittel | NIST (interpoliert) | Differenz |",
             "|---:|---:|---:|---:|---:|---:|"]
    for pressure in (5.0, 7.0):
        rows = {row["seed"]: row for row in coupled_isotherm_rows
                if row["pressure_bar"] == pressure}
        if all(seed in rows for seed in SEEDS):
            mean_uptake = float(np.mean([rows[seed]["uptake_mol_kg_last_2ps"]
                                         for seed in SEEDS]))
            reference = rows[SEEDS[0]]["reference_mol_kg_interpolated"]
            lines.append(f"| {pressure:g} | {rows[SEEDS[0]]['uptake_mol_kg_last_2ps']:.3f} | "
                         f"{rows[SEEDS[1]]['uptake_mol_kg_last_2ps']:.3f} | "
                         f"{mean_uptake:.3f} | {reference:.3f} | {mean_uptake-reference:+.3f} |")
    lines.extend(["", "## Volumenverlauf", "",
             "| Seed | 5 bar V letzte 2 ps | 7 bar V letzte 2 ps | CO2 vor Oeffnung gestiegen? |",
             "|---:|---:|---:|:---:|"])
    for row in paired:
        lines.append(f"| {row['seed']} | {row['V5_last2ps']:.1f} | "
                     f"{row['V7_last2ps']:.1f} | {row['opened_after_uptake']} |")
    lines.extend(["", "Ein ausbleibender Uebergang bleibt ein negatives Ergebnis."])
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")
    return payload


def worker(directory: Path) -> None:
    config = read_json(directory / "run_config.json")
    if config is None or config["inputs"] != campaign_inputs():
        raise ValueError("Missing config or changed inputs")
    deadline = parse_iso(config["deadline_utc"])
    cutoff = deadline - timedelta(hours=2)
    update_status(directory, status="running", active_case="preflight")
    failures = []
    try:
        preflight = run_case(directory / "preflight", "narrow", 7.0, 666,
                             cycles=1, mc_moves=20, md_steps=2,
                             deadline=cutoff)
        if preflight["status"] != "completed_exploratory_coupled_gcmc_npt":
            raise RuntimeError("Yaff coupling preflight failed")
        for case in cases():
            if now_utc() >= cutoff:
                break
            update_status(directory, active_case=case["label"])
            try:
                run_case(directory / case["label"], case["phase"],
                         case["pressure"], case["seed"], case["cycles"],
                         case["mc_moves"], case["md_steps"], case["dry"], cutoff)
            except Exception as exc:
                failures.append({"case": case["label"], "error": f"{type(exc).__name__}: {exc}"})
                update_status(directory, last_error=failures[-1])
                print(f"{case['label']}: {failures[-1]}", flush=True)
        update_status(directory, active_case="reporting", failures=failures)
        report = write_report(directory)
        update_status(directory, status="completed", active_case=None,
                      scientific_status=report["status"], failures=failures,
                      report=str(directory / "REPORT.md"))
    except BaseException as exc:
        update_status(directory, status="failed", active_case=None,
                      failure=f"{type(exc).__name__}: {exc}")
        try:
            write_report(directory)
        except Exception as report_exc:
            print(f"Report after failure failed: {report_exc}", flush=True)
        raise


def dashboard(directory: Path) -> None:
    while True:
        try:
            status = read_json(directory / "status.json", {})
            print("\033[2J\033[H", end="")
            print("Module D: gekoppelter CO2-GCMC/NPT-Pilot")
            print("=" * 56)
            print("UTC:", iso(now_utc()))
            print("Status:", status.get("status", "unbekannt"))
            print("Aktiver Fall:", status.get("active_case"))
            print("Frist:", read_json(directory / "run_config.json", {}).get("deadline_utc"))
            active = status.get("active_case")
            if active:
                state = read_json(directory / active / "checkpoint.json")
                if state:
                    row = state["trajectory"][-1]
                    print(f"Zyklus: {state['completed_cycles']}/{state['setup']['cycles']}")
                    print(f"CO2: {row['co2_count']} | Volumen: {row['volume_A3_per_4Al']:.1f} A3/Al4")
                    print("Checkpoint:", state["updated_utc"])
            print("Abgeschlossene Faelle:", sum((directory / c["label"] / "result.json").exists()
                                              for c in cases()), "/", len(cases()))
            if status.get("last_error"):
                print("Letzter Fehler:", status["last_error"])
            print("\nCtrl-b 0: Worker | Ctrl-b 1: Status | Aktualisierung alle 5 s")
            print("Verzeichnis:", directory)
        except Exception as exc:
            print("Dashboard error:", exc)
        time.sleep(5)


def start(directory: Path) -> None:
    directory = directory.resolve()
    if directory.exists():
        raise FileExistsError(f"Preserving existing directory: {directory}")
    if now_utc() >= parse_iso(DEADLINE) - timedelta(hours=3):
        raise RuntimeError("Too little time before reporting cutoff")
    directory.mkdir(parents=True)
    config = {"created_utc": iso(now_utc()), "deadline_utc": DEADLINE,
              "session": SESSION, "python": sys.executable,
              "inputs": campaign_inputs(), "gpu": gpu_snapshot(),
              "script_sha256": digest(Path(__file__))}
    atomic_json(directory / "run_config.json", config)
    update_status(directory, status="starting", active_case=None)
    script = Path(__file__).resolve()
    command = (f"cd {shlex.quote(str(ROOT))} && exec {shlex.quote(sys.executable)} "
               f"{shlex.quote(str(script))} worker --directory {shlex.quote(str(directory))} "
               f">> {shlex.quote(str(directory / 'runner.log'))} 2>&1")
    subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, command], check=True)
    subprocess.run(["tmux", "new-window", "-d", "-t", f"{SESSION}:1", "-n", "status",
                    f"exec {shlex.quote(sys.executable)} -u {shlex.quote(str(script))} "
                    f"dashboard --directory {shlex.quote(str(directory))}"], check=True)
    subprocess.run(["tmux", "select-window", "-t", f"{SESSION}:1"], check=True)
    print(json.dumps({"session": SESSION, "directory": str(directory),
                      "deadline_utc": DEADLINE, "gpu": config["gpu"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "worker", "dashboard", "status", "smoke"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.stage == "start":
        start(directory)
    elif args.stage == "worker":
        worker(directory)
    elif args.stage == "dashboard":
        dashboard(directory)
    elif args.stage == "status":
        print(json.dumps(read_json(directory / "status.json", {"status": "not_started"}), indent=2))
    else:
        result = run_case(directory / "preflight", "narrow", 7.0, 666,
                          cycles=1, mc_moves=20, md_steps=2)
        print(json.dumps({"status": result["status"],
                          "N": result["final_N"],
                          "V": result["final_volume_A3_per_4Al"]}, indent=2))


if __name__ == "__main__":
    main()
