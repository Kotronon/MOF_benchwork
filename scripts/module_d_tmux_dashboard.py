#!/usr/bin/env python3
"""Live, read-only tmux dashboard for the Module D campaign."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def latest(directory, pattern):
    paths = list(directory.rglob(pattern))
    return max(paths, key=lambda path: path.stat().st_mtime) if paths else None


def render(directory):
    status = load(directory / "status.json") or {}
    config = load(directory / "run_config.json") or {}
    print("\033[2J\033[H", end="")
    print("Module D: MIL-53(Al) / CO2 | Yaff-Kampagne")
    print("=" * 58)
    print("UTC:", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    print("Status:", status.get("status", "unbekannt"))
    print("Aktiver Fall:", status.get("active_case") or "keiner")
    print("Frist:", config.get("deadline_utc", "unbekannt"))
    print("Rechenweg: CPU (Yaff GCMC/MD)")
    if status.get("last_error"):
        print("Letzter Fehler:", status["last_error"])
    if status.get("failure"):
        print("Abbruchgrund:", status["failure"])
    print()

    active = status.get("active_case") or ""
    checkpoint = None
    history = None
    if active.startswith("jump_gcmc_"):
        checkpoint = directory / "pressure_jump" / active.removeprefix("jump_gcmc_") / "gcmc/checkpoint.json"
    elif active.startswith("jump_md_"):
        history = directory / "pressure_jump" / active.removeprefix("jump_md_") / "md/npt_history.csv"
    elif active.startswith("isotherm_"):
        parts = active.removeprefix("isotherm_").split("_", 1)
        if len(parts) == 2:
            checkpoint = directory / "isotherm" / parts[0] / parts[1] / "checkpoint.json"

    if checkpoint is not None:
        data = load(checkpoint)
        if data:
            setup = data["setup"]
            done = data["completed_moves"]
            total = setup["equilibration_moves"] + setup["production_moves"]
            last = data["records"][-1]
            print(f"GCMC: {done:,} / {total:,} Schritte ({done / total:.1%})")
            print(f"CO2 im letzten Checkpoint: {last['N_end']} Molekuele")
            print("Letzter Checkpoint:", data.get("updated_utc", "?"))
        else:
            print("GCMC: Fall wird vorbereitet")
    elif history is not None:
        if history.exists():
            rows = history.read_text().splitlines()
            if len(rows) > 1:
                step, time_ps, volume, temp, _ = rows[-1].split(",")
                print(f"NPT: {int(step):,} / 30,000 Schritte ({int(step) / 30000:.1%})")
                print(f"Zeit {time_ps} ps | Volumen {float(volume):.1f} A^3/Al4 | Temperatur {float(temp):.1f} K")
            else:
                print("NPT: Initialisierung")
        else:
            print("NPT: NVT-Vorbereitung")
    print()
    completed = list(directory.rglob("result.json"))
    jump = sum("pressure_jump" in path.parts for path in completed)
    isotherm = sum("isotherm" in path.parts for path in completed)
    print(f"Abgeschlossene Teilfaelle: Drucksprung {jump}/8, Isotherme {isotherm}/24")
    print("Bericht:", "vorhanden" if (directory / "REPORT.md").exists() else "wird automatisch erzeugt")
    print()
    print("Aktualisierung alle 5 s. tmux: Ctrl-b 0 = Worker, Ctrl-b 1 = Status")
    print("Verzeichnis:", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    while True:
        try:
            render(args.directory)
        except Exception as exc:
            print("Dashboard-Fehler:", type(exc).__name__, str(exc))
        time.sleep(5)
