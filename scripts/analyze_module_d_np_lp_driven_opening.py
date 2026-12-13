#!/usr/bin/env python3
"""Plot and animate a completed, mechanically driven NP-to-LP MD run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ase.io import read


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/module_D_mil53_co2/np_lp_driven_opening_298K_v1"


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.directory.resolve()
    report = json.loads((OUT / "report.json").read_text())
    with (OUT / "history.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    frames = read(OUT / "trajectory.extxyz", index=":")
    if len(rows) != len(frames) or len(frames) != report["trajectory_frames"]:
        raise ValueError("History/trajectory/report frame counts differ")
    co2_bonds = {"driven": [], "released": []}
    co2_angles = {"driven": [], "released": []}
    for frame, row in zip(frames, rows):
        segment = row["segment"]
        for start in range(912, len(frame), 3):
            if frame.get_chemical_symbols()[start:start + 3] != ["O", "C", "O"]:
                raise ValueError("CO2 atom triplet changed")
            co2_bonds[segment].extend((frame.get_distance(start, start + 1, mic=True),
                                       frame.get_distance(start + 1, start + 2, mic=True)))
            co2_angles[segment].append(frame.get_angle(start, start + 1, start + 2, mic=True))
    geometry = {
        segment: {"co2_bond_A_min": float(np.min(co2_bonds[segment])),
                  "co2_bond_A_max": float(np.max(co2_bonds[segment])),
                  "co2_angle_deg_min": float(np.min(co2_angles[segment])),
                  "co2_angle_deg_max": float(np.max(co2_angles[segment]))}
        for segment in co2_bonds
    }
    (OUT / "geometry_check.json").write_text(json.dumps(geometry, indent=2) + "\n")
    time_fs = np.array([float(row["time_fs"]) for row in rows])
    volume = np.array([float(row["volume_A3_per_4Al"]) for row in rows])
    temperature = np.array([float(row["temperature_K"]) for row in rows])
    force = np.array([float(row["max_force_eV_A"]) for row in rows])
    driven = np.array([row["segment"] == "driven" for row in rows])
    release_start = time_fs[driven][-1]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax in axes:
        ax.axvspan(0, release_start, color="#fdae6b", alpha=0.16)
        ax.axvline(release_start, color="#985a1b", ls="--", lw=1)
        ax.grid(alpha=0.25)
    axes[0].plot(time_fs, volume, "o-", ms=3, color="#2867a0")
    axes[0].set_ylabel("Volume (Å³ per 4 Al)")
    axes[1].plot(time_fs, temperature, "o-", ms=3, color="#b65424")
    axes[1].axhline(298, color="gray", ls=":", lw=1)
    axes[1].set_ylabel("Temperature (K)")
    axes[2].plot(time_fs, force, "o-", ms=3, color="#6252a2")
    axes[2].set_ylabel("Maximum force (eV/Å)")
    axes[2].set_xlabel("MD time (fs)")
    axes[0].set_title("MIL-53(Al) + 38 CO₂: imposed NP→LP opening, then 5 bar NPT")
    axes[0].text(0.01, 0.96, "Cell deformation prescribed", transform=axes[0].transAxes,
                 va="top", fontsize=9)
    axes[0].text(0.99, 0.96, "Constraint released", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "driven_opening_diagnostics.png", dpi=180)
    plt.close(fig)

    symbols = np.array(frames[0].get_chemical_symbols())
    colors = {"H": "#c2c2c2", "C": "#4a4a4a", "O": "#db4b45", "Al": "#1666a6"}
    images = []
    for frame, row in zip(frames, rows):
        points = frame.positions
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        for element, size in (("H", 4), ("C", 7), ("O", 9), ("Al", 32)):
            selection = (symbols == element) & (np.arange(len(frame)) < 912)
            ax.scatter(points[selection, 0], points[selection, 2],
                       s=size, c=colors[element], linewidths=0, alpha=0.8, label=element)
        ax.scatter(points[912:, 0], points[912:, 2], s=10, c="#d27a00",
                   linewidths=0, alpha=0.7, label="CO₂")
        segment = row["segment"]
        label = "externally imposed opening" if segment == "driven" else "constraint released · NPT at 5 bar"
        ax.set(xlim=(-2, 42), ylim=(-2, 32), xlabel="x (Å)", ylabel="z (Å)",
               title=f"MIL-53(Al) + CO₂ | {label}")
        ax.set_aspect("equal")
        ax.text(0.02, 0.02,
                f"t = {float(row['time_fs']):.1f} fs | V = {float(row['volume_A3_per_4Al']):.0f} Å³ / 4 Al",
                transform=ax.transAxes, fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85})
        ax.legend(loc="upper right", ncol=5, fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB"))
        plt.close(fig)
    images[0].save(OUT / "driven_opening.gif", save_all=True,
                   append_images=images[1:], duration=230, loop=0, optimize=True)
    driven_images = images[:int(driven.sum())]
    driven_images[0].save(OUT / "driven_opening_only.gif", save_all=True,
                          append_images=driven_images[1:], duration=280, loop=0,
                          optimize=True)
    print(json.dumps({"frames": len(frames), "co2_geometry": geometry,
                      "opening_start_A3_per_4Al": volume[0],
                      "after_driving_A3_per_4Al": volume[driven][-1],
                      "after_release_A3_per_4Al": volume[-1]}, indent=2))


if __name__ == "__main__":
    main()
