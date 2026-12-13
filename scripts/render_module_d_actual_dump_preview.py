#!/usr/bin/env python3
"""Render two independent, real LAMMPS trajectories as a comparison video."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LP = ROOT / "outputs/module_D_mil53_co2/runs/classical_phase_lp_5_7bar_seed12345_v1/jobs/rigid__p000__seed12345/results/rigid__p000__seed12345/trajectory.lammpstrj"
NARROW = ROOT / "outputs/module_D_mil53_co2/ovito_narrow_exploratory_2ps_v1/trajectory.lammpstrj"
OUT = ROOT / "reports/module_d_cause_audit_2026-11-23/mil53_actual_trajectories_side_by_side.mp4"
FFMPEG = "/home/ge64zuq/miniforge3/envs/MOF_sim/bin/ffmpeg"


def load_frames(path: Path) -> list[dict]:
    result = []
    with path.open(encoding="utf-8") as handle:
        while handle.readline():
            step = int(handle.readline())
            assert handle.readline().strip() == "ITEM: NUMBER OF ATOMS"
            count = int(handle.readline())
            assert handle.readline().startswith("ITEM: BOX BOUNDS")
            bounds = [list(map(float, handle.readline().split())) for _ in range(3)]
            header = handle.readline().split()[2:]
            columns = {name: index for index, name in enumerate(header)}
            atoms = np.asarray([np.fromstring(handle.readline(), sep=" ")
                                for _ in range(count)])
            if atoms.shape != (count, len(header)):
                raise ValueError(f"Truncated frame {step} in {path}")
            xy = bounds[0][2] if len(bounds[0]) > 2 else 0.
            xz = bounds[1][2] if len(bounds[1]) > 2 else 0.
            yz = bounds[2][2] if len(bounds[2]) > 2 else 0.
            lx = bounds[0][1] - bounds[0][0] - (
                max(0., xy, xz, xy + xz) - min(0., xy, xz, xy + xz))
            ly = bounds[1][1] - bounds[1][0] - (max(0., yz) - min(0., yz))
            lz = bounds[2][1] - bounds[2][0]
            result.append({
                "step": step,
                "type": atoms[:, columns["type"]].astype(int),
                "x": atoms[:, columns["x"]],
                "z": atoms[:, columns["z"]],
                "nco2": (count - 1216) // 3,
                "volume": lx * ly * lz / 16,
            })
    if not result:
        raise ValueError(f"No dump frames in {path}")
    return result


def draw_system(ax, frame: dict, title: str, subtitle: str) -> None:
    ax.clear()
    ax.set_facecolor("#111e31")
    atom_type = frame["type"]
    host = (atom_type >= 2) & (atom_type <= 8)
    al = atom_type == 1
    guest_c = atom_type == 9
    guest_o = atom_type == 10
    ax.scatter(frame["x"][host], frame["z"][host], s=3,
               color="#8ea4bb", alpha=.48, linewidths=0, label="Gerüst")
    ax.scatter(frame["x"][al], frame["z"][al], s=15,
               color="#58bbd1", alpha=.9, linewidths=0, label="Al")
    ax.scatter(frame["x"][guest_o], frame["z"][guest_o], s=17,
               color="#f29b73", alpha=.95, linewidths=0, label="CO₂-O")
    ax.scatter(frame["x"][guest_c], frame["z"][guest_c], s=26,
               color="#f5d276", alpha=1, linewidths=0, label="CO₂-C")
    ax.set_xlim(-2, 41)
    ax.set_ylim(-2, 30)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#344761")
    ax.set_title(title, color="#f0f5fa", fontsize=18, fontweight="bold", loc="left", pad=15)
    ax.text(.01, 1.015, subtitle, transform=ax.transAxes, color="#9fb3c9",
            fontsize=10, va="bottom")
    ax.text(.03, .04, f"{frame['nco2']} CO₂  ·  V = {frame['volume']:.1f} Å³ / 4 Al",
            transform=ax.transAxes, color="#f0f5fa", fontsize=10,
            bbox={"facecolor": "#0b1424", "edgecolor": "none", "alpha": .85,
                  "boxstyle": "round,pad=.4"})


def main() -> None:
    left = load_frames(LP)
    right = load_frames(NARROW)
    if len(left) != len(right) or len(left) != 81:
        raise ValueError("Expected the two audited 81-frame trajectories")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor("#0b1424")
    fig.subplots_adjust(left=.03, right=.97, top=.79, bottom=.08, wspace=.06)
    fig.text(.04, .94, "Echte LAMMPS-Trajektorien · zwei unabhängige Läufe",
             color="#f0f5fa", fontsize=23, fontweight="bold", va="top")
    fig.text(.04, .885,
             "x–z-Projektion aller Atome; keine räumliche NP/LP-Koexistenz in einem Kristall",
             color="#9fb3c9", fontsize=12, va="top")
    frame_label = fig.text(.04, .035, "", color="#9fb3c9", fontsize=10)
    matplotlib.rcParams["animation.ffmpeg_path"] = FFMPEG
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=10, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "21"])
    with writer.saving(fig, str(OUT), dpi=100):
        for index, (lp, narrow) in enumerate(zip(left, right)):
            draw_system(axes[0], lp, "LP", "298 K · 5 bar · starrer GCMC-Zweig")
            draw_system(axes[1], narrow, "Enger Modellstart",
                        "298 K · 5 bar · NPT, keine validierte NP-Phase")
            frame_label.set_text(
                f"Frame {index + 1}/81  ·  LP-Schritt {lp['step']}  ·  "
                f"enger Zweig {narrow['step'] * .25 / 1000:.2f} ps")
            writer.grab_frame()
    draw_system(axes[0], left[40], "LP", "298 K · 5 bar · starrer GCMC-Zweig")
    draw_system(axes[1], right[40], "Enger Modellstart",
                "298 K · 5 bar · NPT, keine validierte NP-Phase")
    frame_label.set_text("Standbild aus zwei echten, getrennten LAMMPS-Läufen")
    fig.savefig(OUT.with_suffix(".png"), dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
