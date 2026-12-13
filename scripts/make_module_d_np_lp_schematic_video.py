#!/usr/bin/env python3
"""Render an illustrative MIL-53 NP/LP domain mixture, not simulation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "reports/module_d_cause_audit_2026-11-23/np_lp_coexistence_schematic.mp4"
BG = "#0c1424"
FG = "#f1f5f9"
MUTED = "#9baec1"
NP = "#f39c73"
LP = "#55c4d6"
N_COLS = 8
N_ROWS = 4
N_CELLS = N_COLS * N_ROWS


def np_fraction(progress: float) -> float:
    # Hand-picked visual sequence; never interpreted as pressure or equilibrium.
    knots = ([0, .10, .25, .38, .52, .63, .78, .90, 1],
             [0, 0, .5, .5, 1, 1, .5, .5, 0])
    return float(np.interp(progress, *knots))


def draw_frame(fig, ax, frame: int, total: int) -> None:
    ax.clear()
    ax.set_facecolor(BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    progress = frame / (total - 1)
    fraction = np_fraction(progress)
    count = round(N_CELLS * fraction)

    ax.text(.65, 8.45, "NP + LP: gemischte Porendomänen", color=FG,
            fontsize=25, fontweight="bold", va="top")
    ax.text(.65, 7.93, "Schematische Darstellung · keine MD-/GCMC-Trajektorie",
            color=MUTED, fontsize=11, va="top")

    # The left-to-right front is an illustrative spatial ordering, not a
    # predicted propagation mechanism for a particular material or pressure.
    order = sorted(((c, r) for c in range(N_COLS) for r in range(N_ROWS)),
                   key=lambda pair: (pair[0] + .24 * np.sin(2.2 * pair[1]), pair[1]))
    selected = set(order[:count])
    x0, y0, dx, dy = .90, 1.65, 1.12, 1.27
    for c in range(N_COLS):
        for r in range(N_ROWS):
            x = x0 + c * dx
            y = y0 + r * dy
            is_np = (c, r) in selected
            color = NP if is_np else LP
            ax.add_patch(Rectangle((x - .48, y - .51), .96, 1.02,
                                   facecolor="#162337", edgecolor="#26364b", lw=.7))
            # Winerack pore cross-sections are stylized diamonds. Their sizes
            # are chosen for legibility and are not crystallographic coordinates.
            half_w, half_h = (.31, .29) if is_np else (.43, .43)
            verts = [(x, y + half_h), (x + half_w, y),
                     (x, y - half_h), (x - half_w, y)]
            ax.add_patch(Polygon(verts, closed=True, facecolor=color,
                                 edgecolor=FG, alpha=.92, lw=1.1))
            ax.text(x, y, "NP" if is_np else "LP", color=BG,
                    fontsize=8, fontweight="bold", ha="center", va="center")

    ax.plot([10.25, 10.25], [1.32, 7.45], color="#35455c", lw=1)
    ax.text(10.73, 7.30, "Anteile in diesem Bild", color=FG,
            fontsize=16, fontweight="bold")
    ax.add_patch(Rectangle((10.75, 6.35), 4.25 * fraction, .42,
                           facecolor=NP, edgecolor="none"))
    ax.add_patch(Rectangle((10.75 + 4.25 * fraction, 6.35),
                           4.25 * (1 - fraction), .42, facecolor=LP, edgecolor="none"))
    ax.text(10.75, 5.85, f"NP  {fraction:5.0%}", color=NP, fontsize=20,
            fontweight="bold")
    ax.text(10.75, 5.32, f"LP  {1-fraction:5.0%}", color=LP, fontsize=20,
            fontweight="bold")
    ax.text(10.75, 4.37, "Jedes Kästchen steht für eine", color=MUTED, fontsize=12)
    ax.text(10.75, 4.04, "Domäne mit enger oder weiter Pore.", color=MUTED, fontsize=12)
    ax.text(10.75, 3.28, "Die Anteile sind hier vorgegeben.", color=FG, fontsize=12)
    ax.text(10.75, 2.92, "Sie stammen aus keiner Isotherme.", color=FG, fontsize=12)
    ax.text(10.75, 1.90, "Für eine Vorhersage braucht es", color=MUTED, fontsize=11)
    ax.text(10.75, 1.60, "NP/LP-Energien und Phasengleichgewicht.",
            color=MUTED, fontsize=11)
    ax.text(.70, .52,
            "MIL-53-Prinzip: CO₂ kann LP → NP → LP auslösen; die Skizze zeigt mögliche Koexistenz.",
            color=MUTED, fontsize=10)
    fig.canvas.draw_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--ffmpeg", type=Path,
                        default=Path("/home/ge64zuq/miniforge3/envs/MOF_sim/bin/ffmpeg"))
    args = parser.parse_args()
    if args.fps < 1 or args.seconds < 1 or not args.ffmpeg.is_file():
        parser.error("Positive fps and duration plus an installed ffmpeg are required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["animation.ffmpeg_path"] = str(args.ffmpeg)
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    total = args.fps * args.seconds
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "21"])
    with writer.saving(fig, str(args.output), dpi=100):
        for frame in range(total):
            draw_frame(fig, ax, frame, total)
            writer.grab_frame()
    draw_frame(fig, ax, round(total * .32), total)
    fig.savefig(args.output.with_suffix(".png"), dpi=100, facecolor=BG)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
