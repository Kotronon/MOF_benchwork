#!/usr/bin/env python3
"""Combine short NP/LP MD pieces and an explicitly geometric opening illustration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ase import Atoms
from ase.io import read, write


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/module_D_mil53_co2"
NP = BASE / "stracke_2025_980_full_mh_298K_np_quick_v1"
LP = BASE / "stracke_2025_1500_full_mh_298K_lp_quick_v1"
OUT = BASE / "np_lp_298K_showcase_v1"
HOST_ATOMS = 912
OPENING_FRAMES = 21


def host_frame(source: Atoms, segment: str, phase_coordinate: float,
               index: int, elapsed_fs: float | None = None) -> Atoms:
    result = source[:HOST_ATOMS].copy()
    result.calc = None
    result.info.clear()
    result.info.update(segment=segment, phase_coordinate=phase_coordinate,
                       frame=index, volume_A3_per_4Al=result.get_volume() / 12)
    if elapsed_fs is not None:
        result.info["segment_time_fs"] = elapsed_fs
    return result


def main() -> None:
    np_report = json.loads((NP / "report.json").read_text())
    lp_report = json.loads((LP / "report.json").read_text())
    np_frames = read(NP / "trajectory.extxyz", index=":")
    lp_frames = read(LP / "trajectory.extxyz", index=":")
    if len(np_frames) != 12 or len(lp_frames) != 12:
        raise ValueError(f"Expected 12 synchronized frames each; got {len(np_frames)}, {len(lp_frames)}")
    if np_frames[0].get_chemical_symbols()[:HOST_ATOMS] != lp_frames[0].get_chemical_symbols()[:HOST_ATOMS]:
        raise ValueError("Framework atom mapping differs between NP and LP")
    OUT.mkdir(parents=True, exist_ok=True)

    # One visual scene contains both independently simulated full CO2-loaded cells.
    paired_path = OUT / "np_and_lp_side_by_side.extxyz"
    for index, (narrow, large) in enumerate(zip(np_frames, lp_frames)):
        a = narrow.copy()
        b = large.copy()
        a.calc = b.calc = None
        a.wrap()
        b.wrap()
        offset_x = a.positions[:, 0].max() - b.positions[:, 0].min() + 10.0
        b.positions[:, 0] += offset_x
        both = a + b
        both.set_pbc(False)
        low = both.positions.min(axis=0) - 5.0
        both.positions -= low
        extent = both.positions.max(axis=0) + 5.0
        both.set_cell(np.diag(extent))
        both.new_array("phase_id", np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)])
        both.info["frame"] = index
        both.info["np_volume_A3_per_4Al"] = a.get_volume() / 12
        both.info["lp_volume_A3_per_4Al"] = b.get_volume() / 12
        write(paired_path, both, format="extxyz", append=index > 0)

    # Host-only visual opening between the two MD pieces. This middle segment is
    # a geometric interpolation, not a spontaneous trajectory or MLIP integration.
    np_end = host_frame(np_frames[-1], "np_md", 0.0, 0)
    lp_start = host_frame(lp_frames[0], "lp_md", 1.0, 0)
    frac_np = np_end.get_scaled_positions(wrap=True)
    frac_lp = lp_start.get_scaled_positions(wrap=True)
    delta = (frac_lp - frac_np + 0.5) % 1.0 - 0.5
    staged: list[Atoms] = []
    for index, source in enumerate(np_frames):
        staged.append(host_frame(source, "np_md", 0.0, len(staged), index * 2.5))
    for index in range(1, OPENING_FRAMES - 1):
        lam = index / (OPENING_FRAMES - 1)
        cell = (1 - lam) * np_end.cell.array + lam * lp_start.cell.array
        frac = (frac_np + lam * delta) % 1.0
        scene = Atoms(np_end.get_chemical_symbols(), cell=cell, scaled_positions=frac, pbc=True)
        staged.append(host_frame(scene, "guided_opening_geometry", lam, len(staged)))
    for index, source in enumerate(lp_frames):
        staged.append(host_frame(source, "lp_md", 1.0, len(staged), index * 2.5))
    stitched_path = OUT / "np_opening_lp_host_showcase.extxyz"
    for index, frame in enumerate(staged):
        write(stitched_path, frame, format="extxyz", append=index > 0)

    volumes = [frame.info["volume_A3_per_4Al"] for frame in staged]
    indices = np.arange(len(staged))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    n = len(np_frames)
    m = OPENING_FRAMES - 2
    ax.plot(indices[:n], volumes[:n], color="#225ea8", marker="o", ms=3, label="NP: 298 K MD")
    ax.plot(indices[n-1:n+m+1], volumes[n-1:n+m+1], color="#a85812", linestyle="--",
            marker=".", ms=3, label="Geometric opening")
    ax.plot(indices[n+m:], volumes[n+m:], color="#238b45", marker="o", ms=3, label="LP: 298 K MD")
    ax.axvspan(n - 0.5, n + m - 0.5, color="#fdae6b", alpha=0.15)
    ax.set(xlabel="Frame index (middle segment: not MD time)",
           ylabel="Cell volume (Å³ per 4 Al)", title="MIL-53(Al) + CO₂: NP → LP (demo sequence)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "np_opening_lp_volume.png", dpi=180)
    plt.close(fig)

    # A portable, labelled animation of the framework. The middle frames are
    # explicitly marked as geometry, so the viewer cannot mistake them for MD.
    movie_frames = []
    color = {"Al": "#1666a6", "O": "#df4b40", "C": "#484848", "H": "#c2c2c2"}
    symbols = np.array(staged[0].get_chemical_symbols())
    for frame in staged:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        points = frame.positions
        for element in ("H", "C", "O", "Al"):
            keep = symbols == element
            ax.scatter(points[keep, 0], points[keep, 2], s={"H": 4, "C": 8, "O": 10, "Al": 35}[element],
                       c=color[element], label=element, alpha=0.82, linewidths=0)
        segment = frame.info["segment"]
        label = {"np_md": "NP: molecular dynamics", "guided_opening_geometry": "NP → LP: geometric opening",
                 "lp_md": "LP: molecular dynamics"}[segment]
        ax.set(xlim=(-2, 42), ylim=(-2, 31), xlabel="x (Å)", ylabel="z (Å)",
               title=f"MIL-53(Al) + CO₂ | {label}")
        ax.set_aspect("equal")
        ax.text(0.02, 0.02, f"V = {frame.info['volume_A3_per_4Al']:.0f} Å³ / 4 Al",
                transform=ax.transAxes, fontsize=11, bbox={"facecolor": "white", "alpha": 0.85})
        if segment == "guided_opening_geometry":
            ax.text(0.98, 0.02, "Illustration; not MD", ha="right", transform=ax.transAxes,
                    fontsize=9, color="#9c3d12", bbox={"facecolor": "white", "alpha": 0.85})
        ax.legend(loc="upper right", ncol=4, fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        movie_frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB"))
        plt.close(fig)
    movie_frames[0].save(OUT / "np_opening_lp_showcase.gif", save_all=True,
                         append_images=movie_frames[1:], duration=180, loop=0, optimize=True)

    summary = {
        "paired_trajectory": paired_path.name,
        "paired_frames": len(np_frames),
        "paired_atoms_per_frame": len(np_frames[0]) + len(lp_frames[0]),
        "np_co2_molecules": np_report["setup"]["co2_molecules"],
        "lp_co2_molecules": lp_report["setup"]["co2_molecules"],
        "np_md_duration_fs": 20.0,
        "lp_md_duration_fs": 20.0,
        "host_showcase": stitched_path.name,
        "showcase_gif": "np_opening_lp_showcase.gif",
        "host_showcase_frames": len(staged),
        "host_showcase_segments": {"np_md_frames": n, "guided_geometry_frames": m,
                                    "lp_md_frames": len(lp_frames)},
        "endpoint_volumes_A3_per_4Al": [volumes[n-1], volumes[n+m]],
        "interpretation": "NP and LP endpoints have separate short MLIP MD trajectories. The middle opening is a geometric interpolation with no force or time integration. No spontaneous phase transition is claimed.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
