#!/usr/bin/env python3
"""Render the synchronized full CO2-loaded NP and LP MD frames side by side."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ase.io import read


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/module_D_mil53_co2/np_lp_298K_showcase_v1"


def main() -> None:
    frames = read(OUT / "np_and_lp_side_by_side.extxyz", index=":")
    if len(frames) != 12 or any(len(frame) != 2220 for frame in frames):
        raise ValueError("Expected the 12-frame NP/LP paired trajectory")
    x_max = max(float(frame.positions[:, 0].max()) for frame in frames) + 2
    z_max = max(float(frame.positions[:, 2].max()) for frame in frames) + 2
    image_frames = []
    for frame in frames:
        positions = frame.positions
        symbols = np.array(frame.get_chemical_symbols())
        phase = frame.arrays["phase_id"]
        guest = np.zeros(len(frame), dtype=bool)
        guest[912:1026] = True
        guest[1026 + 912:] = True
        fig, ax = plt.subplots(figsize=(11, 5), dpi=100)
        for element, color, size in (("H", "#c2c2c2", 3), ("C", "#4a4a4a", 6),
                                     ("O", "#db4b45", 8), ("Al", "#1666a6", 30)):
            keep = (symbols == element) & ~guest
            ax.scatter(positions[keep, 0], positions[keep, 2], s=size, c=color,
                       linewidths=0, alpha=0.8, label=element)
        ax.scatter(positions[guest, 0], positions[guest, 2], s=9,
                   c="#d27a00", linewidths=0, alpha=0.6, label="CO₂")
        np_x = np.median(positions[phase == 0, 0])
        lp_x = np.median(positions[phase == 1, 0])
        ax.text(np_x, z_max + 1, "NP-nah · 38 CO₂", ha="center", fontsize=12, weight="bold")
        ax.text(lp_x, z_max + 1, "LP · 94 CO₂", ha="center", fontsize=12, weight="bold")
        ax.set(xlim=(0, x_max), ylim=(-1, z_max + 3), xlabel="x (Å)", ylabel="z (Å)",
               title="MIL-53(Al) + CO₂: zwei simulierte Phasen, gemeinsame Zeitachse")
        ax.set_aspect("equal")
        ax.legend(loc="lower center", ncol=5, fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        image_frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB"))
        plt.close(fig)
    image_frames[0].save(OUT / "np_and_lp_md_side_by_side.gif", save_all=True,
                         append_images=image_frames[1:], duration=450, loop=0, optimize=True)
    print(OUT / "np_and_lp_md_side_by_side.gif")


if __name__ == "__main__":
    main()
