#!/usr/bin/env python3
"""Extend guest equilibration and NPT for 43-CO2 exploratory narrow probes.

This is a fixed-loading mechanical test of the current QuickFF/TraPPE model.
It does not establish a CO2-NP phase or adsorption equilibrium.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_once(path: Path, value: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise FileExistsError(f"Existing input differs: {path}")
        return
    path.write_text(value, encoding="utf-8")


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return text.replace(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("guest", "npt"))
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.stage == "guest":
        source = directory / "guest_shakedown.in"
        text = source.read_text(encoding="utf-8")
        text = replace_once(text, "run 200\n", "run 2000\n")
        text = replace_once(text, "thermo 20\n", "thermo 100\n")
        output = directory / "guest_shakedown_0p5ps.in"
    else:
        if not (directory / "loaded_shakedown_with_images.data").is_file():
            parser.error("First run guest equilibration and rerun prepare_module_d_loaded_np_probe.py")
        source = directory / "loaded_npt_with_images.in"
        text = source.read_text(encoding="utf-8")
        text = replace_once(
            text, "run 1000\n",
            "dump trajectory all custom 100 npt_target.lammpstrj "
            "id mol type q x y z ix iy iz\n"
            "dump_modify trajectory sort id first yes format float %.16g\n"
            "run 8000\nundump trajectory\n",
        )
        text = replace_once(text, "write_data loaded_npt_0p25ps.data",
                            "write_data loaded_npt_target.data")
        output = directory / "loaded_npt_target.in"
    write_once(output, text)
    print(output)


if __name__ == "__main__":
    main()
