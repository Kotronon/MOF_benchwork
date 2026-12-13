"""Screen MH/POLAR checkpoints against released uMOF isolated-atom labels.

This is a model-only comparison using the atom frames shipped with the uMOF
release. It does not submit DFT, train models, or run GCMC. POLAR uses an
explicit placeholder total_spin=1 because the released frames do not contain
the required total-spin multiplicity.
"""
from __future__ import annotations

import csv
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from ase.io import read

from modules.module_c_mlips.potential_backends.calculators import build_ase_calculator
from modules.module_c_mlips.umof_finetuning import sha256_file
from modules.module_c_mlips.umof_profiles import polar_conditioning


REFERENCE_FILE = Path("external/umof_data/isolated_atoms.extxyz")
ELEMENTS = ("Al", "C", "Cu", "H", "Mg", "N", "O", "Zn", "Zr")
MODELS = (
    {"name": "MH foundation", "path": Path("external/umof_models/uMOF-MH.model"),
     "model_type": "ScaleShiftMACE", "head": "r2scan+d4", "polar": False},
    {"name": "MH finetuned 25%", "path": Path(
        "outputs/module_C_umof_finetuning_matrix_v2/025pct/seed-12345/models/"
        "umof_mh_adsorption_finetuned.model"), "model_type": "ScaleShiftMACE",
     "head": "Default", "polar": False},
    {"name": "POLAR foundation", "path": Path("external/umof_models/uMOF-POLAR.model"),
     "model_type": "PolarMACE", "head": "r2scan+d4", "polar": True},
    {"name": "POLAR finetuned 25%", "path": Path(
        "outputs/umof_polar_24h_float32/025pct/seed-12345/models/"
        "umof_polar_adsorption_finetuned.model"), "model_type": "PolarMACE",
     "head": "Default", "polar": True},
)


def run(output: Path) -> dict[str, Any]:
    references = read(REFERENCE_FILE, index=":")
    by_element = {}
    for atoms in references:
        symbols = atoms.get_chemical_symbols()
        if len(symbols) == 1:
            by_element[symbols[0]] = atoms
    missing = sorted(set(ELEMENTS) - set(by_element))
    if missing:
        raise ValueError(f"Released isolated-atom file is missing: {missing}")

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    summaries = []
    for dtype in ("float32", "float64"):
        for model_spec in MODELS:
            checkpoint = model_spec["path"]
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")
            calculator = build_ase_calculator({
                "backend": "mace-torch",
                "name": model_spec["name"],
                "model": str(checkpoint),
                "model_type": model_spec["model_type"],
                "head": model_spec["head"],
                "device": "cpu",
                "default_dtype": dtype,
                "dispersion": False,
            })
            model_rows = []
            for element in ELEMENTS:
                atoms = by_element[element].copy()
                reference_ev = float(atoms.info["dft_energy"])
                initial_magmoms = atoms.arrays.get("initial_magmoms")
                initial_magmom = None if initial_magmoms is None else float(initial_magmoms[0])
                spin_multiplicity = None
                if model_spec["polar"]:
                    spin_multiplicity = 1
                    atoms.info.update(total_charge=0.0, total_spin=float(spin_multiplicity))
                    polar_conditioning(atoms)
                atoms.calc = calculator
                predicted_ev = float(atoms.get_potential_energy())
                row = {
                    "model": model_spec["name"],
                    "model_type": model_spec["model_type"],
                    "checkpoint": str(checkpoint),
                    "head": model_spec["head"],
                    "dtype": dtype,
                    "device": "cpu",
                    "element": element,
                    "charge": 0,
                    "polar_total_spin_assumption": spin_multiplicity,
                    "released_initial_magmom": initial_magmom,
                    "reference_energy_ev": reference_ev,
                    "model_energy_ev": predicted_ev,
                    "residual_ev": predicted_ev - reference_ev,
                    "cell_A": atoms.cell.lengths().tolist(),
                    "pbc": atoms.pbc.tolist(),
                }
                rows.append(row)
                model_rows.append(row)
            residuals = np.asarray([row["residual_ev"] for row in model_rows], dtype=float)
            summaries.append({
                "name": model_spec["name"],
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "head": model_spec["head"],
                "dtype": dtype,
                "device": "cpu",
                "mean_residual_ev_per_atom": float(residuals.mean()),
                "rmse_ev_per_atom": float(np.sqrt(np.mean(residuals ** 2))),
            })
            del calculator
            gc.collect()

    csv_path = output / "isolated_atom_residuals.csv"
    fields = list(rows[0])
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "schema": "umof_isolated_atom_screen.v1",
        "scope": "screening against released uMOF isolated-atom labels; not a new VASP calculation",
        "reference_file": str(REFERENCE_FILE),
        "reference_file_sha256": sha256_file(REFERENCE_FILE),
        "reference_level": "uMOF release labels, reported as r2SCAN-D4 in the paper",
        "elements": list(ELEMENTS),
        "frame_count": len(ELEMENTS),
        "models": summaries,
        "rows": rows,
        "artifacts": {"isolated_atom_residuals_csv": str(csv_path)},
        "spin_limitation": (
            "The released frames contain initial_magmoms, not a verified total-spin multiplicity. "
            "POLAR predictions used total_charge=0 and total_spin=1 for every atom; "
            "interpret POLAR residuals as conditional screening only."
        ),
        "interpretation_limitations": [
            "The source atom cells are the published 15.0 x 15.1 x 15.2 A geometries; this screen does not vary cell size.",
            "A single-atom residual does not by itself establish the cause of adsorption or force errors.",
            "Element-linear offsets should cancel from consistently subtracted adsorption energies.",
        ],
        "input_sha256": {str(model["path"]): sha256_file(model["path"]) for model in MODELS},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "ase": importlib.metadata.version("ase"),
            "mace_torch": importlib.metadata.version("mace-torch"),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.output_dir)
    print(json.dumps(result["models"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())