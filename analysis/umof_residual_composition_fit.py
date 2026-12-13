"""Fit uMOF test-set total-energy residuals against elemental composition.

Uses the released r2SCAN-D4-labeled held-out dataset and existing MH model
checkpoints. Cached predictions are reused when available; this performs no
training, GCMC, or DFT calculations.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from ase.io import read

from analysis.umof_energy_reference_audit import fit_element_offsets, sha256_file
from modules.module_c_mlips.umof_finetuning import sha256_file as file_sha256
from modules.module_c_mlips.umof_workflow import predict


ROOT = Path("outputs/module_C_umof_finetuning_matrix_v2")
DATASET = ROOT / "025pct/seed-12345/datasets/test.extxyz"
PREDICTION_CACHE = ROOT / "prediction_cache"
MODELS = [
    {
        "name": "MH foundation",
        "path": ROOT / "assets/uMOF-MH.model",
        "head": "r2scan+d4",
    },
    {
        "name": "MH finetuned 25%",
        "path": ROOT / "025pct/seed-12345/models/umof_mh_adsorption_finetuned.model",
        "head": "Default",
    },
]


def analyze(dataset: Path, cache: Path, output: Path, *, device: str) -> dict[str, Any]:
    frames = read(dataset, index=":")
    if not frames:
        raise ValueError(f"Empty test dataset: {dataset}")
    if any("REF_energy" not in atoms.info for atoms in frames):
        raise ValueError("Every test frame must have its released REF_energy label")
    identifiers = [str(atoms.info.get("umof_frame_id", "")) for atoms in frames]
    if any(not identifier for identifier in identifiers):
        raise ValueError("Test frames require umof_frame_id values")

    reference = np.asarray([float(atoms.info["REF_energy"]) for atoms in frames])
    result_models = []
    csv_rows = []
    for specification in MODELS:
        checkpoint = specification["path"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
        energies, _ = predict(
            dataset,
            checkpoint,
            specification["head"],
            cache,
            device=device,
            model="mh",
            dtype="float64",
        )
        if len(energies) != len(frames):
            raise ValueError(f"Prediction/frame count mismatch for {specification['name']}")

        residuals = np.asarray(energies, dtype=float) - reference
        records = []
        for row_index, (atoms, prediction, residual) in enumerate(
            zip(frames, energies, residuals, strict=True)
        ):
            composition: dict[str, int] = {}
            for symbol in atoms.get_chemical_symbols():
                composition[symbol] = composition.get(symbol, 0) + 1
            row = {
                "model": specification["name"],
                "row_index": row_index,
                "frame_id": str(atoms.info["umof_frame_id"]),
                "mof_id": str(atoms.info.get("umof_mof_id", "unknown")),
                "guest_counts": atoms.info.get("umof_guest_counts", "{}"),
                "atom_count": len(atoms),
                "composition": composition,
                "model_energy_ev": float(prediction),
                "dft_energy_ev": float(atoms.info["REF_energy"]),
                "residual_ev": float(residual),
                "residual_ev_per_atom": float(residual / len(atoms)),
            }
            records.append({"composition": composition, "residual_ev": float(residual)})
            csv_rows.append(row)

        result_models.append({
            "name": specification["name"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
            "head": specification["head"],
            "dtype": "float64",
            "device": device,
            "frame_count": len(frames),
            "mean_total_residual_ev": float(residuals.mean()),
            "rmse_total_residual_ev": float(np.sqrt(np.mean(residuals ** 2))),
            "element_linear_fit": fit_element_offsets(records),
        })

    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "frame_residuals.csv"
    fields = ["model", "row_index", "frame_id", "mof_id", "guest_counts", "atom_count",
              "model_energy_ev", "dft_energy_ev", "residual_ev", "residual_ev_per_atom"]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({key: row[key] for key in fields})

    summary = {
        "schema": "umof_residual_composition_fit.v1",
        "scope": "held-out uMOF 25% test split; released r2SCAN-D4 reference labels; no training/GCMC/DFT",
        "frame_count": len(frames),
        "test_split_used_for_checkpoint_selection": False,
        "dataset": str(dataset),
        "dataset_sha256": sha256_file(dataset),
        "models": result_models,
        "artifacts": {"frame_residuals_csv": str(csv_path)},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "ase": importlib.metadata.version("ase"),
            "mace_torch": importlib.metadata.version("mace-torch"),
        },
        "interpretation_limitations": [
            "A rank-deficient composition matrix cannot identify all elemental coefficients independently.",
            "A composition-linear fit is evidence of composition-correlated energy error, not proof that the error is a pure isolated-atom E0 shift.",
            "Element-linear energy shifts do not by themselves explain force errors and should cancel from consistently subtracted adsorption energies.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--cache-dir", type=Path, default=PREDICTION_CACHE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    summary = analyze(args.dataset, args.cache_dir, args.output_dir, device=args.device)
    print(json.dumps(summary["models"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())