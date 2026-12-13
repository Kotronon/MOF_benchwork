"""Offline audit of uMOF atomic energy references and fixed-geometry controls.

No training, GCMC, DFT submission, or VASP input generation is performed. DFT
results must be supplied as a provenance-checked JSON manifest from the cluster.
See ``--help`` and ``validate_dft_manifest`` for the accepted input contract.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np

from modules.module_c_mlips.umof_finetuning import KNOWN_GAS_FORMULAS

DEFAULT_DATASET_DIRECTORY = Path(
    "outputs/module_C_umof_finetuning_matrix_v2/100pct/seed-12345/datasets"
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


    def geometry_sha256(atoms: Any) -> str:
        digest = hashlib.sha256()
        for values in (atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc):
            digest.update(np.asarray(values).tobytes())
        return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def inventory_frames(frames: list[Any]) -> dict[str, Any]:
    """Count element occurrence and roles using released guest-count metadata."""
    totals: Counter[str] = Counter()
    host_totals: Counter[str] = Counter()
    gas_totals: Counter[str] = Counter()
    unclassified_totals: Counter[str] = Counter()
    roles: dict[str, set[str]] = defaultdict(set)
    formulas = {gas: Counter(formula) for gas, formula in KNOWN_GAS_FORMULAS.items()}
    frame_count = 0
    for frame_index, atoms in enumerate(frames):
        frame_count += 1
        counts = Counter(atoms.get_chemical_symbols())
        totals.update(counts)
        raw_guest_counts = atoms.info.get("umof_guest_counts")
        if raw_guest_counts is None:
            unclassified_totals.update(counts)
            for element in counts:
                roles[element].add("framework_or_unclassified")
            continue
        guest_counts = json.loads(raw_guest_counts) if isinstance(raw_guest_counts, str) else raw_guest_counts
        if not isinstance(guest_counts, dict):
            raise ValueError(f"Frame {frame_index}: umof_guest_counts must be a JSON object")
        gas_composition: Counter[str] = Counter()
        for gas, number in guest_counts.items():
            if gas not in formulas or not isinstance(number, int) or number < 0:
                raise ValueError(f"Frame {frame_index}: invalid gas count {gas!r}={number!r}")
            gas_composition.update({element: amount * number for element, amount in formulas[gas].items()})
        framework = counts - gas_composition
        if any(value < 0 for value in framework.values()):
            raise ValueError(f"Frame {frame_index}: guest formula exceeds frame composition")
        host_totals.update(framework)
        gas_totals.update(gas_composition)
        for element, value in framework.items():
            if value:
                roles[element].add("framework")
        for element, value in gas_composition.items():
            if value:
                roles[element].add("gas")
    elements = sorted(totals)
    return {
        "frame_count": frame_count,
        "elements": [{"element": symbol, "total_occurrences": totals[symbol],
                      "framework_occurrences": host_totals[symbol],
                      "gas_occurrences": gas_totals[symbol],
                      "unclassified_occurrences": unclassified_totals[symbol],
                      "roles": sorted(roles[symbol])}
                     for symbol in elements],
        "element_set": elements,
    }


def validate_dft_manifest(manifest: dict[str, Any]) -> None:
    """Fail closed unless the DFT export establishes reference-method provenance."""
    protocol = manifest.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("DFT manifest requires a protocol object")
    required_protocol = (
        "functional", "dispersion", "d4_version", "d4_settings", "vasp_version", "incar_sha256",
        "kpoints_sha256", "pseudopotentials", "reference_source",
        "reference_source_sha256", "protocol_match_confirmed",
    )
    missing = [key for key in required_protocol if key not in protocol]
    if missing:
        raise ValueError("DFT protocol is missing: " + ", ".join(missing))
    if str(protocol["functional"]).casefold() != "r2scan":
        raise ValueError("DFT functional must be r2SCAN")
    if str(protocol["dispersion"]).casefold() not in {"d4", "r2scan-d4"}:
        raise ValueError("DFT dispersion must be D4")
    if protocol["protocol_match_confirmed"] is not True:
        raise ValueError("uMOF reference-setting match has not been explicitly confirmed")
    for label, digest in (("INCAR", protocol["incar_sha256"]),
                          ("KPOINTS", protocol["kpoints_sha256"]),
                          ("reference source", protocol["reference_source_sha256"])):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Invalid {label} SHA-256")
    if not isinstance(protocol["pseudopotentials"], dict) or not protocol["pseudopotentials"]:
        raise ValueError("DFT protocol requires per-element pseudopotential metadata")
    for element, potential in protocol["pseudopotentials"].items():
        if not isinstance(potential, dict) or not potential.get("label"):
            raise ValueError(f"Missing pseudopotential label for {element}")
        if len(str(potential.get("sha256", ""))) != 64:
            raise ValueError(f"Missing pseudopotential SHA-256 for {element}")
    atom_rows = manifest.get("isolated_atoms")
    if not isinstance(atom_rows, dict) or not atom_rows:
        raise ValueError("DFT manifest requires isolated_atoms keyed by element")
    for element, row in atom_rows.items():
        required = ("energy_ev", "charge", "spin_multiplicity", "geometry",
                    "pseudopotential", "input_sha256", "converged")
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError(f"Incomplete isolated-atom record for {element}")
        if row["charge"] != 0 or row["converged"] is not True:
            raise ValueError(f"Isolated atom {element} must be neutral and converged")
        if not math.isfinite(float(row["energy_ev"])) or int(row["spin_multiplicity"]) < 1:
            raise ValueError(f"Invalid energy or spin for isolated atom {element}")
        if len(str(row["input_sha256"])) != 64:
            raise ValueError(f"Missing VASP input SHA-256 for isolated atom {element}")
        geometry = row["geometry"]
        if (not isinstance(geometry, dict) or "cell_A" not in geometry
                or "position_A" not in geometry or geometry.get("pbc") != [True, True, True]):
            raise ValueError(f"Incomplete periodic isolated-atom geometry for {element}")
        cell = geometry["cell_A"]
        if (not isinstance(cell, list) or len(cell) != 3
                or any(not math.isfinite(float(length)) or float(length) < 20.0 for length in cell)):
            raise ValueError(f"Isolated-atom cell must have at least 20 A per side for {element}")
        if not isinstance(geometry["position_A"], list) or len(geometry["position_A"]) != 3:
            raise ValueError(f"Invalid isolated-atom position for {element}")
        if row["pseudopotential"] != protocol["pseudopotentials"].get(element, {}).get("label"):
            raise ValueError(f"Pseudopotential mismatch for isolated atom {element}")
    controls = manifest.get("controls")
    if not isinstance(controls, dict):
        raise ValueError("DFT manifest requires a controls object")
    for identifier, row in controls.items():
        if (not isinstance(row, dict) or any(key not in row for key in
                ("energy_ev", "charge", "spin_multiplicity", "geometry_sha256", "input_sha256", "converged"))
            or row.get("converged") is not True or len(str(row.get("input_sha256", ""))) != 64):
            raise ValueError(f"Incomplete or unconverged DFT control {identifier}")
        if not math.isfinite(float(row["energy_ev"])):
            raise ValueError(f"Nonfinite DFT control energy for {identifier}")


def fit_element_offsets(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit residual = intercept + element counts, reporting rank and residuals."""
    if not records:
        return {"status": "no_controls"}
    elements = sorted({symbol for row in records for symbol in row["composition"]})
    matrix = np.asarray([[1.0] + [float(row["composition"].get(symbol, 0)) for symbol in elements]
                         for row in records], dtype=float)
    target = np.asarray([float(row["residual_ev"]) for row in records], dtype=float)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    fitted = matrix @ coefficients
    error = target - fitted
    return {
        "status": "fit" if rank == matrix.shape[1] else "rank_deficient",
        "control_count": len(records), "rank": int(rank),
        "feature_count": int(matrix.shape[1]),
        "intercept_ev": float(coefficients[0]),
        "element_coefficients_ev_per_atom": {
            symbol: float(coefficients[index + 1]) for index, symbol in enumerate(elements)},
        "rmse_before_ev": float(np.sqrt(np.mean(target ** 2))),
        "rmse_after_ev": float(np.sqrt(np.mean(error ** 2))),
        "r_squared": (None if float(np.sum((target - target.mean()) ** 2)) == 0 else
                      float(1 - np.sum(error ** 2) / np.sum((target - target.mean()) ** 2))),
    }


def dataset_frame_paths(dataset_dir: Path) -> list[Path]:
    """Use prepared splits with guest metadata, falling back to released source files."""
    split_paths = [dataset_dir / f"{split}.extxyz" for split in ("train", "valid", "test")]
    present_splits = [path.is_file() for path in split_paths]
    if any(present_splits):
        if not all(present_splits):
            raise FileNotFoundError(f"Incomplete prepared train/valid/test splits in {dataset_dir}")
        return split_paths
    source_paths = sorted(dataset_dir.glob("*-adsorbates-*.extxyz"))
    if not source_paths:
        raise FileNotFoundError(f"No uMOF adsorption frames found in {dataset_dir}")
    return source_paths


def run_audit(dataset_dir: Path, structures_path: Path, model_config_path: Path,
              dft_manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    from ase import Atoms
    from ase.data import chemical_symbols
    from ase.io import iread, read
    from modules.module_c_mlips.potential_backends.calculators import build_ase_calculator
    from modules.module_c_mlips.umof_profiles import polar_conditioning

    dataset_paths = dataset_frame_paths(dataset_dir)
    inventory = inventory_frames(atoms for path in dataset_paths for atoms in iread(path))
    controls = read(structures_path, index=":")
    if not controls:
        raise ValueError("No fixed control structures supplied")
    dft = json.loads(dft_manifest_path.read_text())
    validate_dft_manifest(dft)
    model_config = json.loads(model_config_path.read_text())
    models = model_config.get("models") if isinstance(model_config, dict) else None
    if not isinstance(models, list) or not models:
        raise ValueError("Model config requires a nonempty models list")
    for index, atoms in enumerate(controls):
        identifier = str(atoms.info.get("audit_id", "")).strip()
        if not identifier or identifier not in dft["controls"]:
            raise ValueError(f"Control frame {index} needs audit_id matching the DFT manifest")
        if not np.isfinite(atoms.positions).all():
            raise ValueError(f"Nonfinite coordinates in control {identifier}")
        if geometry_sha256(atoms) != dft["controls"][identifier]["geometry_sha256"]:
            raise ValueError(f"DFT control geometry checksum differs for {identifier}")

    output_dir.mkdir(parents=True, exist_ok=False)
    rows_by_model: list[dict[str, Any]] = []
    atom_rows_by_model: list[dict[str, Any]] = []
    model_reports = []
    for specification in models:
        required = ("name", "model", "model_type", "head", "dtype", "device")
        if any(key not in specification for key in required):
            raise ValueError("Each model requires name/model/model_type/head/dtype/device")
        if specification["dtype"] not in {"float32", "float64"}:
            raise ValueError(f"Unsupported dtype for {specification['name']}")
        checkpoint = Path(specification["model"]).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")
        spec = {"backend": "mace-torch", "name": specification["name"],
                "model": str(checkpoint), "model_type": specification["model_type"],
                "head": specification["head"], "device": specification["device"],
                "default_dtype": specification["dtype"], "dispersion": False}
        calculator = build_ase_calculator(spec)
        model = calculator.models[0]
        supported = {int(number) for number in model.atomic_numbers.detach().cpu().tolist()}
        symbols = sorted({chemical_symbols[number] for number in supported})
        unsupported = sorted(set(inventory["element_set"]) - set(symbols))
        if unsupported:
            raise ValueError(f"{specification['name']} does not support training elements: {unsupported}")
        digest = sha256_file(checkpoint)
        row_offset = []
        row_controls = []
        for element in inventory["element_set"]:
            reference = dft["isolated_atoms"].get(element)
            if reference is None:
                raise ValueError(f"DFT manifest has no isolated-atom result for {element}")
            geometry = reference["geometry"]
            atom = Atoms(element, positions=[geometry["position_A"]],
                         cell=geometry["cell_A"], pbc=geometry["pbc"])
            atom.info.update(total_charge=0, total_spin=int(reference["spin_multiplicity"]))
            if specification["model_type"] == "PolarMACE":
                polar_conditioning(atom)
            atom.calc = calculator
            prediction = float(atom.get_potential_energy())
            dft_energy = float(reference["energy_ev"])
            atom_row = {"model": specification["name"], "element": element,
                        "charge": 0, "spin_multiplicity": int(reference["spin_multiplicity"]),
                        "geometry": geometry,
                        "pseudopotential": reference["pseudopotential"],
                        "dft_converged": reference["converged"],
                        "dft_input_sha256": reference["input_sha256"],
                        "model_energy_ev": prediction, "dft_energy_ev": dft_energy,
                        "residual_ev": prediction - dft_energy,
                        "model_minus_dft_ev": prediction - dft_energy}
            atom_rows_by_model.append(atom_row)
            row_offset.append(atom_row)
        for atoms in controls:
            identifier = str(atoms.info["audit_id"])
            current = atoms.copy()
            if specification["model_type"] == "PolarMACE":
                polar_conditioning(current)
            current.calc = calculator
            prediction = float(current.get_potential_energy())
            reference = dft["controls"][identifier]
            composition = dict(Counter(current.get_chemical_symbols()))
            row = {"model": specification["name"], "audit_id": identifier,
                   "control_type": str(atoms.info.get("control_type", "unspecified")),
                   "atom_count": len(current), "composition": composition,
                     "geometry": {"symbols": current.get_chemical_symbols(),
                            "positions_A": current.positions.tolist(),
                            "cell_A": current.cell.array.tolist(),
                            "pbc": current.pbc.tolist()},
                   "geometry_sha256": geometry_sha256(current),
                     "charge": int(reference["charge"]),
                     "spin_multiplicity": int(reference["spin_multiplicity"]),
                     "pseudopotentials": dft["protocol"]["pseudopotentials"],
                     "dft_converged": reference["converged"],
                     "dft_input_sha256": reference["input_sha256"],
                   "model_energy_ev": prediction, "dft_energy_ev": float(reference["energy_ev"]),
                   "residual_ev": prediction - float(reference["energy_ev"]),
                   "model_minus_dft_ev": prediction - float(reference["energy_ev"])}
            rows_by_model.append(row)
            row_controls.append(row)
        model_reports.append({
            "specification": specification, "checkpoint_sha256": digest,
            "supported_elements": symbols, "isolated_atom_residuals": row_offset,
            "control_fit": fit_element_offsets(row_controls),
        })

    files = [*dataset_paths, structures_path, model_config_path, dft_manifest_path]
    input_hashes = {str(path): sha256_file(path) for path in files}
    with (output_dir / "control_residuals.csv").open("w", newline="") as handle:
        fields = ["model", "audit_id", "control_type", "atom_count", "model_energy_ev",
                  "dft_energy_ev", "residual_ev", "model_minus_dft_ev"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows_by_model:
            writer.writerow({key: row[key] for key in fields})
    with (output_dir / "isolated_atom_residuals.csv").open("w", newline="") as handle:
        fields = ["model", "element", "charge", "spin_multiplicity", "model_energy_ev",
                  "dft_energy_ev", "residual_ev", "model_minus_dft_ev"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in atom_rows_by_model)
    result = {
        "schema": "umof_energy_reference_audit.v1",
        "scope": "offline inference and comparison only; no training, GCMC, DFT submission, or VASP input generation",
        "dataset_inventory": inventory,
        "models": model_reports,
        "control_residuals": rows_by_model,
        "isolated_atom_residuals": atom_rows_by_model,
        "dft_protocol": dft["protocol"],
        "input_sha256": input_hashes,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "ase": _package_version("ase"),
                        "torch": _package_version("torch"), "mace-torch": _package_version("mace-torch")},
        "interpretation": {
            "e0_mismatch": "supported only when isolated-atom residuals are systematic and control residuals are explained by element-count coefficients",
            "adsorption_or_transfer_problem": "indicated when isolated-atom residuals are small but host/gas/loaded controls retain structured residuals",
            "conditioning_problem": "requires matched comparisons across charge/spin and float32/float64 model specifications",
            "decision": "No category is asserted automatically; inspect atom residuals, fit rank, and control types.",
        },
    }
    (output_dir / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIRECTORY,
                        help="Prepared train/valid/test splits (preferred) or released source frames")
    parser.add_argument("--structures", type=Path, required=True,
                        help="Fixed-geometry host, gas, and loaded controls in extxyz; each frame needs audit_id")
    parser.add_argument("--models", type=Path, required=True, help="JSON with a models array")
    parser.add_argument("--dft-manifest", type=Path, required=True,
                        help="Converged VASP r2SCAN-D4 results and exact-reference provenance")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run_audit(args.dataset_dir, args.structures, args.models, args.dft_manifest, args.output_dir)
    print(f"Audit written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())