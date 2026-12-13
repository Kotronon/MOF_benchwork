#!/usr/bin/env python3
"""Prepare one-seed MIL-53/CO2 phase screens without starting cluster jobs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from modules.module_d.mil53 import nonempty, prepare_mil53, source_sections  # noqa: E402
from run_module_d_mil53_flames_umof import peng_robinson_phi  # noqa: E402


CONFIG_DIR = ROOT / "input_json_files/module_d_mil53_phase_screen"
ASSET_DIR = ROOT / "data/module_d/mil53_phase_screen"
NP_PATH = ASSET_DIR / "np_validated.data"
KNOWN_CP_FILES = (
    ASSET_DIR / "np_candidate_ccdc1004911.data",
    ASSET_DIR / "np_candidate_ccdc1004911_oh_probe.data",
)
LP_PATH = ROOT / "data/module_d/mil53_co2_pilot/dry.data"
SMALL_LP_PATH = ASSET_DIR / "lp_1x2x1.data"
CLASSICAL_BASE = ROOT / "input_json_files/benchmark_module_d_mil53_co2_isotherm.json"
FLAMES_BASE = ROOT / "input_json_files/benchmark_module_d_mil53_co2_flames_umof_hybrid.json"


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def write_once(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Existing preparation differs: {path}")
        return
    path.write_text(content, encoding="utf-8")


def json_once(path: Path, value: dict) -> None:
    write_once(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def data_volume(text: str) -> float:
    lengths = []
    for axis in "xyz":
        match = re.search(rf"(?m)^\s*(\S+)\s+(\S+)\s+{axis}lo\s+{axis}hi\s*$", text)
        if match is None:
            raise ValueError(f"Missing {axis} bounds in LAMMPS data")
        lengths.append(float(match.group(2)) - float(match.group(1)))
    return lengths[0] * lengths[1] * lengths[2]


def validate_np(path: Path) -> float:
    """Check topology and coarse volume only; this cannot establish NP identity."""
    source = LP_PATH.read_text(encoding="utf-8")
    target = path.read_text(encoding="utf-8")
    source_sections_map = source_sections(source)
    target_sections_map = source_sections(target)
    for section in ("Masses", "Bond Coeffs", "Angle Coeffs", "Dihedral Coeffs",
                    "Improper Coeffs", "Bonds", "Angles", "Dihedrals", "Impropers"):
        source_records = {row[0]: row[1:] for row in nonempty(source_sections_map[section])}
        target_records = {row[0]: row[1:] for row in nonempty(target_sections_map.get(section, []))}
        if source_records != target_records:
            raise ValueError(f"NP candidate differs in {section}; atom IDs and force field must stay identical")
    source_atoms = nonempty(source_sections_map["Atoms"])
    target_atoms = nonempty(target_sections_map.get("Atoms", []))
    if len(source_atoms) != 1216 or len(target_atoms) != 1216:
        raise ValueError("NP candidate must contain exactly 1216 host atoms")
    source_identity = {row[0]: (row[1], row[2], float(row[3])) for row in source_atoms}
    target_identity = {row[0]: (row[1], row[2], float(row[3])) for row in target_atoms}
    if (source_identity.keys() != target_identity.keys() or any(
        source_identity[key][:2] != target_identity[key][:2]
        or abs(source_identity[key][2] - target_identity[key][2]) > 1e-6
        for key in source_identity
    )):
        raise ValueError("NP atom IDs, molecule IDs, types or charges differ from the source topology")
    ratio = data_volume(target) / data_volume(source)
    if not 0.50 <= ratio <= 0.80:
        raise ValueError(f"NP candidate volume ratio {ratio:.3f} lies outside the exploratory 0.50–0.80 gate")
    return ratio


def make_small_cell() -> None:
    if SMALL_LP_PATH.exists():
        return
    with TemporaryDirectory() as temp:
        generated = Path(temp) / "generated"
        prepare_mil53(generated, "1x2x1")
        SMALL_LP_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(generated / "dry.data", SMALL_LP_PATH)


def make_classical(phase: str, initial_structure: Path) -> dict:
    config = deepcopy(json.loads(CLASSICAL_BASE.read_text(encoding="utf-8")))
    config["conditions"] = {"temperature_K": 298.0, "pressures_bar": [5.0, 7.0]}
    config["simulation"]["seeds"] = [12345]
    config["output"]["run_id"] = f"classical_phase_{phase}_5_7bar_seed12345_v1"
    flexibility = config["benchmark"]["flexibility"]
    flexibility["assets"]["initial_structure"] = relative(initial_structure)
    flexibility["sr_cycles"] = 800
    flexibility["discard_cycles"] = 200
    flexibility["reservoir"]["fugacities_bar"] = [
        p * peng_robinson_phi(p * 100_000.0, 298.0, eos()) for p in (5.0, 7.0)
    ]
    flexibility["reservoir"]["source"] = (
        "Pure CO2 Peng-Robinson vapor root at 298 K, using the same EOS parameters as the FLAMES phase screen."
    )
    return config


def eos() -> dict:
    return json.loads(FLAMES_BASE.read_text(encoding="utf-8"))["system"]["adsorbate"]["eos"]


def make_flames(phase: str, initial_structure: Path) -> dict:
    config = deepcopy(json.loads(FLAMES_BASE.read_text(encoding="utf-8")))
    config["system"]["framework"]["path"] = relative(initial_structure)
    config["system"]["framework"]["expected_atoms"] = 1216
    config["conditions"]["reservoir_pressures_bar"] = [5.0, 7.0]
    config["pilot"]["seeds"] = [12345]
    config["pilot"]["hybrid_blocks"] = 10
    config["execution"]["output_directory"] = f"outputs/module_D_mil53_co2/flames_mh_phase_{phase}_5_7bar_seed12345_v1"
    config["description"] = "One-seed phase tendency screen; convergence and quantitative accuracy remain open."
    return config


def make_polar_probe() -> dict:
    config = make_flames("lp_smallcell_probe", SMALL_LP_PATH)
    config["system"]["framework"]["expected_atoms"] = 152
    config["models"] = [{
        "name": "uMOF-POLAR", "profile": "polar",
        "checkpoint": "external/umof_models/uMOF-POLAR.model",
        "head": "r2scan+d4", "dtype": "float32",
    }]
    config["conditions"]["reservoir_pressures_bar"] = [5.0]
    config["pilot"].update(gcmc_steps_per_block=100, hybrid_blocks=1,
                           final_gcmc_steps=100, md_steps_per_block=20,
                           md_output_interval=20, md_movie_interval=20,
                           gcmc_save_frequency=50)
    config["execution"]["output_directory"] = "outputs/module_D_mil53_co2/flames_polar_lp_152atom_memory_probe_v1"
    config["description"] = "Memory probe only: 152-atom published 1x2x1 LP cell; no adsorption inference."
    return config


def make_polar_screen() -> dict:
    config = make_polar_probe()
    config["conditions"]["reservoir_pressures_bar"] = [5.0, 7.0]
    config["pilot"].update(gcmc_steps_per_block=1000, hybrid_blocks=10,
                           final_gcmc_steps=1000, md_steps_per_block=500,
                           md_output_interval=500, md_movie_interval=500,
                           gcmc_save_frequency=500)
    config["execution"]["output_directory"] = "outputs/module_D_mil53_co2/flames_polar_lp_152atom_5_7bar_seed12345_v1"
    config["description"] = "One-seed small-cell POLAR LP tendency screen after the memory probe; finite-size sensitive."
    return config


def make_mh_smallcell_screen() -> dict:
    config = make_flames("lp_smallcell", SMALL_LP_PATH)
    config["system"]["framework"]["expected_atoms"] = 152
    config["execution"]["output_directory"] = "outputs/module_D_mil53_co2/flames_mh_lp_152atom_5_7bar_seed12345_v1"
    config["description"] = "Same small LP cell and protocol as POLAR for a controlled model comparison."
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-np", type=Path, help="Validate and copy an independently prepared 1216-atom dry NP LAMMPS data file")
    args = parser.parse_args()
    if args.install_np is not None:
        candidate = args.install_np.read_bytes()
        if any(path.is_file() and candidate == path.read_bytes() for path in KNOWN_CP_FILES):
            parser.error("CCDC 1004911 is pressure-induced CP, not validated CO2-loaded NP")
        ratio = validate_np(args.install_np)
        NP_PATH.parent.mkdir(parents=True, exist_ok=True)
        if NP_PATH.exists() and NP_PATH.read_bytes() != args.install_np.read_bytes():
            raise FileExistsError(f"Existing NP input differs: {NP_PATH}")
        if not NP_PATH.exists():
            shutil.copyfile(args.install_np, NP_PATH)
        print(f"NP topology and volume gate passed: Vnp/Vlp={ratio:.3f}")

    make_small_cell()
    for phase, initial_structure in (("lp", LP_PATH), ("np", NP_PATH)):
        json_once(CONFIG_DIR / f"classical_{phase}.json", make_classical(phase, initial_structure))
        json_once(CONFIG_DIR / f"flames_mh_{phase}.json", make_flames(phase, initial_structure))
    json_once(CONFIG_DIR / "flames_polar_lp_memory_probe.json", make_polar_probe())
    json_once(CONFIG_DIR / "flames_polar_lp.json", make_polar_screen())
    json_once(CONFIG_DIR / "flames_mh_lp_smallcell.json", make_mh_smallcell_screen())
    if NP_PATH.exists():
        validate_np(NP_PATH)
    else:
        print(f"NP phase remains gated until a validated Al-MIL-53 structure is installed: {NP_PATH}")
    print(f"Prepared phase-screen inputs in {CONFIG_DIR}")


if __name__ == "__main__":
    main()
