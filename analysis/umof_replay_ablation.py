"""Matched short uMOF-MH replay-gradient ablation on the archived 25% split.

The two arms keep the same multihead architecture, data order and seed. Only
the replay-head loss weight differs. This is an early-training diagnostic, not
a replacement for the selected 50-epoch production checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from ase.io import read, write
import numpy as np

from analysis.module_c_closure import ROOT, digest
from modules.module_c_mlips.umof_workflow import predict, reference_arrays, atomic_json


SOURCE = ROOT / "outputs/module_C_umof_finetuning_matrix_v2"
RUN = SOURCE / "025pct/seed-12345"
NAME = "umof_mh_adsorption_finetuned"


def prepare(output, replay_count):
    output.mkdir(parents=True, exist_ok=True)
    replay = read(SOURCE / "assets/replay-12345/train.extxyz", index=f":{replay_count}")
    if len(replay) != replay_count:
        raise ValueError("Replay subset is shorter than requested")
    replay_paths = {}
    for weight in (0.0, 1.0):
        path = output / f"replay_first_{replay_count}_weight_{weight:g}.extxyz"
        if not path.exists():
            weighted = [atoms.copy() for atoms in replay]
            if weight == 0.0:
                for atoms in weighted:
                    atoms.info["config_energy_weight"] = 0.0
                    atoms.info["config_forces_weight"] = 0.0
            write(path, weighted, format="extxyz")
        replay_paths[weight] = path
    settings = {"source_train_sha256": digest(RUN / "datasets/train.extxyz"),
                "source_valid_sha256": digest(RUN / "datasets/valid.extxyz"),
                "source_test_sha256": digest(RUN / "datasets/test.extxyz"),
                "foundation_sha256": digest(SOURCE / "assets/uMOF-MH.model"),
                "replay_sha256": {str(weight): digest(path) for weight, path in replay_paths.items()},
                "replay_count": replay_count,
                "seed": 12345, "epochs": 1, "effective_replay_property_weights": [0.0, 1.0],
                "scope": "Same multihead model and replay batches; zero energy/force property weights remove replay gradient. The archived --weight_pt_head 0.25 and config_weight 0.25 do not weight the UniversalLoss used with explicit replay data."}
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Ablation settings changed")
    atomic_json(manifest, settings)
    return settings, replay_paths


def command(output, replay_path, weight):
    arm = output / f"weight_{weight:g}"
    original = json.loads((RUN / "training_command.json").read_text())["command"]
    args = original[3:]
    substitutions = {"--train_file": RUN / "datasets/train.extxyz",
                     "--valid_file": RUN / "datasets/valid.extxyz",
                     "--foundation_model": SOURCE / "assets/uMOF-MH.model",
                     "--pt_train_file": replay_path,
                     "--pt_valid_file": SOURCE / "assets/replay-12345/valid.extxyz",
                     "--model_dir": arm / "models", "--checkpoints_dir": arm / "checkpoints",
                     "--results_dir": arm / "results", "--log_dir": arm / "logs",
                     "--weight_pt_head": 0.25, "--num_samples_pt": len(read(replay_path, index=":")),
                     "--max_num_epochs": 1}
    for flag, value in substitutions.items():
        args[args.index(flag) + 1] = str(value)
    # The archived run's stage-two SWA starts at epoch 40 and cannot affect epoch zero.
    args.remove("--swa")
    args.remove("--save_all_checkpoints")
    args.remove("--restart_latest")
    start = [sys.executable, "-m", "modules.module_c_mlips.umof_mace_train"]
    return start + args


def train(output, replay_path, weight):
    arm = output / f"weight_{weight:g}"
    model = arm / "models" / f"{NAME}.model"
    if model.exists():
        return model
    arm.mkdir(parents=True, exist_ok=True)
    cmd = command(output, replay_path, weight)
    atomic_json(arm / "command.json", cmd)
    env = os.environ.copy()
    env.update(UMOF_TRAINING_IDENTITY=hashlib.sha256(json.dumps(cmd).encode()).hexdigest(),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               MPLCONFIGDIR=str(output / "matplotlib"))
    with (arm / "training.log").open("w") as handle:
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode or not model.exists():
        raise RuntimeError(f"Training failed for weight {weight}; inspect {arm / 'training.log'}")
    return model


def assess(output):
    frames = read(RUN / "datasets/test.extxyz", index=":")
    ref_e, ref_f, sizes = reference_arrays(frames)
    rows = []
    for weight in (0.0, 1.0):
        model = output / f"weight_{weight:g}/models/{NAME}.model"
        if not model.exists():
            continue
        energies, forces = predict(RUN / "datasets/test.extxyz", model, "Default",
                                   output / "prediction_cache", device="cpu", model="mh", dtype="float64")
        rows.append({"effective_replay_property_weight": weight, "epochs": 1,
                     "model_sha256": digest(model),
                     "energy_rmse_meV_per_atom": float(1000 * np.sqrt(np.mean(((energies-ref_e)/sizes)**2))),
                     "force_rmse_meV_per_A": float(1000 * np.sqrt(np.mean((forces-ref_f)**2)))})
    if rows:
        with (output / "test_metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "assess"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/umof_replay_ablation_v3_2026-11-21")
    parser.add_argument("--replay-count", type=int, default=200)
    args = parser.parse_args()
    if args.replay_count < 1 or args.replay_count > 1000:
        parser.error("replay-count must be between 1 and 1000")
    output = args.output.resolve()
    settings, replay_paths = prepare(output, args.replay_count)
    if args.action == "prepare":
        print(json.dumps(settings, indent=2)); return
    if args.action == "run":
        for weight in (0.0, 1.0):
            print(f"Training effective replay property weight {weight:g}", flush=True)
            train(output, replay_paths[weight], weight)
    print(json.dumps(assess(output), indent=2))


if __name__ == "__main__":
    main()
