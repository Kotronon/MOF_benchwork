"""Verify which replay weights reach MACE 0.3.16 UniversalLoss."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from collections import Counter

from ase.io import read
import torch
from mace.modules.loss import UniversalLoss


class Reference:
    def __getitem__(self, key):
        return getattr(self, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    datasets = {
        "MH": Path("outputs/module_C_umof_finetuning_matrix_v2/assets/replay-12345/train.extxyz"),
        "POLAR": Path("outputs/umof_polar_24h_float32/assets/replay-12345/train.extxyz")}
    weights = {}
    for name, dataset in datasets.items():
        frames = read(dataset, index=":")
        counts = Counter((float(atoms.info.get("config_weight", 1.0)),
                          float(atoms.info.get("config_energy_weight", 1.0)),
                          float(atoms.info.get("config_forces_weight", 1.0))) for atoms in frames)
        weights[name] = {"frames": len(frames), "weight_combinations": [
            {"config_weight": a, "energy_property_weight": b, "forces_property_weight": c,
             "count": count} for (a, b, c), count in counts.items()]}
    ref = Reference()
    ref.ptr = torch.tensor([0, 1]); ref.energy = torch.tensor([1.])
    ref.forces = torch.tensor([[1., 0., 0.]])
    ref.stress = torch.zeros((1, 3, 3))
    ref.energy_weight = torch.tensor([1.]); ref.forces_weight = torch.tensor([1.])
    ref.stress_weight = torch.tensor([0.])
    pred = {"energy": torch.tensor([0.]), "forces": torch.zeros((1, 3)),
            "stress": torch.zeros((1, 3, 3))}
    loss = UniversalLoss()
    ref.weight = torch.tensor([1.]); one = float(loss(ref=ref, pred=pred))
    ref.weight = torch.tensor([0.]); zero_config = float(loss(ref=ref, pred=pred))
    ref.energy_weight = torch.tensor([0.]); ref.forces_weight = torch.tensor([0.])
    zero_properties = float(loss(ref=ref, pred=pred))
    result = {"mace_version": importlib.metadata.version("mace-torch"),
              "archived_replay_weights": weights,
              "loss_with_config_weight_1": one,
              "loss_with_config_weight_0": zero_config,
              "loss_with_property_weights_0": zero_properties,
              "config_weight_inactive_for_universal_loss": one == zero_config and zero_properties == 0.0}
    if not result["config_weight_inactive_for_universal_loss"]:
        raise AssertionError("Unexpected MACE loss weighting behavior")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
