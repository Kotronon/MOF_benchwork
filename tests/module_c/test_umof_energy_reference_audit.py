"""Tests for the offline uMOF energy-reference audit helpers."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.umof_energy_reference_audit import (
    dataset_frame_paths,
    fit_element_offsets,
    inventory_frames,
    validate_dft_manifest,
)


class Frame:
    def __init__(self, symbols, info):
        self.symbols = symbols
        self.info = info

    def get_chemical_symbols(self):
        return self.symbols


class EnergyReferenceAuditTests(unittest.TestCase):
    def test_dataset_paths_prefer_prepared_splits(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("train.extxyz", "valid.extxyz", "test.extxyz"):
                (root / name).touch()
            (root / "MOF-adsorbates-train.extxyz").touch()

            self.assertEqual(
                dataset_frame_paths(root),
                [root / "train.extxyz", root / "valid.extxyz", root / "test.extxyz"],
            )

    def test_dataset_paths_fall_back_to_released_frames(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "MOF-adsorbates-train.extxyz"
            source.touch()

            self.assertEqual(dataset_frame_paths(root), [source])

    def test_inventory_separates_framework_and_gas_elements(self):
        atoms = Frame(["Zn", "O", "C", "H", "H", "H", "H"],
                      {"umof_guest_counts": '{"CH4": 1}'})

        result = inventory_frames([atoms])
        rows = {row["element"]: row for row in result["elements"]}

        self.assertEqual(result["element_set"], ["C", "H", "O", "Zn"])
        self.assertEqual(rows["C"]["roles"], ["gas"])
        self.assertEqual(rows["H"]["roles"], ["gas"])
        self.assertEqual(rows["O"]["roles"], ["framework"])
        self.assertEqual(rows["Zn"]["roles"], ["framework"])

    def test_missing_guest_metadata_is_not_counted_as_framework(self):
        result = inventory_frames([Frame(["C", "O"], {})])
        carbon = result["elements"][0]

        self.assertEqual(carbon["element"], "C")
        self.assertEqual(carbon["framework_occurrences"], 0)
        self.assertEqual(carbon["unclassified_occurrences"], 1)

    def test_fit_recovers_element_linear_energy_offsets(self):
        records = [
            {"composition": {"C": 1}, "residual_ev": 2.0},
            {"composition": {"O": 1}, "residual_ev": 3.0},
            {"composition": {"C": 1, "O": 1}, "residual_ev": 4.0},
        ]

        result = fit_element_offsets(records)

        self.assertEqual(result["status"], "fit")
        self.assertAlmostEqual(result["intercept_ev"], 1.0)
        self.assertAlmostEqual(result["element_coefficients_ev_per_atom"]["C"], 1.0)
        self.assertAlmostEqual(result["element_coefficients_ev_per_atom"]["O"], 2.0)
        self.assertAlmostEqual(result["rmse_after_ev"], 0.0)

    def test_dft_manifest_requires_confirmed_reference_and_convergence(self):
        digest = "a" * 64
        manifest = {
            "protocol": {
                "functional": "r2SCAN", "dispersion": "D4", "d4_version": "3.x",
                "d4_settings": {"reference_functional": "r2SCAN"}, "vasp_version": "6.x",
                "incar_sha256": digest, "kpoints_sha256": digest,
                "pseudopotentials": {"C": {"label": "C", "sha256": digest}},
                "reference_source": "published uMOF settings",
                "reference_source_sha256": digest, "protocol_match_confirmed": True,
            },
            "isolated_atoms": {
                "C": {"energy_ev": -1.0, "charge": 0, "spin_multiplicity": 3,
                      "geometry": {"cell_A": [30, 30, 30], "position_A": [15, 15, 15],
                                   "pbc": [True, True, True]}, "pseudopotential": "C",
                      "input_sha256": digest, "converged": True},
            },
            "controls": {
                "host": {"energy_ev": -10.0, "charge": 0, "spin_multiplicity": 1,
                         "geometry_sha256": digest, "input_sha256": digest, "converged": True},
            },
        }
        validate_dft_manifest(manifest)

        manifest["protocol"]["protocol_match_confirmed"] = False
        with self.assertRaisesRegex(ValueError, "not been explicitly confirmed"):
            validate_dft_manifest(manifest)

        manifest["protocol"]["protocol_match_confirmed"] = True
        manifest["controls"]["host"]["converged"] = False
        with self.assertRaisesRegex(ValueError, "unconverged"):
            validate_dft_manifest(manifest)


if __name__ == "__main__":
    unittest.main()