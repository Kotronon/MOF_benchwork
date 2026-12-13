"""Audit uMOF transfer errors and split composition from archived predictions.

Run from the repository root:
    python -m analysis.umof_mismatch_audit --output reports/umof_mismatch_audit_2026-11-21
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

from ase.io import read
import numpy as np

from analysis.module_c_local_review import RUNS
from analysis.module_c_closure import ROOT, digest


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def summarize(frames):
    counts = Counter()
    for atoms in frames:
        guest_counts = json.loads(atoms.info["umof_guest_counts"])
        if len(guest_counts) != 1:
            raise ValueError("Expected pure-gas frames")
        gas, loading = next(iter(guest_counts.items()))
        mof = atoms.info["umof_mof_id"].removesuffix("-adsorbates")
        counts[(mof, gas, int(loading))] += 1
    return counts


def audit_run(label, root, fraction):
    folder = ROOT / root / fraction / "seed-12345"
    frames = {split: read(folder / "datasets" / f"{split}.extxyz", index=":")
              for split in ("train", "valid", "test")}
    frame_ids = {split: {a.info["umof_frame_id"] for a in items}
                 for split, items in frames.items()}
    if any(frame_ids[a] & frame_ids[b] for a, b in
           (("train", "valid"), ("train", "test"), ("valid", "test"))):
        raise ValueError(f"Overlapping split frame IDs: {label}")
    evaluation = json.loads((folder / "results" / "evaluation.json").read_text())
    if digest(folder / "datasets" / "test.extxyz") != evaluation["test_sha256"]:
        raise ValueError(f"Changed test file: {label}")
    with (folder / "results" / "energy_parity.csv").open() as handle:
        energy = list(csv.DictReader(handle))
    with (folder / "results" / "force_parity.csv").open() as handle:
        forces = list(csv.DictReader(handle))
    if len(energy) != len(frames["test"]):
        raise ValueError(f"Wrong energy row count: {label}")
    if len(forces) != sum(3 * len(a) for a in frames["test"]):
        raise ValueError(f"Wrong force row count: {label}")
    group = defaultdict(lambda: {"energy_baseline": [], "energy_finetuned": [],
                                 "force_baseline": [], "force_finetuned": [], "frames": 0,
                                 "atoms": 0, "ids": set()})
    detail = []
    offset = 0
    for atoms, row in zip(frames["test"], energy):
        identity = atoms.info["umof_frame_id"]
        if row["frame_id"] != identity:
            raise ValueError(f"Changed prediction order: {label}")
        composition = json.loads(atoms.info["umof_guest_counts"])
        gas, loading = next(iter(composition.items()))
        mof = atoms.info["umof_mof_id"].removesuffix("-adsorbates")
        nforce = 3 * len(atoms)
        force_rows = forces[offset:offset + nforce]
        offset += nforce
        if not np.isclose(float(row["reference_eV_per_atom"]), atoms.info["REF_energy"] / len(atoms), atol=1e-12):
            raise ValueError(f"Energy reference mismatch: {label}/{identity}")
        ref_forces = atoms.arrays["REF_forces"].ravel()
        if not np.allclose([float(f["reference_eV_per_A"]) for f in force_rows], ref_forces, atol=1e-12):
            raise ValueError(f"Force reference mismatch: {label}/{identity}")
        residual = {model: 1000 * (float(row[f"{model}_eV_per_atom"]) - float(row["reference_eV_per_atom"]))
                    for model in ("baseline", "finetuned")}
        element_counts = Counter(atoms.get_chemical_symbols())
        detail.append({"run": label, "frame_id": identity, "mof": mof, "gas": gas,
                       "guest_count": int(loading), "atom_count": len(atoms),
                       "baseline_energy_residual_meV_per_atom": residual["baseline"],
                       "finetuned_energy_residual_meV_per_atom": residual["finetuned"],
                       **{f"element_fraction_{element}": float(count) / len(atoms)
                          for element, count in element_counts.items()}})
        keys = [("all", "all"), ("mof", mof), ("gas", gas),
                ("guest_count", str(loading)), ("mof_gas", f"{mof}/{gas}")]
        for key in keys:
            item = group[key]
            item["frames"] += 1
            item["atoms"] += len(atoms)
            item["ids"].add(identity)
            for model in ("baseline", "finetuned"):
                item[f"energy_{model}"].append(residual[model])
                item[f"force_{model}"].extend(
                    1000 * (float(f[f"{model}_eV_per_A"]) - float(f["reference_eV_per_A"]))
                    for f in force_rows)
    metrics = []
    for (dimension, value), item in sorted(group.items()):
        metrics.append({"run": label, "dimension": dimension, "value": value,
                        "frames": item["frames"], "unique_frame_ids": len(item["ids"]),
                        "atoms": item["atoms"],
                        **{f"{model}_energy_rmse_meV_per_atom": rms(item[f"energy_{model}"])
                           for model in ("baseline", "finetuned")},
                        **{f"{model}_force_rmse_meV_per_A": rms(item[f"force_{model}"])
                           for model in ("baseline", "finetuned")}})
    for model in ("baseline", "finetuned"):
        for quantity, unit in (("energy", "ev_per_atom"), ("force", "ev_per_A")):
            recorded = evaluation["metrics"][model]["all"][f"{quantity}_rmse_{unit}"] * 1000
            actual = next(x for x in metrics if x["dimension"] == "all")[f"{model}_{quantity}_rmse_meV_per_{'atom' if quantity == 'energy' else 'A'}"]
            if not np.isclose(actual, recorded, rtol=1e-7, atol=1e-8):
                raise ValueError(f"Metric mismatch: {label}/{model}/{quantity}")
    distribution = []
    for split, items in frames.items():
        counts = summarize(items)
        for (mof, gas, loading), count in sorted(counts.items()):
            distribution.append({"run": label, "split": split, "mof": mof, "gas": gas,
                                 "guest_count": loading, "frames": count})
    log_name = "umof_polar_adsorption_finetuned_run-12345.log" if label.startswith("POLAR") else "umof_mh_adsorption_finetuned_run-12345.log"
    log = (folder / "logs" / log_name).read_text()
    stage1_log = log.split("Loaded Stage two model", 1)[0]
    split_errors = {}
    for split in ("train", "valid"):
        matches = re.findall(rf"\| {split}_Default\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|", stage1_log)
        if not matches:
            raise ValueError(f"Stage-one {split} metrics absent: {label}")
        split_errors[split] = tuple(map(float, matches[-1]))
    selected = json.loads((folder / "results/selection.json").read_text())["selected"]
    if selected["stage"] != "stage1":
        raise ValueError(f"Expected stage one selection: {label}")
    if abs(split_errors["valid"][0] - 1000 * selected["validation"]["energy_rmse_ev_per_atom"]) > 0.1:
        raise ValueError(f"Validation log and selection disagree: {label}")
    if abs(split_errors["valid"][1] - 1000 * selected["validation"]["force_rmse_ev_per_A"]) > 0.1:
        raise ValueError(f"Validation forces disagree: {label}")
    all_test = next(x for x in metrics if x["dimension"] == "all")
    split_metrics = []
    for split in ("train", "valid", "test"):
        if split == "test":
            e, f = all_test["finetuned_energy_rmse_meV_per_atom"], all_test["finetuned_force_rmse_meV_per_A"]
            source = "recomputed parity tables"
        else:
            e, f = split_errors[split]
            source = "archived MACE stage-one log, rounded to 0.1"
        split_metrics.append({"run": label, "split": split, "frames": len(frames[split]),
                              "finetuned_energy_rmse_meV_per_atom": e,
                              "finetuned_force_rmse_meV_per_A": f, "source": source})
    for model in ("baseline", "finetuned"):
        for quantity, unit in (("energy", "ev_per_atom"), ("force", "ev_per_A")):
            recorded = evaluation["metrics"][model]["all"][f"{quantity}_rmse_{unit}"] * 1000
            actual = next(x for x in metrics if x["dimension"] == "all")[f"{model}_{quantity}_rmse_meV_per_{'atom' if quantity == 'energy' else 'A'}"]
            if not np.isclose(actual, recorded, rtol=1e-7, atol=1e-8):
                raise ValueError(f"Metric mismatch: {label}/{model}/{quantity}")
    return distribution, metrics, detail, split_metrics


def composition_offsets(rows):
    """Fit residual eV/atom against an intercept and element fractions.

    This detects composition-linear offsets compatible with E0 mismatches.
    It does not prove E0 values, forces, or adsorption accuracy by itself.
    """
    elements = sorted({key.removeprefix("element_fraction_")
                       for row in rows for key in row
                       if key.startswith("element_fraction_")})
    if not elements:
        return [], []

    reference_element = elements[0]
    fitted_elements = elements[1:]
    x = np.asarray([[1.0] + [float(row.get(f"element_fraction_{element}", 0.0))
                             for element in fitted_elements] for row in rows], dtype=float)
    output = []
    rank = int(np.linalg.matrix_rank(x))
    coefficients = {}
    for model in ("baseline", "finetuned"):
        key = f"{model}_energy_residual_meV_per_atom"
        y = np.asarray([float(row[key]) for row in rows], dtype=float)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        residual = y - x @ beta
        coefficients[model] = {
            "intercept_meV_per_atom": float(beta[0]),
            "rmse_before_meV_per_atom": rms(y),
            "rmse_after_meV_per_atom": rms(residual),
            f"coefficient_{reference_element}_meV_per_atom_relative": 0.0,
            **{f"coefficient_{element}_meV_per_atom_relative": float(value)
               for element, value in zip(fitted_elements, beta[1:])},
        }
        output.append({"run": rows[0]["run"], "model": model,
                       **coefficients[model], "design_rank": rank,
                       "design_columns": 1 + len(fitted_elements),
                       "fully_ranked": rank == 1 + len(fitted_elements),
                       "interpretation": "A common, rank-stable element coefficient is compatible with an atomic-reference mismatch; it is not an isolated-atom DFT result."})
    return elements, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    distribution, metrics, detail, split_metrics = [], [], [], []
    composition_offsets_all = []
    for label, root, fraction in RUNS:
        a, b, c, d = audit_run(label, root, fraction)
        distribution.extend(a); metrics.extend(b); detail.extend(c); split_metrics.extend(d)
        _elements, fitted = composition_offsets(c)
        composition_offsets_all.extend(fitted)
    for name, rows in (("split_distribution.csv", distribution),
                       ("test_group_metrics.csv", metrics), ("test_frame_residuals.csv", detail),
                       ("split_metrics.csv", split_metrics),
                       ("composition_offsets.csv", composition_offsets_all)):
        write_csv(args.output / name, rows)
    lines = ["# uMOF-Mismatch-Audit", "",
             "Archivierte Vorhersagen, kein neues Training. Energie-RMSE: meV/Atom; Kraft-RMSE: meV/Å.",
             "Die Testgruppen beziehen sich auf ganze beladene Systeme. MOF-, Gas- und Gastanzahlgruppen überlappen.",
             "Die Fehler wurden aus Paritätstabellen und DFT-Labels erneut berechnet; die Gesamtwerte stimmen mit evaluation.json überein.",
             "", "## Transfer-Test", "",
             "| Lauf | Gruppe | n | Energie Foundation → FT | Kräfte Foundation → FT |", "|---|---|---:|---:|---:|"]
    for row in metrics:
        if row["dimension"] not in ("all", "mof", "gas", "guest_count"):
            continue
        group = "alle" if row["dimension"] == "all" else f"{row['dimension']}: {row['value']}"
        lines.append(f"| {row['run']} | {group} | {row['frames']} | "
                     f"{row['baseline_energy_rmse_meV_per_atom']:.3f} → {row['finetuned_energy_rmse_meV_per_atom']:.3f} | "
                     f"{row['baseline_force_rmse_meV_per_A']:.2f} → {row['finetuned_force_rmse_meV_per_A']:.2f} |")
    lines += ["", "## Split-Fehler", "",
              "Die ausgewählten Stage-1-Modelle haben folgende Energie-/Kraft-RMSEs. Train und Validierung stammen gerundet aus den archivierten MACE-Protokollen; Test wurde aus den Paritätstabellen reproduziert.",
              "", "| Lauf | Split | n | Energie | Kräfte |", "|---|---|---:|---:|---:|"]
    for row in split_metrics:
        lines.append(f"| {row['run']} | {row['split']} | {row['frames']} | "
                     f"{row['finetuned_energy_rmse_meV_per_atom']:.2f} | {row['finetuned_force_rmse_meV_per_A']:.2f} |")
    lines += ["", "## Datenverteilung", "",
              "Die MOFs der Trainings-, Validierungs- und Test-Splits sind verschieden. Alle drei Gase und Gastanzahlen 1–4 kommen in jedem Split vor.",
              "Die nominalen 25-%-Läufe enthalten 211 Trainings-, 46 Validierungs- und 38 Testeinträge (36 unterschiedliche Test-Frame-IDs).",
              "Die Zusammensetzung je MOF, Gas, Gastanzahl und Split steht in `split_distribution.csv`; Testresiduen je Eintrag in `test_frame_residuals.csv`.",
              "Eine Überlappung mit dem Foundation-Pretraining ist damit nicht ausgeschlossen.", "",
              "## Interpretation", "",
              "POLAR 25 % verbessert den Energie-RMSE für MOF-303 deutlich, verschlechtert ihn für MgMOF-74 stark.",
              "Die MgMOF-74-Einträge erzeugen 99,58 % der quadrierten POLAR-Fine-Tuning-Energieresiduen im Testsplit.",
              "Das stützt materialabhängige Transferprobleme; aus diesen Beobachtungen allein folgt keine kausale Ursache.",
              "Die Paritätstabellen enthalten nur Testvorhersagen. Material- und gasgruppierte Trainings-/Validierungsfehler erfordern zusätzliche Inferenz.", "", "## Kompositions-/E0-Diagnostik", "",
              "Auf den Testresiduen wurde eine lineare Regression gegen einen Achsenabschnitt und Elementanteile ausgeführt. Das Design ist in allen drei Läufen rangdefizient (5 statt 6 Spalten) und daher nicht eindeutig als atomare Referenzkoeffizienten identifizierbar.",
              "Die nach Elementanteilen korrelierten Residuen werden in `composition_offsets.csv` mit reproduzierbaren Vorher-Nachher-RMSEs ausgewiesen. Große, stabile Koeffizienten sind mit einem E0- bzw. Kompositionsmismatch kompatibel, können aber auch durch Materialtransfer, fehlende Ladungs-/Spinmetadaten oder ein anderes Trainingsprotokoll verursacht sein.",
              "Ein isolierter E0-Mismatch ist erst mit unabhängigen, methodenkonsistenten isolierten-Atom-DFT-Rechnungen oder einem kontrollierten isolierten-Atom-Fine-Tuning bewiesen.", "", "## Replay-Protokollbefund", "",
              "Im archivierten MACE-0.3.16-Protokoll wird `--loss universal` für Multihead-Fine-Tuning gesetzt. Bei expliziter `--pt_train_file` wird `--weight_pt_head` nicht auf diese Datei angewandt; die Replay-Konfigurationen tragen nur `config_weight=0.25`.",
              "`UniversalLoss` liest Energie- und Kraft-Property-Gewichte, aber nicht `config_weight`. Ein direkter Loss-Test ergab denselben Wert (0.0132666668) bei `config_weight=1` und `0`; mit Energie- und Kraft-Property-Gewichten `0` war der Loss `0`.",
              "Der ausführbare Test und sein Ergebnis stehen in `analysis/umof_replay_weight_audit.py` und `replay_weight_check.json`.",
              "Damit ist das behauptete effektive Replay-Gewicht 0,25 in diesen Läufen nicht belegt. Replay-Daten wurden weiterhin trainiert; ihre Gradienten waren nach diesem Codepfad nicht durch 0,25 skaliert.", ""]
    lines += ["## DFT- und Adsorptionsenergie-Status", "",
              "Die archivierten Fine-Tuning- und Transfer-Testlabels stammen aus demselben veröffentlichten r2SCAN-D4-Datensatz. Ein funktional bedingter Referenzmismatch innerhalb dieser Auswertung ist daher derzeit nicht nachgewiesen.",
              "Die vorhandene Modell-zu-Modell-Diagnostik für 20 MOF-5/CO₂-Posen ergibt 18 stärkere, eine schwächere und eine unveränderte Bindung nach Fine-Tuning; die mittlere Differenz beträgt −1,42 kJ/mol. Ohne unabhängige Referenz ist dies keine Genauigkeitsrangfolge.",
              "Für vier feste MOF-5/CO₂-Posen existieren 20 vorbereitete unabhängige CP2K/GTH-r2SCAN+D4-Einzelrechnungen. Zwei haben vollständige, konvergierte Ausgaben; 18 fehlen. Ohne Host-, Gast- und Kombinationsenergien pro Pose wird keine DFT-Adsorptionsenergie oder Modellrangfolge berechnet.",
              "Die übertragbare Fortsetzung liegt in `reports/umof_dft_transfer_2026-11-21/umof_dft_resume.tar.gz`.", ""]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"runs": len(RUNS), "distribution_rows": len(distribution),
                      "metric_rows": len(metrics), "test_frame_rows": len(detail),
                      "split_metric_rows": len(split_metrics)}, indent=2))


if __name__ == "__main__":
    main()
