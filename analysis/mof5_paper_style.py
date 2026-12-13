"""Evaluate MOF-5 AL data efficiency on the frozen shared holdouts.

This is a paper-inspired, retrospective diagnostic. It does not reproduce the
Cu-BTC paper's PAC rule or use its complete GCMC reference grid.
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from modules import module_b_campaign as campaign
from modules import module_b_comparison as comparison


THRESHOLDS = (0.02, 0.10, 0.20)
COMPONENTS = ("CO2", "N2")
DENOMINATOR_FLOOR = 0.001  # Same molecules/cell floor as validation_metrics.


def evaluate(root: Path) -> tuple[list[dict], dict]:
    manifest = comparison.read(root / "comparison.json")
    report = comparison.read(root / "report/comparison_report.json")
    source = comparison.checked_source(manifest)
    states = {"al": source, "random": comparison.read(manifest["random"])}
    labels = comparison.read(manifest["holdouts"])["holdout_results"]
    if comparison.signature(labels) != report["test_set_sha256"]:
        raise ValueError("Shared holdout labels changed since comparison report generation.")

    rows = []
    for match in report["matched_budgets"]:
        if match["phase"] != "adaptive_comparison":
            continue
        budget = match["training_points"]
        for strategy in ("al", "random"):
            key = match["strategies"][strategy]["checkpoint_sha256"]
            checkpoint = comparison.read(root / "checkpoints" / strategy / f"{key}.json")
            state = deepcopy(states[strategy])
            state.update(results=checkpoint["results"], history=checkpoint["history"])
            predictions = campaign.predict(state, labels)["components"]
            for subset, selected in (
                ("all", list(range(len(labels)))),
                ("precision_met", [i for i, label in enumerate(labels) if label["precision_met"]]),
            ):
                for threshold in THRESHOLDS:
                    hits = {}
                    for component in COMPONENTS:
                        count = sum(
                            abs(predictions[component][i]["value"] - labels[i]["components"][component]["mean_molecules"])
                            / (abs(labels[i]["components"][component]["mean_molecules"]) + DENOMINATOR_FLOOR)
                            <= threshold
                            for i in selected
                        )
                        hits[component] = count
                        rows.append(dict(strategy=strategy, training_points=budget, subset=subset,
                                         threshold_percent=100 * threshold, component=component,
                                         hits=count, holdouts=len(selected),
                                         fraction=count / len(selected) if selected else None))
                    rows.append(dict(strategy=strategy, training_points=budget, subset=subset,
                                     threshold_percent=100 * threshold, component="both_minimum",
                                     hits=min(hits.values()), holdouts=len(selected),
                                     fraction=min(hits.values()) / len(selected) if selected else None))
    return rows, report


def write(root: Path, rows: list[dict], report: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = root / "report"
    with (target / "mof5_paper_style_accuracy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
    for ax, threshold in zip(axes, THRESHOLDS):
        for strategy, color in (("al", "tab:blue"), ("random", "tab:orange")):
            series = [r for r in rows if r["strategy"] == strategy and r["subset"] == "all"
                      and r["threshold_percent"] == 100 * threshold and r["component"] == "both_minimum"]
            ax.plot([r["training_points"] for r in series], [r["fraction"] for r in series],
                    "o-", color=color, label=strategy)
        ax.axhline(0.9, color="0.4", linestyle="--", linewidth=1)
        ax.set(title=f"Error ≤ {100 * threshold:g}%", xlabel="Training states", ylim=(-0.02, 1.02))
    axes[0].set_ylabel("Smaller CO₂/N₂ holdout hit fraction")
    axes[-1].legend()
    fig.suptitle("MOF-5: observed accuracy on 20 shared holdouts (not paper PAC)")
    fig.savefig(target / "mof5_paper_style_accuracy.png", dpi=180)
    plt.close(fig)

    lines = ["# MOF-5: paper-inspired data-efficiency diagnostic", "",
             "This is an observed holdout hit rate, not the paper's GP-perceived PAC.",
             "The denominator is |reference loading| + 0.001 molecules/cell, matching the existing MRE floor.",
             "Only paired adaptive checkpoints are compared; the same frozen holdouts evaluate both strategies.",
             f"Holdouts: {report['completed_holdouts']}; imprecise: "
             f"{report['current']['al']['regions']['overall']['precision_unmet']}.",
             "The 2%, 10%, and 20% levels show threshold sensitivity, not established MOF-5 acceptance criteria.",
             "The 90% line is a paper-inspired reference; 20 holdouts resolve it only in 5% increments.",
             "Only one random trajectory exists. External physical validation remains open."]
    for subset, title in (("all", "All 20 holdouts"), ("precision_met", "14 precision-qualified holdouts")):
        final = [r for r in rows if r["training_points"] == 24 and r["subset"] == subset]
        lines.extend(("", f"## {title}: 24 training states", "",
                      "| Threshold | AL CO₂ | AL N₂ | Random CO₂ | Random N₂ |",
                      "|---|---:|---:|---:|---:|"))
        for threshold in THRESHOLDS:
            def cell(strategy: str, component: str) -> str:
                row = next(r for r in final if r["strategy"] == strategy and r["component"] == component
                           and r["threshold_percent"] == 100 * threshold)
                return f"{row['hits']}/{row['holdouts']}"
            lines.append(f"| {100 * threshold:g}% | {cell('al', 'CO2')} | {cell('al', 'N2')} | "
                         f"{cell('random', 'CO2')} | {cell('random', 'N2')} |")
    lines.extend(("", "## First observed 90% on all holdouts", "",
                  "A crossing is descriptive; the curves need not stay above 90% at larger budgets.", "",
                  "| Threshold | AL | Random |", "|---|---:|---:|"))
    for threshold in THRESHOLDS:
        def crossing(strategy: str) -> str:
            budgets = [r["training_points"] for r in rows if r["strategy"] == strategy
                       and r["subset"] == "all" and r["component"] == "both_minimum"
                       and r["threshold_percent"] == 100 * threshold and r["fraction"] >= 0.9]
            return str(min(budgets)) if budgets else "never through 24"
        lines.append(f"| {100 * threshold:g}% | {crossing('al')} | {crossing('random')} |")
    (target / "mof5_paper_style_accuracy.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=comparison.DEFAULT_ROOT)
    args = parser.parse_args()
    rows, report = evaluate(args.root)
    if not rows:
        raise RuntimeError("No matched adaptive checkpoints are available.")
    write(args.root, rows, report)


if __name__ == "__main__":
    main()
