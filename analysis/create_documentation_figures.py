"""Regenerate derived figures used in the module documentation guides."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"


def module_a_two_seed_figure() -> None:
    run = ROOT / "outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds"
    with (run / "convergence_report.csv").open(newline="") as handle:
        convergence = list(csv.DictReader(handle))
    with (run / "evaluated_isotherm.csv").open(newline="") as handle:
        isotherm = list(csv.DictReader(handle))

    pressure = [float(row["pressure_bar"]) for row in convergence]
    mean_count = [float(row["mean_adsorbates"]) for row in convergence]
    sd_count = [float(row["standard_deviation_adsorbates"]) for row in convergence]
    framework_mass = float(isotherm[0]["framework_mass_amu"])
    factor = 1000.0 / framework_mass  # molecules/cell -> mol/kg
    mean_loading = [value * factor for value in mean_count]
    sd_loading = [value * factor for value in sd_count]
    reference = [
        (float(row["pressure_bar"]), float(row["reference_mol_per_kg"]))
        for row in isotherm
        if row["reference_mol_per_kg"]
    ]

    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    ax.errorbar(
        pressure,
        mean_loading,
        yerr=sd_loading,
        marker="o",
        capsize=3,
        linewidth=1.8,
        label="Simulation mean ± sample SD (n=2)",
    )
    ax.scatter(
        [point[0] for point in reference],
        [point[1] for point in reference],
        marker="D",
        color="black",
        label="CRAFTED UFF/DDEC (matched points)",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Absolute loading (mol kg⁻¹ = mmol g⁻¹)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.97,
        "Two seeds are descriptive only; at least three are required\n"
        "by the run's convergence rule. No point passed that rule.",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    out = FIGURES / "module_a" / "mof5_co2_two_seed_spread.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def module_a_reference_context_figure() -> None:
    """Plot the current two-seed run beside CRAFTED and NIST references."""
    run = ROOT / "outputs/module_A_co2_isotherm/runs/mof5_co2_conventional_2seeds"
    with (run / "convergence_report.csv").open(newline="") as handle:
        convergence = list(csv.DictReader(handle))
    with (run / "evaluated_isotherm.csv").open(newline="") as handle:
        evaluated = list(csv.DictReader(handle))

    framework_mass = float(evaluated[0]["framework_mass_amu"])
    factor = 1000.0 / framework_mass
    pressure = [float(row["pressure_bar"]) for row in convergence]
    mean = [float(row["mean_adsorbates"]) * factor for row in convergence]
    sd = [float(row["standard_deviation_adsorbates"]) * factor for row in convergence]
    crafted = [
        (float(row["pressure_bar"]), float(row["reference_mol_per_kg"]))
        for row in evaluated
        if row["reference_mol_per_kg"]
    ]

    references = run / "source" / "references"
    nist_files = [
        ("NIST 10.1021/acs.jctc.5b00093 (basis unspecified)", "10.1021acs.jctc.5b00093.Isotherm3.json"),
        ("NIST 10.1021/Ct400549q (basis unspecified)", "10.1021Ct400549q.isotherm1.json"),
        ("NIST 10.1021/La800369s (basis unspecified)", "10.1021La800369s.isotherm3a.json"),
        ("NIST 10.1039/b807470d (excess)", "10.1039b807470d.Isotherm9.json"),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 6.0), constrained_layout=True)
    ax.errorbar(
        pressure, mean, yerr=sd, color="#146b62", marker="o", capsize=3,
        linewidth=2, label="GCMC, mean ± sample SD (2 seeds)", zorder=4,
    )
    ax.scatter(
        [point[0] for point in crafted], [point[1] for point in crafted],
        marker="D", s=42, color="#222222", label="CRAFTED UFF/DDEC", zorder=5,
    )
    colors = ["#4267a5", "#e07a2d", "#9b59a3", "#57a773"]
    markers = ["s", "^", "v", "P"]
    for (label, filename), color, marker in zip(nist_files, colors, markers):
        record = json.loads((references / filename).read_text(encoding="utf-8"))
        points = []
        for point in record.get("isotherm_data", []):
            if len(point.get("species_data", [])) != 1:
                continue
            species = point["species_data"][0]
            points.append((float(point["pressure"]), float(species["adsorption"])))
        points.sort()
        ax.plot(
            [p[0] for p in points], [p[1] for p in points],
            marker=marker, markersize=4, linewidth=1.2, alpha=0.82,
            color=color, label=label,
        )

    ax.set_xscale("log")
    from analysis.plotting import decimal_pressure_axis

    decimal_pressure_axis(ax, [0.1, 1, 10])
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Reported uptake (mol kg⁻¹ = mmol g⁻¹)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    ax.text(
        0.99, 0.03,
        "NIST series are from separate records; most have unspecified uptake basis.\n"
        "Broad trend only. CRAFTED and NIST values are not interchangeable ground truth.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
    )
    out = FIGURES / "module_a" / "mof5_co2_crafted_nist_reference_context.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def module_b_selectivity_reference_figure() -> None:
    """Show simulated selectivity and NIST excess-based ratio, without uptake panels."""
    run = ROOT / "outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds"
    with (run / "evaluation_corrected" / "evaluated_mixture.csv").open(newline="") as handle:
        evaluated = list(csv.DictReader(handle))
    selectivity = [row for row in evaluated if row["quantity"] == "CO2/N2"]
    p_sim = [float(row["pressure_bar"]) for row in selectivity]
    s_sim = [float(row["value"]) for row in selectivity]
    lower = [float(row["ci95_lower"]) for row in selectivity]
    upper = [float(row["ci95_upper"]) for row in selectivity]

    nist = json.loads(
        (run / "source" / "references" / "10.1039b807470d.Isotherm14.json")
        .read_text(encoding="utf-8")
    )
    p_nist, s_nist = [], []
    for point in nist["isotherm_data"]:
        species = point["species_data"]
        if len(species) != 2:
            continue
        by_fraction = {float(item["composition"]): float(item["adsorption"]) for item in species}
        if 0.1 not in by_fraction or 0.9 not in by_fraction or by_fraction[0.9] <= 0:
            continue
        p = float(point["pressure"])
        # Restrict the displayed NIST markers to the simulation pressure domain.
        if p < min(p_sim) or p > max(p_sim):
            continue
        p_nist.append(p)
        s_nist.append((by_fraction[0.1] / by_fraction[0.9]) * 9.0)

    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    ax.plot(p_sim, s_sim, color="#146b62", marker="o", linewidth=2,
            label="GCMC absolute-loading selectivity (3 seeds)")
    ax.fill_between(p_sim, lower, upper, color="#146b62", alpha=0.16,
                    label="Paired-seed 95% Fieller interval")
    ax.scatter(p_nist, s_nist, color="#cf5b32", marker="s", s=38,
               label="NIST reported-excess ratio (10.1039/b807470d)", zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("Total pressure (bar)")
    ax.set_ylabel("CO₂/N₂ selectivity")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    ax.text(
        0.99, 0.03,
        "NIST markers are calculated from reported excess uptakes, not absolute loadings.\n"
        "They illustrate the ratio calculation; this is not a quantitative validation.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
    )
    out = FIGURES / "module_b" / "mof5_co2_n2_selectivity_reference_context.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def module_b_reference_comparison_figure() -> None:
    """Regenerate the matched-composition component and selectivity comparison."""
    from module_b_reference_trend_plot import (
        _reference_series,
        _simulation_series,
        _write_plot,
    )

    run = ROOT / "outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_10_90_nist_matched_3seeds"
    rows = _simulation_series(run) + _reference_series(run)
    out = FIGURES / "module_b" / "mof5_co2_n2_nist_matched_10_90.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_plot(rows, out)


def module_b_holdout_hit_rates_figure() -> None:
    source = ROOT / "outputs/module_B_mof5_al_comparison/report/mof5_paper_style_accuracy.csv"
    with source.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["subset"] == "all" and row["component"] == "both_minimum"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.2), sharey=True, layout="constrained")
    colors = {"al": "#1f77b4", "random": "#ff7f0e"}
    for ax, threshold in zip(axes, (2.0, 10.0, 20.0)):
        for strategy in ("al", "random"):
            series = sorted(
                (row for row in rows
                 if row["strategy"] == strategy and float(row["threshold_percent"]) == threshold),
                key=lambda row: int(row["training_points"]),
            )
            ax.plot([int(row["training_points"]) for row in series],
                    [float(row["fraction"]) for row in series],
                    "o-", color=colors[strategy], label=strategy)
        ax.axhline(0.9, color="#666666", linestyle="--", linewidth=1)
        ax.set(xlabel="Training states", ylim=(0, 1.02),
               ylabel=f"Holdout hit fraction (error ≤ {threshold:g}%)")
        ax.grid(axis="y", alpha=0.2)
    axes[-1].legend(frameon=False, loc="lower right")
    out = FIGURES / "module_b" / "mof5_observed_holdout_hit_rates.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def module_c_atomic_reference_figure() -> None:
    source = ROOT / "outputs/module_C_umof_isolated_atom_screen_20261124/summary.json"
    summary = json.loads(source.read_text())
    wanted = {"MH foundation", "MH finetuned 25%", "POLAR finetuned 25%"}
    values = {
        model["name"]: model["rmse_ev_per_atom"] * 1000.0
        for model in summary["models"]
        if model["dtype"] == "float32" and model["name"] in wanted
    }
    labels = ["uMOF-MH\nFoundation", "uMOF-MH\nFine-tuned (25%)", "uMOF-POLAR\nFine-tuned (25%)"]
    keys = ["MH foundation", "MH finetuned 25%", "POLAR finetuned 25%"]
    plotted = [values[key] for key in keys]

    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    bars = ax.bar(labels, plotted, color=["#4C78A8", "#F58518", "#E45756"])
    ax.set_yscale("log")
    ax.set_ylim(0.1, 350)
    ax.set_ylabel("RMSE of isolated-atom reference energies (meV/atom, log scale)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    for bar, value in zip(bars, plotted):
        ax.annotate(
            f"{value:.2f}" if value < 1 else f"{value:.1f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    fig.text(
        0.5,
        -0.02,
        "POLAR fine-tuned result is conditional on the assumed spin multiplicity of 1.",
        ha="center",
        fontsize=9,
    )
    out = FIGURES / "module_c" / "effective_atomic_reference_energy_rmse.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def module_c_mof5_pilot_figure() -> None:
    comparison = (
        ROOT
        / "outputs/module_C_potential_benchmark/campaigns/"
        "mof5_co2_umof_mh_025pct_stability_v1/comparison"
    )
    with (comparison / "isotherm_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (comparison / "reference_points.csv").open(newline="") as handle:
        references = list(csv.DictReader(handle))

    models = [
        ("umof_mh_pretrained", "uMOF-MH foundation"),
        ("umof_mh_finetuned_025pct", "uMOF-MH fine-tuned (25%)"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for model, label in models:
        points = sorted(
            (row for row in rows if row["model"] == model),
            key=lambda row: float(row["pressure_bar"]),
        )
        ax.plot(
            [float(row["pressure_bar"]) for row in points],
            [float(row["mean_loading_mol_per_kg"]) for row in points],
            marker="o",
            linewidth=1.8,
            label=label,
        )
    ax.plot(
        [float(row["pressure_bar"]) for row in references],
        [float(row["loading_mol_per_kg"]) for row in references],
        color="black",
        linestyle="--",
        marker="D",
        label="CRAFTED UFF/DDEC",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Absolute loading (mol kg⁻¹ = mmol g⁻¹)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.97,
        "One trajectory per model and pressure; sampling convergence\n"
        "is unresolved. CRAFTED is a simulation reference.",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    out = FIGURES / "module_c" / "mof5_umof_mh_foundation_vs_finetuned_pilot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def module_c_zif8_isotherm_figure() -> None:
    report = ROOT / "outputs/module_C_potential_benchmark/campaigns/zif8_co2_mlip_isotherm_pilot/visual_report_with_reference"
    with (report / "isotherm_summary.csv").open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    with (report / "reference_points.csv").open(newline="") as handle:
        references = list(csv.DictReader(handle))

    models = list(dict.fromkeys(row["model"] for row in summary))
    colors = dict(zip(models, ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")))
    fig, ax = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
    for model in models:
        rows = sorted((row for row in summary if row["model"] == model),
                      key=lambda row: float(row["pressure_bar"]))
        x = [float(row["pressure_bar"]) for row in rows]
        y = [float(row["mean_loading_mol_per_kg"]) for row in rows]
        sd = [float(row["between_seed_sd_mol_per_kg"]) for row in rows]
        ax.errorbar(x, y, yerr=sd, fmt="o-", capsize=3, color=colors[model],
                    label=model, linewidth=1.7)
    pressure = [float(row["pressure_bar"]) for row in references]
    loading = [float(row["loading_mol_per_kg"]) for row in references]
    ax.plot(pressure, loading, "D--", color="#222222", linewidth=2, markersize=4,
            label="CRAFTED UFF/DDEC (simulation)", zorder=5)
    ax.set(xlabel="Pressure (bar)", ylabel="Absolute loading (mol/kg = mmol/g)", ylim=(0, None))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    out = FIGURES / "module_c" / "zif8_model_isotherm_pilot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def module_c_guarded_model_figure() -> None:
    review = ROOT / "reports/umof_mof5_review_2026-11-13"
    with (review / "model_summary.csv").open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    with (review / "seed_diagnostics.csv").open(newline="") as handle:
        seeds = list(csv.DictReader(handle))

    colors = {"umof_mh_pretrained": "#2676a6", "umof_polar_pretrained": "#438b69",
              "umof_polar_stage1": "#d27031"}
    reference = float(summary[0]["reference_mmol_g"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    panels = (
        (axes[0], [summary[0]], ["uMOF-MH\nPretrained"], 1.2),
        (axes[1], summary[1:], ["uMOF-POLAR\nPretrained", "uMOF-POLAR\nStage 1"], 14.0),
    )
    for ax, models, labels, ymax in panels:
        for index, (row, label) in enumerate(zip(models, labels)):
            color = colors[row["model"]]
            mean_value = float(row["mean"])
            interval = float(row["ci95_half_width"])
            ax.errorbar(index, mean_value, yerr=interval, fmt="D", capsize=8,
                        markersize=9, color=color, linewidth=2.3, zorder=3)
            values = [float(item["loading_mmol_g"]) for item in seeds if item["model"] == row["model"]]
            offsets = [-0.12, 0.0, 0.12] if len(values) == 3 else [0.0] * len(values)
            ax.scatter([index + offset for offset in offsets], values, s=45, facecolor="white",
                       edgecolor=color, linewidth=1.5, zorder=4)
            anchor = mean_value - interval if ymax < 2 else mean_value + interval
            offset = -24 if ymax < 2 else 13
            ax.annotate(f"{mean_value:.3f} ± {interval:.3f}", (index, anchor),
                        xytext=(0, offset), textcoords="offset points", ha="center",
                        fontsize=13, weight="bold")
        ax.axhline(reference, color="#303b45", linestyle="--",
                   label=f"CRAFTED UFF/DDEC: {reference:.3f}")
        ax.set(xticks=range(len(models)), xticklabels=labels,
               ylabel="Absolute loading (mmol/g)", ylim=(0, ymax),
               xlim=(-0.5, len(models) - 0.5))
        ax.tick_params(labelsize=12)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="upper left", fontsize=10)
    fig.text(0.07, 0.025,
             "Different y-axis ranges: compare numerical values, not marker heights across panels. MOF-5 / CO₂, 298 K, 1 bar.\n"
             "Diamonds: model means; open circles: three seed means; error bars: 95% Student-t intervals. CRAFTED is a classical reference.\n"
             "Every model misses the 20% seed-precision target; POLAR chain screens also fail.",
             fontsize=9, color="#586674", va="bottom")
    fig.subplots_adjust(left=0.10, right=0.96, top=0.98, bottom=0.24, wspace=0.35)
    out = FIGURES / "module_c" / "guarded_model_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    module_a_two_seed_figure()
    module_a_reference_context_figure()
    module_b_selectivity_reference_figure()
    module_b_reference_comparison_figure()
    module_b_holdout_hit_rates_figure()
    module_c_atomic_reference_figure()
    module_c_mof5_pilot_figure()
    module_c_guarded_model_figure()
    module_c_zif8_isotherm_figure()
