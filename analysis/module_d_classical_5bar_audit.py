"""Audit the archived 800-cycle classical MIL-53/CO2 time series at 5 bar."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/module_D_mil53_co2/runs/classical_isotherm_6p_800cycles_v1"
DEST = ROOT / "reports/module_d_classical_5bar_audit_2026-11-22"
INITIAL_VOLUME_A3 = 23950.3798
VARIANTS = ("rigid", "hybrid_nvt", "hybrid_npt")
SEEDS = (12345, 23456, 34567)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_cell_history(case_id: str) -> list[list[float]]:
    path = SOURCE / "jobs" / case_id / "results" / case_id / "cell_history.txt"
    return [
        [float(item) for item in line.split()]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]


def main() -> None:
    cases = {row["case_id"]: row for row in read_csv(SOURCE / "cases.csv")}
    cycles: dict[str, list[dict[str, str]]] = {}
    for row in read_csv(SOURCE / "cycle_results.csv"):
        cycles.setdefault(row["case_id"], []).append(row)
    evaluation = {
        row["case_id"]: row
        for row in json.loads((SOURCE / "evaluation/module_d_report.json").read_text())["cases"]
    }

    DEST.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    colors = {12345: "#176b9a", 23456: "#b65d1e", 34567: "#4a803b"}

    for variant in VARIANTS:
        for seed in SEEDS:
            case_id = f"{variant}__p004__seed{seed}"
            assert float(cases[case_id]["pressure_bar"]) == 5.0
            rows = cycles[case_id]
            assert len(rows) == 800
            uptake = [float(row["uptake_mol_kg"]) for row in rows]
            volume = [float(row["cell_volume_A3"]) for row in rows]
            cell = read_cell_history(case_id) if variant == "hybrid_npt" else None
            if cell is not None:
                assert len(cell) == len(rows)
                # One averaged cell record is emitted per 100-step measurement block.
                assert [int(row[0]) for row in cell] == [3000 + 100 * i for i in range(1, 801)]

            summaries.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "stationarity": evaluation[case_id]["stationarity"],
                    "uptake_all_mol_kg": mean(uptake),
                    **{
                        f"uptake_cycles_{start + 1}_{start + 200}_mol_kg": mean(uptake[start : start + 200])
                        for start in (0, 200, 400, 600)
                    },
                    "volume_first_200_A3": mean(volume[:200]),
                    "volume_last_200_A3": mean(volume[-200:]),
                    "volume_min_A3": min(volume),
                    "volume_max_A3": max(volume),
                    "lx_first_200_A": mean(row[1] for row in cell[:200]) if cell else "",
                    "lx_last_200_A": mean(row[1] for row in cell[-200:]) if cell else "",
                    "lz_first_200_A": mean(row[3] for row in cell[:200]) if cell else "",
                    "lz_last_200_A": mean(row[3] for row in cell[-200:]) if cell else "",
                }
            )
            if variant != "hybrid_npt":
                continue
            x = [int(row["cycle"]) for row in rows]
            axes[0].plot(x, uptake, color=colors[seed], alpha=0.45, linewidth=0.7)
            axes[0].plot(
                [100, 300, 500, 700],
                [mean(uptake[i : i + 200]) for i in (0, 200, 400, 600)],
                "-o", color=colors[seed], label=f"Seed {seed}", markersize=3,
            )
            axes[1].plot(x, volume, color=colors[seed], linewidth=0.9)
            axes[2].plot(x, [row[1] for row in cell], color=colors[seed], linewidth=0.9)
            axes[2].plot(x, [row[3] for row in cell], color=colors[seed], linestyle="--", linewidth=0.9)

    with (DEST / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    axes[0].set_ylabel("CO₂-Beladung (mol/kg)")
    axes[0].legend(loc="upper left", ncol=3)
    axes[1].axhline(INITIAL_VOLUME_A3, color="black", linestyle=":", linewidth=1, label="trockene Startzelle")
    axes[1].set_ylabel("Zellvolumen (Å³)")
    axes[1].legend(loc="lower right")
    axes[2].set_ylabel("Zelllänge (Å)")
    axes[2].set_xlabel("Messzyklus (100 MD-Schritte = 0,025 ps)")
    axes[2].text(0.02, 0.05, "durchgezogen: Lx; gestrichelt: Lz", transform=axes[2].transAxes)
    figure.suptitle("Klassisches MIL-53(Al)/CO₂, 5 bar: flexibles NPT, 300 K")
    figure.savefig(DEST / "time_series.png", dpi=180)
    plt.close(figure)

    npt = [row for row in summaries if row["variant"] == "hybrid_npt"]
    variant_windows = {
        variant: (
            mean(float(row["uptake_cycles_1_200_mol_kg"]) for row in summaries if row["variant"] == variant),
            mean(float(row["uptake_cycles_601_800_mol_kg"]) for row in summaries if row["variant"] == variant),
        )
        for variant in VARIANTS
    }
    first = mean(float(row["uptake_cycles_1_200_mol_kg"]) for row in npt)
    last = mean(float(row["uptake_cycles_601_800_mol_kg"]) for row in npt)
    all_mean = mean(float(row["uptake_all_mol_kg"]) for row in npt)
    last_volume = mean(float(row["volume_last_200_A3"]) for row in npt)
    (DEST / "README.md").write_text(
        "# Klassische 5-bar-Zeitreihe: MIL-53(Al)/CO₂\n\n"
        "Quelle: `outputs/module_D_mil53_co2/runs/classical_isotherm_6p_800cycles_v1/`; "
        "300 K, drei Seeds, 800 Messzyklen à 0,025 ps nach 0,75 ps Vorlauf. "
        "Alle Zahlen sind deskriptiv; die Rohdaten wurden nicht verändert.\n\n"
        f"Das NPT-Gesamtmittel ist {all_mean:.3f} mol/kg. Das Seed-Mittel steigt "
        f"von {first:.3f} mol/kg (Zyklen 1–200) auf {last:.3f} mol/kg "
        "(Zyklen 601–800). Alle drei NPT-Fälle sind im archivierten Report als "
        "nicht stationär markiert. Das Gesamtmittel ist keine konvergierte "
        "Gleichgewichtsbeladung.\n\n"
        "| Variante | Zyklen 1–200 | Zyklen 601–800 |\n"
        "| --- | ---: | ---: |\n"
        + "".join(
            f"| {variant} | {start:.3f} | {end:.3f} |\n"
            for variant, (start, end) in variant_windows.items()
        )
        + "\n"
        "Alle drei Varianten steigen im Messintervall weiter an. Die hohe "
        "5-bar-Aufnahme tritt bereits im starren Gerüst auf; sie kann deshalb "
        "nicht allein durch die NPT-Zellaufweitung erklärt werden.\n\n"
        f"Das NPT-Volumen im letzten Viertel beträgt im Seed-Mittel {last_volume:.1f} Å³ "
        f"({(last_volume / INITIAL_VOLUME_A3 - 1) * 100:+.2f} % gegen die trockene "
        "Startzelle). Die Zellform verschiebt sich weiter: Lx sinkt, Lz steigt. "
        "Ein diskreter großer Volumensprung ist in diesen Zeitreihen nicht zu sehen. "
        "Ohne phasenspezifische Referenzstrukturen oder Porenmaße lässt sich daraus "
        "keine np/lp-Phase sicher zuweisen.\n\n"
        "`summary.csv` enthält die vier 200-Zyklen-Fenster für starr, NVT und NPT "
        "sowie NPT-Zelllängen. `time_series.png` zeigt die NPT-Rohzeitreihen und "
        "200-Zyklen-Mittel. Der unabhängige trockene 20-ps-NPT-Kontrolllauf bei "
        "1 bar zeigte bereits +3,506 % Volumen gegenüber derselben Startzelle "
        "(`reports/module_d_npt_relaxation_review_2026-11-16/README.md`).\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
