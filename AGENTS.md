# Projektkontext: MOF_benchwork

Diese Datei gehört ins Projektverzeichnis und soll mit dem Code auf Cluster oder andere Rechner kopiert werden. Bei jedem neuen Chat zuerst lesen und nach dauerhaften Projektentscheidungen knapp aktualisieren.

## Zweck und Aufbau

- Benchmark für Adsorption, Gasgemische, interatomare Potentiale und flexible MOFs. Einstieg: `benchmark.py`; Aufrufe vom Repository-Stamm aus.
- Module A–D liegen unter `modules/`; gemeinsame Planung und Ausführung unter `pipeline/`, Engine-Anbindung unter `engines/`, Referenzauflösung unter `resolvers/`.
- Eingaben liegen in `input_json_files/`, Referenzdaten in `data/`, erzeugte Ergebnisse in `outputs/` und `reports/`. Vor einem neuen Lauf Konfiguration und vorhandene Ergebnisse prüfen.


## Dauerhafte Entscheidungen und Gründe

- Konfigurationen und vorbereitete Laufverzeichnisse reproduzierbar halten. Ein Dry Run (`python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update`) prüft die Beispielkonfiguration, ohne eine Simulation zu starten.
- Wissenschaftliche Vergleiche nur bei passenden Bedingungen und Einheiten ziehen; Potential, Struktur, Temperatur, Fugazität, Aufnahmedefinition und Stichprobenlänge ausdrücklich prüfen. Ein Seed oder kurzer Smoke-Test belegt keine Konvergenz.
- Grafiken und Animationen für Module D mit englischen Titeln, Achsen, Legenden und eingeblendeten Texten erzeugen; die zugehörigen Plot-Skripte unter `scripts/` halten diese Vorgabe für spätere Neuberechnungen fest.
- **MIL-53(Al)/CO₂:** CCDC 1004911 ist eine druckinduzierte closed-pore-Struktur (CP), keine CO₂-beladene NP; frühere CP/LP-Mischungen sind daher keine NP/LP-Isothermen. Die später eingebundenen Stracke/Evans-CIFs sind öffentliche simulierte CO₂-Schnappschüsse: Yaff-GCMC liefert bei 298 K starre enge und offene Zweige, aber die freie 5/7-bar-NPT-Stufe zeigte in zwei Seeds keine Öffnung; eine gewichtete Mischung benötigt unabhängig bestimmte Phasenanteile und ist sonst nur eine Diagnose (`outputs/module_D_mil53_co2/yaff_automatic_46h_v2/REPORT.md`, `reports/module_d_phase_mix_diagnostic_2026-12-07/mixture_diagnostic.json`).
- Der gekoppelte Yaff-GCMC/NPT-Pilot blieb bei 5 und 7 bar in beiden Seeds eng; seine zwei Druckpunkte sind kurze CO₂-Snapshots und keine vollständige oder konvergierte Isotherme. Der direkte NIST- und Zweigvergleich steht in `outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md`.
- **MOF-5/CO₂-Kontrolle:** Klassik und FLAMES unter gleichen äußeren Bedingungen und derselben starren Geometrie vergleichen. Da Potentiale und Stichprobenlängen verschieden sind, eine Abweichung nicht allein der GCMC-Engine zuschreiben. Details: `input_json_files/module_d_mof5_control/README.md`.

## Pflege und Zusammenarbeit

- Neue tragende Entscheidung hier in ein bis zwei Sätzen mit **Was, Warum und Fundstelle** ergänzen; überholte Aussagen direkt korrigieren. Einzelne Laufwerte und lange Versuchschronologien gehören in `reports/` oder die passende Modul-README.
- Bestehende Änderungen im Arbeitsverzeichnis vor Eingriffen prüfen und nicht ungefragt verwerfen.
- Antworten an den Nutzer auf Deutsch und kurz und bündig halten; nur bei Bedarf ausführen.
- Wiederverwendung von Code und Funktionen, in allen Fällen in denen es möglich ist. Vermeidung von unnötigen Funktionen und redundanten Code.
- Alle Graphiken auf englisch.
