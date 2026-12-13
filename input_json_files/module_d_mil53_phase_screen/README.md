# MIL-53(Al)/CO₂: Ein-Seed-Phasenscreen

> **Korrektur vom 30.11.2026:** Die bisher „NP-CIF“ genannte CCDC-1004911-
> Struktur ist eine druckinduzierte **CP**-Struktur. Alle in diesem Dokument
> so benannten NP-Läufe und die alte `two_phase_branch_comparison.json` sind
> nur noch CP-Geometriediagnosen. Keine der hier vorgeschlagenen CP-/LP-
> Mischungen ist eine CO₂-NP-/LP-Isotherme. Der aktuelle Ablauf steht in
> `reports/module_d_cause_audit_2026-11-23/next_isotherm_step.md`.
> **Die unten archivierten NP- und Mischungsbefehle nicht erneut ausführen.**
> `scripts/analyze_module_d_two_phase_isotherm.py` schreibt jetzt stattdessen
> `lp_cp_geometry_diagnostic.json` ohne Mischungsgrenzen.

## Vorhandene LP-/NP-Ergebnisse zuerst nutzen

Der starre LP-Zweig ist bei **298 K, 5 und 7 bar** mit 800 Zyklen und Seed
12345 bereits abgeschlossen (`classical_phase_lp_5_7bar_seed12345_v1`).
Die ältere vollständige Sechspunkt-Kampagne bei **300 K** umfasst starre,
NVT- und NPT-Fälle mit drei Seeds (`classical_isotherm_6p_800cycles_v1`).
Sie ist technisch vollständig, aber nur 12 von 54 Fällen bestehen den
Stationaritätstest. Die beiden 298-K-NP-CIF-Fälle bei 5 und 7 bar sind
ebenfalls fertig; sie akzeptierten keine CO₂-Einfügung. Der direkte Vergleich
braucht daher **keinen neuen langen LP-Lauf**:

```bash
python3 scripts/analyze_module_d_two_phase_isotherm.py
```

Die Analyse schreibt `reports/module_d_cause_audit_2026-11-23/
lp_cp_geometry_diagnostic.json`. Sie vergleicht starre LP- und CP-Geometrien
bei 5 und 7 bar; daraus folgt keine CO₂-NP-/LP-Mischungsisotherme. Optional
können mit `--lp` und `--np` andere abgeschlossene Kampagnen verglichen werden.

`scripts/prepare_module_d_two_phase_isotherm.py` hat zusätzlich passende
starre Siebenpunkt-Pläne bei 298 K vorbereitet (0,1 bis 10 bar). Beide haben
einen Smoke-Test bestanden. Ein begonnener zusätzlicher LP-Fall bei 0,1 bar
wurde gestoppt, nachdem die vorhandenen LP-Daten abgeglichen waren; der
Siebenpunkt-LP-Plan ist deshalb derzeit **unvollständig** und sein `all`-Aufruf
kann wegen des erhaltenen abgebrochenen Falls nicht fortgesetzt werden. Die
explorative Siebenpunkt-NP-Reihe wurde nicht gestartet. Eine neue Kampagne
sollte erst nach einem konkreten zusätzlichen Erkenntnisziel angelegt werden.
Auch die variable Zellrelaxation der 50-%-Öffnungsstruktur konvergierte nicht:
CG und Steepest Descent endeten mit `linesearch alpha is zero` und zu hohen
Atomkräften. Details stehen in `reports/module_d_opening_audit_2026-11-28/
cell_relaxation_followup.md`.
Ein trockener uMOF-MH-Einzelpunkt identifizierte außerdem sehr hohe Kräfte
im NP-CIF-Kandidaten. Eine nur an den Hydroxyl-H-Positionen korrigierte
Geometrie reduziert sie, löst die starken Al–O-Gerüstkräfte aber nicht.

Für eine physikalische Gesamtisotherme sind unabhängige Phasenanteile oder
die freie Energiedifferenz der beiden Gerüstphasen nötig. Die hier verwendete
NP-CIF-Geometrie ist mechanisch noch nicht validiert und zeigte in den
vorhandenen 5-/7-bar-GCMC-Tests null akzeptierte CO₂-Einfügungen. Die
Zwischengeometrien bei 25 und 50 % Öffnung sind keine validierten Phasen.
Die experimentellen CO₂-Isothermen und die LP/NP-Behandlung sind in Boutin
et al., J. Phys. Chem. C 2010, DOI 10.1021/jp108710h, beschrieben:
https://sol.rutgers.edu/~aneimark/PDFs/CH4-CO2-MIL53.pdf.
Die 298-K-NIST-Referenz muss außerdem auf Adsorptionsbasis (absolut oder
Überschuss) und Einheit geprüft werden, bevor ein quantitativer Vergleich
belastbar ist. Ein Seed und ein bestandener Stationaritätstest sind keine
Konvergenzgarantie.

Diese Eingaben sind ein **Tendenztest**, keine konvergierte Isotherme. Sie benutzen
298 K, 5 und 7 bar CO₂, die Peng–Robinson-Fugazitäten aus demselben EOS-Code
und Seed 12345. Der mechanische NPT-Außendruck bleibt wie im bisherigen Pilot
bei 1 bar, damit zunächst die Startstruktur isoliert verglichen wird. Diese
Wahl ist für einen endgültigen Vergleich mit dem Experiment gesondert zu prüfen.
Auf dem Cluster wird kein Lauf durch diese Vorbereitung automatisch gestartet.

## Status der Strukturen

- **LP-Kandidat:** `data/module_d/mil53_co2_pilot/dry.data`, die bisherige
  publizierte trockene QuickFF-Struktur mit 1216 Gerüstatomen. Ihre Phasenform
  und trockene Equilibrierung sind noch keine experimentelle Validierung.
- **CP-Kandidat (historisch „NP“ genannt):** `data/1004911-1004912.cif`
  enthält CCDC 1004911, eine druckinduzierte geschlossene Al-MIL-53-Struktur
  (Al₄C₃₂H₂₀O₂₀; 893,49 Å³ pro
  konventioneller Zelle). `python3 scripts/prepare_module_d_np_from_ccdc.py`
  überträgt sie auf die 1216 QuickFF-Atom-IDs und schreibt
  `data/module_d/mil53_phase_screen/np_candidate_ccdc1004911.data` sowie
  einen Prüfbericht. Topologie, Atomtypen, Ladungen und kovalente Bindungen
  werden dabei kontrolliert. Kräfte und Phasenstabilität sind noch offen.
  `classical_np.json` und `flames_mh_np.json` bleiben gesperrt, bis
  `data/module_d/mil53_phase_screen/np_validated.data` existiert. Ein Cr- oder
  NH₂-MIL-53-CIF wird nicht als Al-NP eingesetzt. Die oft zitierte
  Al-MIL-53-NP-Deposition CCDC 220477/SABWAU ist hydratisiert; ihre
  Wasserpositionen können nicht ungeprüft als trockenes CO₂-NP-Gerüst dienen.
- Der erste QuickFF-Krafttest ist mit
  `python3 scripts/prepare_module_d_np_force_probe.py` vorbereitet. Auf dem
  Cluster im erzeugten Verzeichnis
  `outputs/module_D_mil53_co2/np_force_probe_ccdc1004911` ausführen:
  `lmp -in force_probe.in -log force_probe.log`. Der Test führt `run 0` und
  eine Relaxation **bei fester Zelle** aus; danach Energie, Kräfte, Warnungen
  und Gerüstgeometrie prüfen. Eine stabile NP-Zelle ist damit noch nicht
  nachgewiesen; dafür ist anschließend ein Zell-/Dynamiktest nötig.
- **Ergebnis des festen Zelltests:** Der Lauf endete nach 120 Schritten mit
  einer maximalen Kraftkomponente von 0,192 kcal/(mol Å), aber einem Druck von
  14 966 atm. Die kovalenten Bindungen bleiben unter 2,5 Å und es gibt keine
  Atompaarabstände unter 0,75 Å. Die hohe Spannung verhindert derzeit die
  Freigabe als `np_validated.data`. Als nächster Test liegt im selben
  Verzeichnis `cell_probe.in` bereit: `lmp -in cell_probe.in -log cell_probe.log`.
  Die vorherige LAMMPS-Ausgabe wurde dafür als `np_fixed_cell_quickff.data`
  mit den vollständigen ursprünglichen QuickFF-Koeffizienten neu verpackt;
  `write_data` allein hatte bei den Hybrid-Bindungsstilen Koeffizienten
  ausgelassen. Der Schritt ist mit `scripts/repack_module_d_np_relaxation.py`
  reproduzierbar.
  Er relaxiert die Zelle bei 1 bar und 0 K; die resultierende Zellgröße zeigt,
  ob dieses QuickFF-Modell die enge Phase als lokales Minimum trägt. Ein
  anschließender 298-K-Dynamiktest bleibt erforderlich.
- **Ergebnis des ersten Zelltests:** Die Zellgröße bleibt bei 895,85 Å³ pro
  vier Al (CCDC: 893,49 Å³), und der mittlere Druck fällt auf 639 atm. Der
  Minimierer stoppt aber erneut durch Energietoleranz; die maximale
  Atomkraftkomponente beträgt 4,89 kcal/(mol Å). Dies ist **kein konvergierter
  NP-Zustand**. Die Koordinaten sind mit voller QuickFF-Topologie als
  `np_cell_quickff.data` verpackt. `cell_continue.in` setzt die Zellrelaxation
  mit `min_modify line quadratic`, `nreset 100` und ohne vorzeitigen
  Energieabbruch fort; es protokolliert alle sechs Spannungskomponenten.
- **Ergebnis der Fortsetzung:** Das NP-Volumen liegt bei 888,18 Å³ pro vier
  Al, die maximale Atomkraftkomponente bei 3,82 kcal/(mol Å). Die
  Liniensuche brach ab (`linesearch alpha is zero`), bevor das Kraftkriterium
  erreicht wurde. Die Struktur bleibt deshalb ein Startkandidat. Als
  begrenzter mechanischer Tendenztest ist `npt_1ps_probe.in` vorbereitet:
  ein trockener 298-K-/1-bar-Lauf über 1 ps mit 0,25-fs-Zeitschritt. Er kann
  eine schnelle Zellöffnung oder Instabilität sichtbar machen; ein Verbleib
  nahe NP für 1 ps würde keine langfristige Stabilität beweisen.
- **Ergebnis des 1-ps-NPT-Tests:** Kein schnelles Öffnen; das Volumen sinkt von
  888,18 auf 855,33 Å³ pro vier Al (CCDC: 893,49 Å³). Die letzte halbe
  Pikosekunde hat im Mittel 300,5 K und 857,01 Å³ pro vier Al. Gleichzeitig
  sind am Endpunkt 90 von 256 Al–O_CA-Bindungen länger als 2,2 Å (Maximum
  2,368 Å); zu Beginn waren es keine. Dieser Grenzwert ist aber **kein
  NP-spezifischer Defektindikator**: Im trockenen 20-ps-LP-Kontrollendzustand
  liegen 120 von 256 Al–O_CA-Abständen über 2,2 Å (Maximum 2,398 Å), in
  den vorhandenen 5-bar-LP-NPT-Endzuständen 119–122. Der 1-ps-NP-Test ist
  nicht stationär genug für eine Adsorptions- oder Stabilitätsaussage;
  `np_validated.data` bleibt gesperrt.
- Für die nächste, engere Diagnose ist
  `classical_np_rigid_cif_exploratory.json` vorbereitet. Es erzeugt **nur**
  zwei starre Fälle bei 5 und 7 bar mit Seed 12345 und der unveränderten
  CCDC-NP-Startgeometrie. Der Plan liegt unter
  `outputs/module_D_mil53_co2/runs/classical_np_rigid_cif1004911_5_7bar_seed12345_v1/`.
  Er testet den Effekt der vorgegebenen Porenform auf die klassische
  CO₂-Aufnahme; er validiert keine flexible NP-Phase oder das Kreuzpotential.
  Für den ersten Vergleich sind weitere trockene NPT-Läufe nicht nötig.
- Nach einer erfolgreichen Kraft- und Stabilitätsprüfung lässt sich der Kandidat mit
  `python scripts/prepare_module_d_mil53_phase_screen.py --install-np PFAD` gegen
  Atomzahl, IDs, Typen, Ladungen, Topologie und Zellvolumen prüfen. Danach sind
  chemische Geometrie, Gastfreiheit, Kräfte und Phasenstabilität zusätzlich zu
  kontrollieren. Der automatische Gate allein bestätigt keine physikalische NP.
  Die Volumenschranke 0,50–0,80 ist nur ein grober Vorfilter; veröffentlichte
  298-K-Zellvolumina für MIL-53(Al) liegen bei 1423,8 Å³ (LP) und 897,2 Å³
  (geschlossene Pore): https://pubs.rsc.org/en/content/articlehtml/2014/cc/c4cc03853c.

## Klassisch: QuickFF + TraPPE

Für den **explorativen starren NP-Vergleich** werden nur die zwei vorbereiteten
Fälle ausgeführt; `all` umfasst in diesem Plan exakt die Case-Indizes 1 und 2:

```bash
python3 scripts/run_module_d_mil53.py all \
  --directory outputs/module_D_mil53_co2/runs/classical_np_rigid_cif1004911_5_7bar_seed12345_v1 \
  --command /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Die NP-Werte anschließend mit den **starren LP-Fällen** bei 5 und 7 bar und
derselben Fugazität, demselben Potential und Seed vergleichen. Ein deutlicher
LP/NP-Unterschied würde die Phasenauswahl als Teil der Abweichung plausibel
machen; identisch überhöhte Werte würden den Fokus auf Gerüst–CO₂-Kreuzpotential
und Referenzkonvention lenken. Ein Seed bleibt ein Tendenztest.

Der LP-Plan ist bereits unter
`outputs/module_D_mil53_co2/runs/classical_phase_lp_5_7bar_seed12345_v1/`
materialisiert. Er enthält **alle sechs Fälle**: starr (1, 2), NVT (3, 4)
und NPT (5, 6) bei 5/7 bar, jeweils mit Seed 12345.
Das Vorlaufbudget beträgt 0,75 ps; anschließend folgen 800 Blöcke à 0,025 ps.
Die ersten 200 Blöcke sind bei der Mittelwertbildung ausgeschlossen. Auch die
verbleibenden 15 ps sind keine Equilibrierungsgarantie.

Im Cluster **innerhalb einer Job-Allokation mit CPU und CUDA-GPU** startet ein
Aufruf erst alle sechs klassischen Fälle und danach FLAMES/uMOF-MH bei 5 und
7 bar. Vor dem langen LAMMPS-Teil werden FLAMES-Eingaben, Abhängigkeiten und
die GPU geprüft. Der klassische Runner prüft die LAMMPS-Fähigkeiten,
überspringt bei erneutem Aufruf bereits vollständig geprüfte Fälle und
erzeugt nach Fall 6 den Gesamtbericht. FLAMES überspringt ebenfalls nur
vollständig geprüfte Fälle. Ein unvollständiger Fall wird erhalten und führt
zu einem klaren Fehler, statt still überschrieben zu werden.

```bash
bash scripts/run_module_d_mil53_phase_screen.sh
```

Bei anderen Pfaden können `LAMMPS_BIN`, `CAMPAIGN_DIR`, `PYTHON_BIN` und
`FLAMES_PYTHON_BIN` als Umgebungsvariablen gesetzt werden. `FLAMES_DEVICE=cpu`
ermöglicht einen CPU-Lauf, der voraussichtlich deutlich länger dauert. Bei
`FLAMES_DEVICE=cuda` ist die GPU während der klassischen CPU-Läufe reserviert,
obwohl sie erst anschließend genutzt wird. Den Scheduler-Account, die
Partition und die Walltime muss die Cluster-Job-Datei passend zur lokalen
Umgebung angeben.

Sobald eine NP-Struktur wirklich geprüft ist, zuerst
`python benchmark.py input_json_files/module_d_mil53_phase_screen/classical_np.json --prepare`
aufrufen und dort dieselben sechs Case-Indizes verwenden. Für den LP-Screen
erzeugt der `all`-Aufruf nach Abschluss aller sechs Fälle auch die gesammelten
Zeitreihen und den Gesamtbericht.

## FLAMES / uMOF-MH

`flames_mh_lp.json` und später `flames_mh_np.json` verwenden die 1216-Atom-Zelle,
je einen Seed und zwei Druckpunkte. Je Fall sind zehn GCMC/MD-Blöcke mit
zusammen 10 000 GCMC-Schritten und 2,5 ps MD sowie 1000 abschließenden
GCMC-Schritten vorgesehen. Das ist doppelt so viel Hybrid-MD wie im alten
FLAMES-Pilot, aber weiterhin ein Screeningbudget.

Der gemeinsame Aufruf oben startet beide MH-Druckpunkte direkt nacheinander.
Für einen eigenständigen GPU-Job nach einem getrennten klassischen CPU-Job:

```bash
python scripts/run_module_d_mil53_flames_umof.py input_json_files/module_d_mil53_phase_screen/flames_mh_lp.json --device cuda --skip-complete
```

## POLAR mit weniger GPU-Speicher

POLAR lief bereits in Float32. Die hier aus demselben QuickFF-Quellmodell
erzeugte `lp_1x2x1.data` enthält **152 statt 1216 Gerüstatome**. Ihre kleinste
periodische Ebenendistanz ist größer als 12 Å, sodass der 6-Å-Cutoff des
FLAMES-Inputs für diese **LP**-Zelle geometrisch zulässig ist. Die kleinere
Zelle ist zunächst ein Speichertest; sie ersetzt keine Zellgrößenprüfung für
Breathing oder Phasenstabilität. Nur ein Prozess soll die GPU belegen.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_module_d_mil53_flames_umof.py input_json_files/module_d_mil53_phase_screen/flames_polar_lp_memory_probe.json --device cuda
```

Nach bestandenem Probe-Lauf kann `flames_polar_lp.json` bei 5 und 7 bar genutzt
werden. `flames_mh_lp_smallcell.json` führt MH mit **derselben 152-Atom-Zelle**
und demselben Protokoll aus; nur so ist ein direkter MH/POLAR-Vergleich in der
kleinen Zelle sinnvoll. Der FLAMES-Runner protokolliert den PyTorch-GPU-Speicher
pro Hybridblock. Steigt der Bedarf mit der Beladung weiter oder scheitert schon
die Probe, ist `--device cpu` ein korrekter, aber vermutlich langsamer Fallback;
sonst ist eine GPU mit mehr Speicher nötig. Ein leeres CUDA-Cache allein
verkleinert den benötigten Modellgraphen nicht.

Eine kleine NP-Zelle wird erst nach einer geprüften NP-Geometrie und erneuter
Mindestabstandsprüfung vorbereitet. POLAR-Zahlen aus 152 Atomen dürfen nicht
direkt gegen MH-Ergebnisse aus 1216 Atomen als Architektur-Rangfolge gelesen
werden.

## Entscheidung nach dem ersten Seed

Beladung, Zellenlängen und -volumen sowie akzeptierte GCMC-Einfügungen und
-Löschungen über die Zeit auswerten. Ein 5-bar-NP-Wert nahe der NIST-Kurve und
ein höherer LP-Wert würden auf Phasenauswahl/Sampling als Hauptproblem deuten.
Wenn beide phasenfixierten klassischen Kurven zu hoch liegen, zuerst das
Gerüst–CO₂-Kreuzpotential prüfen. Ein Seed zeigt nur eine Tendenz; eine
quantitative Aussage benötigt danach längere stationäre Läufe und weitere Seeds.
