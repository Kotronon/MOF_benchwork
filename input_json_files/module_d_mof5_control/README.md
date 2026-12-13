# MOF-5/CO₂: starrer klassisch–FLAMES-Kontrolltest

Dieser Screeningtest verwendet die bereits abgeschlossene klassische
MOF-5-Rechnung unter `outputs/module_A_co2_isotherm/runs/tao2022_conventional_seed12345`
als Basis. Deren exakte 424-Atom-Gerüstdatei liegt kopiert unter
`data/module_d/mof5_control/irmof1_424_crafted_298K.data` (SHA-256:
`211eaba9f3c2747c7a810426dce65eb5e838330c857d004289393e5257278cf7`).
Die Zelle ist kubisch mit 25,832 Å Kantenlänge. Das CO₂-Molekül hat in
beiden Eingaben 1,16 Å C–O-Bindungslänge.

## Gleiche Vergleichsbedingungen

- 298,15 K; CO₂ bei 1 und 5 bar; Seed 12345.
- Identische starre Gerüstkoordinaten und Gerüstmasse (6158,936 amu).
- Peng–Robinson-Fugazitätskoeffizienten 0,9945440 und 0,9728694; die
  archivierten klassischen LAMMPS-Eingaben verwenden dieselben Werte.
- Absolute Aufnahme in mol CO₂ pro kg trockenes Gerüst. Die vorhandenen
  klassischen Mittelwerte sind 0,926176 und 5,833445 mol/kg.

Die Potentiale bleiben unterschiedlich: klassisch UFF/DDEC mit TraPPE-CO₂,
FLAMES mit uMOF-MH. Die Cutoffs (12,8 bzw. 6 Å) und die Stichprobenlängen
sind ebenfalls modell- bzw. laufabhängig. Der Test vergleicht daher die
**Vorhersagen** unter gleichen äußeren Bedingungen und derselben Geometrie;
er ist kein isolierter Vergleich der GCMC-Engines. Die NIST-TMMC-Referenz für
IRMOF-1 verwendet ein eigenes Kraftfeld bei 300 K und wird hier nicht als
direkte numerische Zielkurve verwendet.

## FLAMES auf dem Cluster

Eine GPU-Allokation mit dem vorhandenen FLAMES/MACE-Python verwenden. Zuerst
den günstigeren 1-bar-Fall und seine GPU-Speicherausgabe prüfen:

```bash
python3 scripts/run_module_d_mof5_control.py --dry-run
python3 scripts/run_module_d_mof5_control.py \
  --device cuda --pressure-bar 1 --skip-complete
```

Danach den 5-bar-Fall starten:

```bash
python3 scripts/run_module_d_mof5_control.py \
  --device cuda --pressure-bar 5 --skip-complete
```

Pro Fall sind 15 Blöcke à 1000 GCMC-Schritte und **keine MD-Schritte**
konfiguriert. Die ersten fünf Blockendwerte werden in der Auswertung
ausgeschlossen. Diese Blockendwerte sind ein kurzer Tendenztest und keine
unabhängigen Stichproben oder Konvergenzgarantie. Der Runner verwendet einen
eigenen Ausgabepfad und überschreibt keine früheren MOF-5-Läufe.

## Auswertung

Vor dem FLAMES-Lauf prüft der folgende Aufruf die archivierte klassische
Basis, die identische Struktur und die Fugazitäten:

```bash
python3 scripts/analyze_module_d_mof5_control.py --check
```

Nach beiden FLAMES-Fällen erzeugt derselbe Aufruf ohne `--check`
`reports/module_d_mof5_control_v1/comparison.json`:

```bash
python3 scripts/analyze_module_d_mof5_control.py
```

Die Auswertung verwendet den von FLAMES berichteten absoluten Mittelwert nach
seiner automatischen Equilibrierungsgrenze und führt die Blockendwerte 6–15
als groben Zusatzcheck auf. Beim bereits vorhandenen 1-bar-Lauf sind das
0,529181 mol/kg nach FLAMES-Auswertung (Equilibrierungsgrenze Schritt 6000)
gegenüber 0,926176 mol/kg klassisch; der 5-bar-FLAMES-Fall fehlt derzeit noch.
Eine Abweichung lässt sich wegen
der verschiedenen Potentiale und Stichprobenlängen nicht allein einer Engine
zuschreiben. Für eine genaue Ursachenanalyse folgen dann fixierte
Einzelpunktenergien derselben CO₂-Posen mit beiden Potentialen.
