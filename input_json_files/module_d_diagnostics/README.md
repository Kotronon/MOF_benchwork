# Modul D: Öffnung und CO₂-Einzelpunktenergien

## 1. Gerüstöffnung

`scripts/prepare_module_d_opening_probe.py` erzeugt fünf **unrelaxierte,
explorative** NP→LP-Geometrien (0, 25, 50, 75, 100 %) mit unveränderter
QuickFF-Topologie und Koeffizienten. Die Eingaben liegen in
`outputs/module_D_mil53_co2/opening_probe_v1/`. Interpolierte Geometrien
sind keine validierten physikalischen Phasen.

Auf dem Cluster zunächst die Energien und Kräfte der festen Geometrien
prüfen. Der vorhandene LAMMPS-Pfad kann als zweites Argument dienen:

```bash
bash scripts/run_module_d_diagnostics.sh opening-singlepoints \
  /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

In den fünf `open_*_singlepoint.log`-Dateien `pe`, `fmax`, `fnorm`,
Drucktensor, Warnungen und die Energieform entlang des Pfads prüfen.
Energien unter verschiedenen festen Volumina sind keine freien Energien.
Nur wenn die Zwischenzellen numerisch plausibel sind, die Atome bei
festen 25-%- und 50-%-Zellen relaxieren:

```bash
bash scripts/run_module_d_diagnostics.sh opening-minimize \
  /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Diese Minimierung hält die Zelle fest; sie zeigt weder Phasenstabilität
noch das CO₂-Gleichgewicht. Endkräfte, Stoppgrund, Bindungslängen,
Spannungen und Volumen prüfen. Eine Struktur erst nach dieser Prüfung für
einen kurzen CO₂-Einfügetest verwenden; `np_validated.data` wird durch
diese Vorbereitung nicht gesetzt.

**Stand nach den ersten Logs:** 25 % und 50 % stoppten jeweils am Limit
von 2000 Iterationen (`fmax` 0,0811 bzw. 0,3986 kcal/mol/Å). Die
Fortsetzung verwendet die ausgegebenen Koordinaten und setzt die
originalen QuickFF-Koeffizienten wieder ein. Sie läuft getrennt in
`open_025_continue.log` und `open_050_continue.log`; die ersten Logs
bleiben erhalten:

```bash
bash scripts/run_module_d_diagnostics.sh opening-continue \
  /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Auch ein konvergierter Atomkraftwert bei fester Zelle würde die hohen
Spannungen nicht beseitigen. Vor GCMC muss die Zellmechanik separat
geprüft werden.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

## 2. Gleiche CO₂-Posen, zwei Potentiale

`scripts/prepare_module_d_pose_energy.py` erzeugt für vier archivierte
Gerüst+CO₂-Posen LAMMPS-Eingaben unter
`outputs/module_D_mil53_co2/pose_energy_classical_v1/`. Das klassische
Interaktionssignal ist die direkte Gerüst–Gast-Kreuzenergie aus Paar- und
langreichweitigem Coulomb-Anteil (`compute group/group`). Es wird keine
Gast- oder Gerüst-Relaxation ausgeführt.

```bash
bash scripts/run_module_d_diagnostics.sh classical-poses \
  /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Im Cluster-Python mit MACE und uMOF-MH dieselben Posen auswerten. Das
Programm lädt das Modell einmal und berechnet je Pose
`E(Gerüst+CO₂) − E(Gerüst) − E(CO₂)` in identischer periodischer Zelle:

```bash
python3 scripts/run_module_d_pose_energy_mh.py --dry-run
python3 scripts/run_module_d_pose_energy_mh.py --device cuda
```

Danach die vier Paarungen auswerten:

```bash
python3 scripts/analyze_module_d_pose_energy.py
```

Die Ausgabe steht unter
`reports/module_d_cause_audit_2026-11-23/pose_energy_comparison.json`.
Ein großer Unterschied deutet auf unterschiedliche Gerüst–Gast-Energien,
beweist jedoch nicht, welches Modell experimentell richtiger ist. Die
Posen stammen aus beladenen MH-Endstrukturen und bilden keine unabhängige
DFT-Referenz. Auch eine gute Übereinstimmung an vier Posen würde eine
Isotherme oder den Phasenübergang nicht validieren.

### Unabhängig aus klassischen LP-Läufen gewählte Posen

Die erste Vierergruppe stammt aus MH-Endstrukturen. Als Gegencheck wählt
`scripts/prepare_module_d_classical_selected_poses.py` je eine gerüstnahe
und eine mittlere CO₂-Lage aus den fertigen klassischen LP-Endzuständen
bei 5 und 7 bar. Die Auswahl und ihre Quellen stehen in
`reports/module_d_cause_audit_2026-11-23/energy_poses_classical_selected/manifest.json`.
Die vier klassischen Kreuzenergien laufen in einem neuen Ausgabeordner:

```bash
bash scripts/run_module_d_diagnostics.sh classical-selected-poses \
  /home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Die gleichen vier Posen anschließend mit MH auswerten:

```bash
python3 scripts/run_module_d_pose_energy_mh.py \
  --poses reports/module_d_cause_audit_2026-11-23/energy_poses_classical_selected \
  --output reports/module_d_cause_audit_2026-11-23/pose_energy_classical_selected_mh.json \
  --device cuda
```

Der Paarvergleich benutzt die neuen Pfade explizit:

```bash
python3 scripts/analyze_module_d_pose_energy.py \
  --classical outputs/module_D_mil53_co2/pose_energy_classical_selected_v1 \
  --mh reports/module_d_cause_audit_2026-11-23/pose_energy_classical_selected_mh.json \
  --output reports/module_d_cause_audit_2026-11-23/pose_energy_classical_selected_comparison.json
```

Diese Posen sind von MH unabhängig ausgewählt, stammen aber weiterhin
aus einem einzelnen klassischen Endzustand je Druck. Sie sind daher ein
Gegencheck der Ortsabhängigkeit und noch keine repräsentative
Adsorptionsensemble-Auswertung.
