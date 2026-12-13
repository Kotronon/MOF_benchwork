# Public MIL-53(Al)/CO2 simulation snapshots

Source: Konstantin Stracke and Jack D. Evans, *Investigating the
Temperature-Induced Expansion of MIL-53 under Different Gas Environments
Using Molecular Simulations*, J. Phys. Chem. C (2025),
DOI [10.1021/acs.jpcc.4c06893](https://doi.org/10.1021/acs.jpcc.4c06893).
The associated data and code are from
[Zenodo record 14241826](https://zenodo.org/records/14241826), licensed
CC BY 4.0. The source `archive.zip` has MD5
`409d5ce37fda14ae2bbde4db33d3abd4`.

The four `300K/*.cif` files are **simulated configurations**, not experimental
CO2-loaded crystal structures. Each has 912 MIL-53(Al) host atoms, equivalent
to twelve Al4C32H20O20 cells. The guest counts are 16, 38, 72 and 94 CO2,
respectively, from narrow to open volumes. Full checksums, cell volumes,
bond geometry and host–guest clearances are in
`reports/module_d_stracke_reference_2026-12-02/audit.json`.

The source `V_1362_37.cif` has 48 Al sites written with the atom type `*`
by Open Babel. Its original bytes are preserved. The separate
`derived/V_1362_37_Al_fixed.cif` replaces those 48 unknown type labels
with `Al` so the file can be parsed. No coordinates or cell values change.

`source_model/` contains the publicly distributed Yaff start files,
force-field parameters and MC/MD Python files needed to inspect the model.
In `MOF_sim`, Yaff 1.6.0 and molmod now import with a local runtime alias for
the removed `scipy.random` name. The published force field evaluates all four
snapshots; see `reports/module_d_stracke_yaff_2026-12-06/`. Native Yaff MD
also runs without the missing compiled `wrapper_ewald` and
`wrapper_forceparts` modules. The original MC/MD program itself remains
unrunnable: those wrappers are absent from both this environment and the
verified public ZIP. Its insertion call additionally passes three arguments
to the two-argument `random_ads` function, and its insertion-rejection counter
is never initialized.

The distributed CO2 example uses `vol_constraint=True` in its barostat, which
holds volume fixed. The local native-Yaff smoke test explicitly uses
`vol_constraint=False` so the cell can change volume. Its 20 steps per state
are only an integrator check, not a phase-stability result.
The source CO2 charges are +0.6512/-0.3256 e; this project's TraPPE-CO2
uses +0.7/-0.35 e. Its host–guest potential also differs. No source result
should be attributed to the project's QuickFF/TraPPE model without rerunning
that model.

To reproduce the extraction and geometry audit from the original ZIP:

```bash
/home/ge64zuq/miniforge3/envs/MOF_sim/bin/python3 \
  scripts/audit_module_d_stracke_archive.py /path/to/archive.zip
```
