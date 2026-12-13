# Module D: Detailed protocols and evidence

Companion to [the scientific module chapter](module_d.md). **The current screening and its documentation are complete; the technical workflow is only partly implemented, and the scientific targets are not validated.** This page summarizes the latest evidence first, then preserves dated procedures and historical run records. A historical status describes that run at the time and must not be read as today's overall status.

## Current outcome: screening completed

The general classical profile can prepare, run, and evaluate parameterized rigid and flexible LAMMPS MD/GCMC cases ([Ref. 1](../references.md#ref-lammps)). The MIL-53/CO₂ classical campaign and the separate YAFF screens produced documented screening data. FLAMES/uMOF-MH has been exercised on a rigid MOF-5 control at 1 bar; the 5-bar control is still missing ([Refs. 4, 9](../references.md#ref-flames)). The native MLIP execution path and the NbOFFIVE-1-Ni/water coupled paper profile remain gated. This is not a complete workflow for arbitrary flexible MOFs.

| Question | Current evidence | Status |
| --- | --- | --- |
| Stable CO₂-loaded NP phase? | CCDC 1004911 is a pressure-induced CP structure. Public loaded snapshots are useful starts, but the tested narrow snapshot did not converge to a stable state under uMOF-MH. | Not established |
| NP→LP breathing transition? | No opening in the coupled 5/7-bar YAFF pilot across two seeds; the 46-hour pressure-step test also found no confirmed jump. | Not confirmed |
| Reliable MIL-53 isotherm? | The 54-case, six-pressure classical campaign completed technically, but only 12 cases passed the short-window stationarity diagnostic. Coupled points cover only 5 and 7 bar and are short-run means. | Not established |
| Quantitative reference validation? | The NIST record does not specify adsorption basis or branch; model, temperature, or sampling differences remain in comparisons. | Limited |

The remaining scientific steps are to validate loaded NP/LP structures, establish flexible sampling that captures transitions and phase populations, extend sampling with independent starts/seeds and hysteresis checks, and compare against a clearly defined matched reference. The unfinished technical items include validating the MLIP adapter and potential coverage, implementing the water-paper execution path, and completing the MOF-5 5-bar FLAMES control.

![Coupled GCMC/NPT trajectories at 5 and 7 bar across two seeds. No opening was observed.](../../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/coupled_trajectories.png)

![Coupled short-run loadings and the NIST record. These points are not an equilibrium isotherm and the reference basis is unspecified.](../../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/coupled_isotherm_comparison.png)

![Diagnostic phase fractions inferred from the NIST record, not independently predicted.](../../reports/module_d_phase_mix_diagnostic_2026-12-07/mixture_diagnostic.png)

The exact run summaries are archived in the [coupled YAFF report](../../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/REPORT.md), the [46-hour YAFF report](../../outputs/module_D_mil53_co2/yaff_automatic_46h_v2/REPORT.md), the [phase-mixture diagnostic](../../reports/module_d_phase_mix_diagnostic_2026-12-07/mixture_diagnostic.json), and the [MOF-5 control README](../../input_json_files/module_d_mof5_control/README.md).

See [References](../references.md) for LAMMPS, CP2K, RASPA, and model citations.

The implementation lives in `modules/module_d/`. See
[module architecture](../architecture_modules.md) for file responsibilities.

## Scientific decision path

1. State whether the question concerns rigid-versus-flexible adsorption,
   framework dynamics, or a literature-profile analysis. These profiles have
   different execution boundaries and must not be presented as one completed
   workflow.
2. Select the corresponding structure, potential, water/gas model, ensemble,
   and reference conditions. Mark each setting as paper-derived, a project
   choice, or an implementation constraint, with its source where known.
3. Separate planning and technical checks from production calculations.
   For flexible runs, inspect both adsorption sampling and framework
   stationarity before interpreting loading differences.
4. State conclusions only for the runs and diagnostics completed. A prepared
   paper-profile plan or a technically completed pilot is not a validated
   reproduction or equilibrium result.

See the [shared scientific workflow](../scientific_workflow.md) for the common
evidence stages and the distinction between documented rationale and unknown
historical motivation.

The general profile supports already-parameterized material inputs through a
classical/MLIP potential interface. Classical LAMMPS NVT/NPT MD/GCMC is
executable for its supported inputs; MLIP execution remains gated. This is not
universal MOF parameterization. The dated commands and prepared campaign
instructions below describe their archived configurations, not the current
completion state.

The six-pressure MIL-53/CO₂ classical campaign has since completed 54 cases
(0.1–10 bar, three variants, three seeds, 800 cycles each). Twelve passed the
short-window stationarity diagnostic and 42 failed it; the campaign status is
`complete` with `validation_status: not_validated`. These means are screening
results, not an equilibrium isotherm. The full report is at
[`module_d_report.json`](../../outputs/module_D_mil53_co2/runs/classical_isotherm_6p_800cycles_v1/evaluation/module_d_report.json).

The [MIL-53 cluster pilot status and next checks](module_d_protocols.md#status-after-the-cluster-pilot-2026-11-14)
record nine technically complete runs, with only one passing the stationarity
diagnostic. Mean pilot loadings are 2.00 mol/kg (rigid), 2.03 mol/kg (flexible NVT)
and 1.46 mol/kg (flexible NPT); these are not established equilibrium values.
The [NPT control review](../../reports/module_d_npt_review_v2_2026-11-15/README.md)
now covers four complete 5.5 ps runs for one seed: CO₂/dry × 0.25/0.125 fs.
The dry framework also relaxes substantially (mean volume increase about 3.4–3.5%);
all four runs fail the RMSD stationarity diagnostic. Timestep convergence remains
unproven. Higher-precision CO₂ output was included in the subsequent longer
controls below; numerical validation and agreement across additional seeds remain open.

The subsequent [20 ps control review](../../reports/module_d_npt_relaxation_review_2026-11-16/README.md)
covers two complete LAMMPS runs at 0.25 fs with seed 12345. Mean volume changes
over 5–20 ps are +3.362% with CO₂ and +3.506% dry; mean CO₂ loading is
1.666 mol/kg. Both cases still fail the RMSD window diagnostic, and the CO₂
case also fails the loading diagnostic. Precise dumps retain linear CO₂ but
show pair-distance deviations up to 5.22×10⁻⁵ Å in saved frames. These remain
exploratory results. At the time of this November 2026 review, no FLAMES run
had been performed; a later rigid MOF-5 FLAMES control is now available at
1 bar, while its 5-bar case remains outstanding (see the [control
protocol](../../input_json_files/module_d_mof5_control/README.md)).

## NbOFFIVE-1-Ni water paper profile

The separate paper profile plans the NbOFFIVE-1-Ni (KAUST-7)/H2O comparison and evaluates
imported sorption-relaxation (SR) cycle measurements. It prepares an independent
workspace while Module A–C calculations continue. Both MD and GCMC target
LAMMPS; RASPA/gRASPA is not an execution dependency. It does **not** yet run
the coupled simulation, reproduce an isotherm, or validate a potential.

The selected starting point is Wang et al., *J. Phys. Chem. C* **130** (2026),
2833–2846 ([Ref. 21](../references.md#ref-flexible-mof-potential)).
The alternative MOF-5 entry in the progress report is deferred.

## Prepare the campaign

From the repository root, using the existing environment:

```bash
conda activate MOF_sim
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --dry-run
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --prepare
```

The default directory is
`outputs/module_D_nboffive_water/runs/planning_lammps_v1/`. The plan contains 60 cases:
10 relative-humidity points × 3 independent seeds × rigid/SR-NVT branches.
The rigid branch expects one GCMC summary per case; the flexible branch expects
100 SR cycle summaries per case. These are planned computations, not results.

The bundle contains:

- `module_d_plan.json`: conditions, cases, parameters, file hashes and outstanding prerequisites.
- `cases.csv`: stable case IDs and their thermodynamic conditions.
- `cycle_results.template.csv`: a header-only measurement schema.
- `upstream_reference/`: original, checksum-verified MOFAFF example inputs and their license.
- `README.txt`: import instructions and the current execution boundary.

All paths in the input JSON are resolved relative to the working directory,
consistent with the existing benchmark CLI. `--dry-run` creates no output.
Module D commands skip global registry regeneration, including when
`--skip-registry-update` is omitted. No command here downloads assets, installs
packages, trains a model, or starts MD/GCMC.

An existing directory is never overwritten, including with `--overwrite`.
To verify and reuse the same preparation:

```bash
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --prepare --resume
```

Resume compares the plan, asset hashes, archived upstream inputs and case table.
For changed settings or a new campaign, use a new run ID:

```bash
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --prepare --run-id planning_v2
```

## Current cluster entry point

For the paper profile, only preparation and imported-result analysis can currently be started on the
cluster. There is no working paper-profile production submission script. A scheduler
allocation cannot enable the missing simulation adapter.

Transfer the current repository files, including `data/module_d/`, to the cluster.
From that checkout, activate the project's Python environment (`MOF_sim` if
installed there) and run:

```bash
conda activate MOF_sim
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --dry-run
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --prepare --run-id cluster_lammps_v1
```

This creates `outputs/module_D_nboffive_water/runs/cluster_lammps_v1/`.
Use the same `--run-id cluster_lammps_v1` with `--prepare --resume` to verify
and reuse that bundle. Preparation needs no GPU or LAMMPS installation; use a
small CPU allocation if required by the cluster's login-node policy. No jobs
are submitted by these commands.

The earlier `planning_v1` bundle retains the old paper-engine plan. The new
LAMMPS plan uses a different run ID so that existing bundles remain immutable.

## Paper protocol and project choices

The paper profile's scope is the NVT branch at 300 K. Its coupled adapter, NPT,
mixtures and arbitrary structural-state ensembles are not implemented. Classical
NVT execution is provided separately by the general profile above.

| Parameter | Initial setting | Basis |
| --- | --- | --- |
| GCMC water model | Rigid four-site TIP4P | Paper §2.4 |
| Framework charges | DDEC06 | Paper §2.4–2.5; atom-resolved values still required |
| MD potential | DeePMD model trained across water loadings | Paper §3.4; checkpoint still required |
| MD per SR cycle | 1000 steps × 1 fs = 1 ps, NVT | Paper §2.3, §2.5 |
| Thermostat damping | 0.04 ps | Paper §2.3 |
| GCMC per SR cycle | 200,000 equilibration + 500,000 production steps | Paper §2.4–2.5 |
| SR iterations | 100 | Paper §2.5 |
| Discarded SR iterations | 0 | Paper average over all iterations |
| LJ cutoff | 9.7 Å | Original GCMC input / paper §2.4 |
| Electrostatics | Ewald, precision 1e-6 | Original GCMC input / paper §2.4 |
| Seeds | 12345, 23456, 34567 | Project replication choice |
| RH grid | 1, 2.5, 5, 7.5, 10, 20, 40, 60, 80, 100% | Project starting grid, not SI Table S2 |
| Stationarity windows | Last two non-overlapping windows of 10 cycles | Project diagnostic |
| Drift thresholds | 0.05 mol/kg uptake; 0.02 Å RMSD; 1% cell volume | Project diagnostic, not paper acceptance criteria |

The intended SR handoff is loaded structure → MLIP-MD → final framework and
water configuration → TIP4P geometry projection → classical GCMC → loaded
configuration for the next MD segment. Both framework and guest configuration
must be transferred with stable atom identities. Independently generated cases
must not inherit another RH point's final configuration without an explicit
continuation protocol.

The shared `simulation` block also receives legacy pipeline defaults during
normalization. Module D does not render those defaults as a flexible LAMMPS
potential. The intended implementation uses separate LAMMPS stages: DeePMD
for MD and classical TIP4P/UFF interactions for GCMC. Unit conversion must be
explicit: the original MD input uses `metal` units; the source gRASPA pressure
is in Pa, while LAMMPS `real` units use atm. Original gRASPA files remain
literature references only. The initial reference
structure is already a supercell; `[2, 2, 2]` describes its provenance and is
**not** an instruction to replicate that file again.

### Relative humidity and fugacity

Use RH as a fraction, e.g. `0.8` for 80%. The paper's TIP4P saturation pressure
at 300 K is 5197 Pa = 0.05197 bar, so `pressure_bar = RH * 0.05197`.
The experimental saturation reference is 3600 Pa = 0.036 bar; it must not be
substituted into the simulated reservoir. The current profile rejects other
temperatures and other water models because this conversion is specific to the
paper's parameterization. This is a reference conversion, not a validated
LAMMPS calibration. Reuse of the paper reservoir requires validation of the
LAMMPS water Hamiltonian, cutoff and tail-correction treatment.

The paper obtains the pressure-to-fugacity relation from TMMC. The planning
config leaves `reservoir.fugacities_bar` unset until that relation/SI Table S2 is
available. Pressure is never silently substituted for fugacity. Explicit
fugacities require one value per RH point and a `fugacity_source` citation.
Neither the upstream example's `Pressure` value nor its coefficient of one is
sufficient to reconstruct the complete experimental RH grid or reservoir table.

### Original inputs and unresolved assets

Original example files are retained under `data/module_d/mofaff_reference`,
from [MOFAFF](https://github.com/xwsci/mofaff), commit
`7c8ddb138b5cda0a53c55b38906261d998397e47`. `provenance.json` records SHA-256
checksums; the upstream BSD-3-Clause license is included. The example files are
reference material, not prepared executable cases.

The global LJ tail setting is `no`, but `force_field.def` explicitly overrides
`Ow Ow` to `truncated yes`. Thus the initial suspicion that the input omitted
water–water tails was incorrect. All pair overrides must be retained by the
future adapter.

The supplied `conf.lmp.initial` contains 1184 atoms. Using the upstream type
mapping and its count of 32 framework O atoms gives 96 water molecules in the
supercell (12 per cell for the stated 2×2×2 construction). Its structure and atom
ordering still require scientific validation against the intended starting
state; this count does not prove that it is the exact published optimized cell.

Required next inputs are represented explicitly in `benchmark.flexibility.assets`:

| Asset | Purpose and remaining work |
| --- | --- |
| `initial_structure` | Upstream hydrated supercell is present; validate exact provenance and atom mapping. |
| `rigid_framework_cif` | Obtain the intended rigid reference structure with consistent cell and atom identities. A guest-stripped hydrated structure is a different structural baseline from the dry optimized framework. |
| `charges` | Obtain the atom-resolved DDEC06 charges and map them to framework IDs. The zero framework charges in `pseudo_atoms.def` are not replacements; the example reads charges from CIF. |
| `mlip_model` | Select the variable-hydration DeePMD checkpoint used for SR. Do not substitute a dry-only or fixed-12-water model. |
| `mlip_validation` | Record model identity, element/type order, hydration and deformation coverage and validation evidence. File presence alone is not validation. |
| `experimental_reference` | Obtain numerical water uptake at 300 K with units, adsorption basis, RH definition and source. |
| `gcmc_parameters_validation` | Reconcile the complete force-field settings and reservoir conversion with the paper and SI. |

The paper links its model/data archives at
[Zenodo record 15750252](https://zenodo.org/records/15750252). The variable-loading
archive is `DP_NbOFFIVE-1-Ni-xH2O.zip` (published MD5
`f3dccedc2d4258dffd0f5aaca5fb914c`, about 2.5 GB). It has not been downloaded by
this preparation. The other archives target dry and fixed-hydration systems.
After retrieval, inspect checkpoint metadata and training coverage before use.

The future execution adapter must check LAMMPS with DeePMD, MC and the required
electrostatics support,
apply per-case seeds, check subprocess exit codes and preserve failure/restart
state. It must validate water geometry projection, charge mapping, guest counts,
cell transfer and units before a real short test. `--run-test` and
`--run-isotherm` currently fail explicitly, including with `--allow-unsupported`.
Module-C pure-gas transfer results do not validate this flexible water system.

The GCMC target is LAMMPS `fix gcmc` with full-system energy evaluation. Water
geometry and molecule IDs must remain consistent through insertion/deletion and
the MD/GCMC handoff. The paper's configurational-bias moves cannot be equated
with the native LAMMPS move set; sampling efficiency must be checked separately.
See the official [GCMC documentation](https://docs.lammps.org/fix_gcmc.html) and
[TIP4P guidance](https://docs.lammps.org/Howto_tip4p.html). The local capability
check found MC and Ewald support but no `pair_style deepmd`; the cluster build
must be checked independently. These are implementation prerequisites, not a
claim that the LAMMPS runner already exists.

## Analyze measured cycles

Create `cycle_results.csv` in the prepared directory using the template header.
Use the `case_id` values from `cases.csv`. Each case must have consecutive,
1-based cycle numbers; duplicate, unknown, skipped, excessive or non-finite
records are rejected. A partial prefix can be analyzed, but is reported as
partial and is excluded from the rigid/flexible comparison until complete.

Required columns are `case_id`, `cycle`, `uptake_mol_kg`,
`framework_rmsd_A`, and `cell_volume_A3`. Loading is absolute mol/kg of **dry
framework**, not kg of the hydrated system. Structural measurements refer to
framework atoms only. A rigid-case record should contain its measured loading,
zero framework displacement relative to its own reference, and its actual cell
volume; do not invent missing SR geometry measurements.

Optional fields are potential energy in eV, accessible pore volume in Å³,
a consistently defined linker angle change in degrees, and elapsed time in
seconds. Empty optional fields remain missing. Energy and pore-volume means
are reported only when measured for every retained cycle. Linker angles are
retained in the raw records; no linear average is formed across periodic angles.

```bash
python benchmark.py input_json_files/benchmark_module_d_nboffive_water.json --evaluate
```

The command uses the archived plan and writes `evaluation/module_d_report.json`
and `evaluation/rigid_vs_flexible.csv`. Raw measurements and the archived plan
are not modified. The comparisons pair the same RH and seed and report
`flexible - rigid`; relative change is undefined (`null`) for zero rigid uptake.
The stationarity result accompanies each comparison, including failed checks.

`structural_metrics` in `analysis/module_d_flexibility.py` computes framework
RMSD using minimum-image displacements in the reference cell, removes affine
cell deformation, and reports the cell-volume change separately. It does not
fit a rotation or remove global translation. Supply a stable framework atom
mapping; species equality cannot verify the order of identical elements.
Explicit four-atom linker definitions yield signed periodic dihedral changes.
Accessible pore volume requires a separate pore analysis and is never inferred
from cell volume.

A complete report means that all planned rows were imported. It does not mean
the simulation is equilibrated or the model validated. SR cycle standard
deviation is not a confidence interval for independent replicates. The two-window
check is only a stationarity diagnostic. Experimental-reference scoring,
replicate confidence intervals, plots, trajectory ingestion and simulation
execution remain future work.

## Fast checks

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest \
  tests.test_module_d_flexibility tests.test_module_registry -v
```

These checks use analytical structures and temporary measurement fixtures. They
launch no MD, GCMC or training jobs and do not create scientific benchmark data.


## Module D: general classical and MLIP profiles

Module D accepts arbitrary material names through `benchmark.flexibility.profile = "general"`.
It has a common potential definition, input archive and rigid/flexible analysis.
**This does not automatically parameterize arbitrary MOFs.** A CIF or an adsorption
Lennard-Jones table alone is insufficient for flexible classical MD.

| Capability | Current implementation |
| --- | --- |
| Classical flexible framework, fixed periodic cell | Executable native LAMMPS MD/GCMC, NVT |
| Neutral atomic guest | Executable, GCMC exchanges/moves and guest NVT |
| Neutral rigid molecular guest | Executable, GCMC exchanges and rigid-body NVT |
| Classical vs MLIP potential definitions | Common schema; separate run directories |
| MLIP execution | Blocked pending a tested native adapter and model coverage checks |
| Classical NPT with variable cell | Executable with explicit mechanical pressure; breathing is not established by execution |
| Mixtures, flexible guests, implicit TIP4P | Not supported by this general execution adapter |
| NbOFFIVE-1-Ni paper reproduction | Separate existing paper profile, still planning/analysis only |

The real-material [MIL-53(Al)/CO₂ cluster pilot](module_d_protocols.md#mil-53alco-classical-cluster-pilot-without-raspa) includes
published host parameters and an explicitly unvalidated CO₂ cross model.

### MIL-53/COF-5 anisotropic-stress source provenance

The upstream data archive accompanying Neirynck, Geerinckx, and Rogge,
“Challenges and best practices in modelling anisotropic stresses in soft
polymorphic materials,” *ACS Physical Chemistry Au* 6 (2026), 356–366,
([Ref. 34](../references.md#ref-neirynck)),
contains MIL-53(Al) 3×6×3 and COF-5 4×4×4 structures plus the corresponding
LAMMPS anisotropic-stress inputs and force-field tables. The paper's archive
README records LAMMPS feature release 4 February 2025 and YAFF 1.6.0 for
conversion of the original YAFF inputs. The archive data are licensed CC
BY-SA 4.0; preserve attribution and license terms when redistributing them.

This provenance applies to those upstream anisotropic-stress structures and
inputs. It does not by itself validate the separate MIL-53/CO₂ adsorption
pilot, its CO₂ cross interactions, or the NbOFFIVE water profile described
above.

NPT requires `md.cell_mode` (`aniso` or `tri`), `external_pressure_bar` and
`barostat_damping_ps`. It prepares rigid, flexible NVT and flexible NPT cases.
`aniso` changes lengths; `tri` also changes tilts. Guest rigid-body integration
precedes box changes; the barostat uses global pressure and dilates all atoms.

NVT allows framework atoms and linkers to move but keeps cell vectors fixed. It
cannot establish an adsorption-induced change of lattice volume or a breathing
transition. Broad material input support is therefore distinct from support for
every flexibility mechanism. No RASPA/gRASPA installation is needed.

## First verify the technical installation

The included example is an **invented bonded system, not a MOF force field or
scientific isotherm**. It exercises a charged, neutral framework and a neutral
rigid triatomic guest, long-range electrostatics, insertion/deletion and the
rigid/flexible comparison. Do not use its coefficients for a real material.

From the repository root, in an environment with Python and a `lmp` executable:

```bash
python benchmark.py input_json_files/benchmark_module_d_technical_demo.json --dry-run
python benchmark.py input_json_files/benchmark_module_d_technical_demo.json --prepare
python -m modules.module_d.general check --directory outputs/module_D_technical_demo/runs/classical_v1
python -m modules.module_d.general smoke --directory outputs/module_D_technical_demo/runs/classical_v1
python -m modules.module_d.general run --directory outputs/module_D_technical_demo/runs/classical_v1
python benchmark.py input_json_files/benchmark_module_d_technical_demo.json --evaluate
```

Run `smoke` and `run` inside a cluster allocation. These commands submit no jobs
and do not require a GPU. The initial tested implementation uses CPU LAMMPS;
GPU availability alone does not accelerate GCMC or guarantee adapter compatibility.
LAMMPS needs MC, MOLECULE and, for this example, KSPACE and RIGID support.
Local integration testing used LAMMPS 22 Jul 2025 Update 4.

`--command /path/to/lmp` selects another executable. It also accepts an argument
list for a launcher (for example `--command srun lmp`). Use the same command for
smoke and production. Scheduler account, partition and resources remain specific
to your cluster. Run the smoke test on the cluster build, even after local tests.

Alternatively, `benchmark.py CONFIG --run-test --resume` and then
`benchmark.py CONFIG --run-isotherm --resume` use `lmp` from PATH. `--resume`
verifies identical preparation; it is **not** checkpoint/RNG continuation.

## Supply a real material

Copy `input_json_files/benchmark_module_d_general_classical.template.json` and
replace its placeholders. Its missing assets intentionally prevent execution.
The listed styles/cutoff/exclusions are examples, not recommended universal
settings. All pair, bond, angle, dihedral and improper terms required by the
chosen force field must be defined, either in the data file or in the explicit
coefficient commands. Add the matching styles before reading data.

Required inputs:

1. `assets.initial_structure`: a **dry, neutral, already parameterized periodic
   LAMMPS data file**, `atom_style full`, with masses, charges and topology.
   Guest atom/bond/angle types and their masses/coefficients must already be
   reserved in the data file. Guest atom types must be separate from host types.
   The file is the complete simulation cell; no automatic replication occurs.
2. `potential`: `kind` (`classical` or `mlip`), name, parameter source, unit
   system (`real` or `metal`), `styles` before `read_data`, and `coefficients`
   afterwards. Supported commands are limited to force-field definitions; no
   arbitrary `run`, `fix`, `shell` or LAMMPS variable expansion is accepted here.
   Source files in `potential.files` are copied to `assets/potential/NAME`;
   coefficient commands must reference that bundle-relative location.
3. `guest`: a neutral atomic type, or a single rigid molecule template with
   explicit `Coords`, `Types` and `Charges` and matching `atoms_per_molecule`.
   Reserve per-atom topology through `extra_bond_per_atom`, etc., as needed.
   Rigid molecules require `intra_energy` in potential units and its source;
   establish that reference with the chosen exclusions/bonded terms rather than
   assuming it is zero. Implicit four-site TIP4P needs a separate adapter.
4. Temperature, positive pressures and **explicit fugacities**, with their
   source or a stated ideal-gas approximation. Pressure is never silently used
   as fugacity. The general profile uses pressure, not paper-specific humidity.
5. Sampling length, independent seeds and validation of the chosen force field
   for dry and loaded framework deformations. `assets.validation` can archive
   this evidence; presence of a file does not certify it.

`potential.units` controls all supplied force-field coefficients and guest
intramolecular energy. Conditions use bar/K; timestep is fs and thermostat
damping is ps. The runner converts pressure to atm for `real`, timestep to ps
for `metal`, and reported potential energy to eV. Uptake is absolute mol/kg of
the **dry framework**, obtained from guest count and host masses in the data.
Legacy normalized `simulation.forcefield`, cutoff and unit-cell defaults do not
generate this profile's potential; the explicit potential and data file do.

## Sampling and comparison

This is native **same-potential hybrid MD/GCMC**, not a reproduction of the paper's
alternating MLIP/classical sorption-relaxation procedure. A single LAMMPS process
retains the loaded configuration; the MC acceptance uses `full_energy`. All
branches start from the same dry cell and use the same potential, pressure,
fugacity, temperature, sampling length and guest treatment. The flexible branches integrate framework motion; only the NPT branch changes
the cell. The rigid branch still integrates guest MD.

For rigid molecular guests, native `fix gcmc ... rigid` requires
`move_attempts=0`. MD provides molecular translation and rotation; GCMC provides
insertion/deletion. This is not configurational-bias MC. See the official
[GCMC](https://docs.lammps.org/fix_gcmc.html) and
[rigid-body](https://docs.lammps.org/fix_rigid.html) documentation.

`hybrid.equilibration_steps` is followed by `sr_cycles` measurement blocks of
`hybrid.steps_per_cycle` MD steps. The legacy `sr_cycles` field is reused for
analysis compatibility; these are hybrid sampling blocks, not paper SR cycles.
Equilibration must be a multiple of block length, and block length a multiple
of exchange interval. Discarded blocks and stationarity diagnostics apply to
**both** rigid and flexible branches. Blocks can be correlated; no naive
confidence interval is computed from them.

Measurements are block means of uptake, framework RMSD, cell volume and potential
energy. RMSD is the mean of `sqrt(MSD)` using unwrapped host displacement with
center-of-mass drift removed, relative to the initial dry geometry. This differs
from the separate minimum-image `structural_metrics` helper. The report records
the convention. In NPT this includes affine cell strain; `cell_history.txt`
separately records cell lengths, tilts and pressure tensor components in native
LAMMPS units. See [LAMMPS MSD](https://docs.lammps.org/compute_msd.html).

`mc_attempts.txt` stores cumulative attempted/accepted MC counts. Trajectories
include IDs, molecule IDs, types, charges and image flags. Final data and binary
restart files are saved for inspection; automatic continuation is not implemented.

Optional `flexibility.trajectory` accepts `interval_steps` and `precision_digits`
(1–17). Without this block, the original block-length dump interval and default
LAMMPS text precision are retained. The MIL-53 isotherm input uses 16 significant
digits and a trajectory frame every 1000 steps (0.25 ps).

## Archives, gates and outputs

Preparation copies declared assets and writes a SHA-256 manifest. Execution
verifies the archive and does not depend on the original source paths; transfer
the bundle plus the current repository runner to the cluster. Existing bundles,
partial runs and results are never overwritten. After a failed run, keep its
logs and choose a fresh `output.run_id` for a corrected configuration.

`check` returns a nonzero exit code for a blocked profile. It checks archived
inputs and declared capabilities, not the physical validity of a potential.
`smoke` performs short rigid and flexible runs at the first pressure/seed and
writes only under `smoke/`. It is not a convergence study or a test of every
loading. `run` requires a passing smoke test of the same bundle, runner code
and LAMMPS build description. Production runs all planned cases sequentially.
Use separate bundles/jobs for independent materials or potential profiles.

The [MIL-53 full isotherm guide](module_d_protocols.md#archived-protocol-prepared-six-pressure-mil-53-al-co2-campaign) also provides
a direct runner for the existing repository checkout: `all --directory DIR`
processes the independent cases sequentially and reuses verified complete cases.
`case --directory DIR --case-index N` runs one selected case. Cases use relative
links to shared campaign assets. `collect --directory DIR` requires all planned
cases and forms the paired rigid/flexible comparison afterwards; `all` performs
this collection automatically on completion.

Results are under `results/CASE_ID/`; completed campaign measurements become
`cycle_results.csv`. `--evaluate` writes `evaluation/module_d_report.json` and
`rigid_vs_flexible.csv`, including pressure, variant and stationarity of both
branches. Completion and passing stationarity do not prove physical validation
or equilibration. All current reports retain `validation_status=not_validated`.

## MLIP extension

`input_json_files/benchmark_module_d_general_mlip.template.json` demonstrates the
same interface for a future MLIP backend. Element/type mapping, checkpoint,
framework/gas interactions, changing guest number, deformation and (for NPT)
stress must be validated for each model. Arbitrarily combining classical MD and
MLIP GCMC is not enabled. At present, MLIP profiles can be prepared and their
imported measurements analyzed; executing them raises an explicit blocker.

## Re-run tests

```bash
python -m unittest tests.test_module_d_flexibility tests.test_module_d_general
MODULE_D_LAMMPS=/path/to/lmp python -m unittest tests.test_module_d_general
```

The opt-in integration test runs atomic `real`, molecular `real` and atomic
`metal` cases through preparation, smoke, production and evaluation. These are
technical fixtures and must not be interpreted as MOF validation.


## MIL-53(Al)/CO₂: classical cluster pilot without RASPA

This package runs three comparisons using the same potential: a rigid
framework, a flexible framework at fixed cell (NVT), and a flexible framework
with a deformable cell (NPT, `tri`). It contains 1216 framework atoms, runs at
300 K, uses 1 bar CO₂ with the explicit approximation f=p, and applies 1 bar
mechanical external pressure. Three seeds produce nine cases. Each case has a
2000-step warm-up and 20 blocks of 1000 steps at 0.25 fs, for 5.5 ps total.
The first four measurement blocks are discarded.
**This is a technical pilot, not a converged isotherm or confirmed breathing
transition.** The full pilot duration has not been validated locally.

## Status after the cluster pilot (2026-11-14)

All nine runs are technically complete, but eight of nine still fail the
stationarity test. The locally imported results are under
`reports/module_d_mil53_cluster_pilot_v3/`; the authoritative record is
`evaluation/module_d_report.json` with `status: complete` and
`validation_status: not_validated`.

| Variant | Mean CO₂ loading | Stationarity passed |
| --- | --- | --- |
| Rigid framework | 2.00 mol/kg | 1/3 seeds |
| Flexible, NVT | 2.03 mol/kg | 0/3 seeds |
| Flexible, NPT | 1.46 mol/kg | 0/3 seeds |

The loadings are unweighted means of the three seed means after discarding the
first four blocks. They are preliminary pilot values, not established
equilibrium values. The one passed stationarity test alone does not establish
equilibrium. Exchange statistics include accepted CO₂ insertions and deletions
in every case.

In the NPT branch, the mean volume of retained blocks is about 3.3% higher than
that of the initial cell, while the cell shape continues to change. This does
not establish a breathing transition. The small CO₂ geometry deviation noted
in the pilot remains an open numerical issue; the maximum deviation of
0.0001181 Å reported below comes from the shorter local test and is not a new
maximum measured for the full cluster pilot.

The following checks were planned after the pilot (see below for results as of
2026-11-15):

1. **NPT timestep comparison:** compare 0.25 fs with 0.125 fs at the same
   physical duration, seeds, initial conditions, and damping times in ps. At
   the smaller timestep, double the warm-up and steps per block (4000 and 2000),
   and double the exchange interval (40 instead of 20 steps). This preserves
   the 5.5 ps total duration and five MC exchange attempts every 5 fs. Compare
   CO₂ bond lengths and O–C–O angles, cell lengths, tilt factors, volume,
   temperature, pressure tensor, and exchange statistics. Output time series at
   equal time intervals; account for thermostat and barostat coupling when
   assessing energy traces.
2. **Dry NPT control:** test the same initial structure without CO₂ or GCMC at
   the same two timesteps and physical duration. This can show how much cell
   relaxation occurs in the unloaded framework.
3. **Then extend selectively:** after assessing numerical behavior, plan a
   longer warm-up and measurement for all three variants; recheck loading and
   structural stationarity and agreement across independent seeds. Preserve
   existing results and bundles as the pilot record.

### Numerical check results (2026-11-15)

For seed 12345, the CO₂/dry × 0.25/0.125 fs cases are now technically complete,
each with 5.5 ps and 20 measurement blocks. CO₂ results are in
`reports/module_d_npt_checks_return_v1/`; dry results are in
`reports/module_d_npt_checks_return_v2/`. The CO₂ directories in v2 contain
inputs only. The checked input and asset hashes match.

Across measurement blocks 5–20, mean volume increases relative to the initial
cell are +3.487% and +3.401% for the dry cases, and +3.289% and +3.226% with CO₂
(at 0.25/0.125 fs, respectively). Substantial cell relaxation therefore also
occurs without CO₂. All four runs fail the RMSD stationarity threshold; the
CO₂ case at 0.125 fs also fails the loading threshold. Equilibrium and timestep
convergence are still not established.

The maximum CO₂ pair-distance error in the final configurations is about
1.9×10⁻⁵ Å at both timesteps. Across the 21 dump frames per run, it is about
1.2×10⁻⁴ Å; these values are limited by rounded coordinate output. Geometry
checks therefore need higher output precision and denser sampling, which can
be included in the next, longer exploratory run. Table warnings and energy
conservation remain separate open checks for numerical validation. Additional
seeds will then be needed for a robust comparison.

Full analysis, sources, and time series: [NPT check report v2](../../reports/module_d_npt_review_v2_2026-11-15/README.md).

### Results of the longer checks (2026-11-16)

Both cases in `reports/module_d_npt_relaxation_20ps_return_v1/` are technically
complete (20 ps, 60 measurement blocks and 301 precise dump frames each). All
input and asset hashes match the prepared package. Over 5–20 ps, mean volume
increases by +3.362% with CO₂ and +3.506% in the dry case. Mean CO₂ loading is
1.666 mol/kg; the three 5-ps windows yield 1.551, 1.606, and 1.841 mol/kg.
These are still not confirmed equilibrium values. Both cases fail the previous
RMSD window test, and the CO₂ case also fails the loading threshold; longer
comparison windows do not pass either.

The precise CO₂ dumps show nearly linear molecules, but small pair-distance
deviations of up to 5.22×10⁻⁵ Å in the saved frames. Strict geometry
preservation and timestep convergence are therefore not confirmed. These are
LAMMPS results; at the date of this review no FLAMES run had yet been
performed. Values,
limitations, and time series are in the [20-ps check report](../../reports/module_d_npt_relaxation_review_2026-11-16/README.md).

### Preparing the two 20-ps runs

The prepared package
[`reports/module_d_npt_relaxation_20ps_v1/`](../../reports/module_d_npt_relaxation_20ps_v1/README.md)
contains dry and CO₂ cases with seed 12345 and a 0.25 fs timestep: 5 ps warm-up
and 15 ps observation. Both restart from the original structure. This does not
confirm timestep convergence; 20 ps is a chosen exploratory duration, not a
guaranteed equilibration time. More precise dumps (`%.16g`) are written every
0.05 ps after warm-up. Transfer, launch, and result-return commands are in the
package README.

`prepare` also supports `--timesteps-fs`, `--warmup-ps`,
`--measurement-ps`, `--dump-interval-ps`, and `--precise-dump`.
Without these options, the existing four 5.5-ps inputs remain unchanged.

### Run the numerical checks

`scripts/module_d_npt_checks.py` prepares four independent runs from the
completed v3 NPT inputs: CO₂/dry × 0.25/0.125 fs. Seed 12345 is used by default
for the first numerical comparison. Each run starts from the archived dry
initial structure; CO₂ is inserted by GCMC in the CO₂ branches. The dry
branches use neither GCMC nor the CO₂ rigid-body integrator. All four runs
cover 5.5 ps.

Locally, from the repository:

```bash
rsync -avP scripts/module_d_npt_checks.py USER@CLUSTER:/home/USER/MOF_benchwork/reports/
```

On the cluster, from the previously extracted pilot directory:

```bash
cd /home/USER/MOF_benchwork/reports/module_d_mil53_co2_pilot_v3
python3 ../module_d_npt_checks.py prepare --pilot campaign --directory ../module_d_npt_checks_v1
```

Run inside a CPU allocation with the already checked YAFF LAMMPS build:

```bash
python3 ../module_d_npt_checks.py run --directory ../module_d_npt_checks_v1 --command /home/USER/lammps-stable_22Jul2025_update4/src/lmp_serial
```

The script runs the four cases sequentially and submits no scheduler jobs.
`prepare` refuses existing target directories. `run` skips cases that already
succeeded and refuses to overwrite incomplete attempts. To prepare all three
seeds, add `--seeds 12345 23456 34567` and use a new target directory; this
creates twelve runs.

Each case contains `console.log`, `cell_history.txt`, `measurements.txt`,
`trajectory.lammpstrj`, and `final.data`; only CO₂ branches write
`mc_attempts.txt`. `completed.json` confirms technical execution only. The
script does not automatically assess geometry errors or stationarity. For
comparison, physical time in fs is the step index multiplied by 0.25 or 0.125,
respectively.

## Transfer to the cluster

Locally, from the project directory:

```bash
rsync -avP reports/module_d_mil53_co2_pilot_v3.tar.gz reports/module_d_mil53_co2_pilot_v3.tar.gz.sha256 USER@CLUSTER:/home/USER/MOF_benchwork/reports/
```

On the cluster:

```bash
cd /home/USER/MOF_benchwork/reports
sha256sum -c module_d_mil53_co2_pilot_v3.tar.gz.sha256
tar -xzf module_d_mil53_co2_pilot_v3.tar.gz
cd module_d_mil53_co2_pilot_v3
python3 run_mil53.py check --command lmp
```

Python ≥3.10 is sufficient; no additional Python packages are needed. `check`
verifies checksums and required LAMMPS styles without starting a simulation.
YAFF is required for `mm3`, `cross`, and `distharm`. Passing a synthetic Module
D test does not prove that these styles are available in your LAMMPS build.

First, inside a CPU allocation:

```bash
python3 run_mil53.py smoke --command lmp
```

Only after `PASS`, start the pilot in the same extracted working copy:

```bash
python3 run_mil53.py pilot --command lmp
```

An explicit path also works, for example
`--command /home/USER/lammps-stable_22Jul2025_update4/src/lmp_serial`.
The command list must be identical for smoke and pilot. The locally checked run
uses one CPU process. GPU acceleration and multiple MPI ranks have not been
checked for this potential; a GPU is not required. The commands submit no
scheduler jobs; choose an account/partition according to cluster rules. Logs
and partial results are retained; a failed run cannot simply write again to
the same results directory. For a new attempt, extract the archive into a new
parent directory, never over existing results. Automatic resume is not
currently available.

## If YAFF is missing

Build a separate CPU LAMMPS in the user directory; the existing installation
will remain intact. This requires a C++ compiler, make, curl, and tar; network
access is needed only for the download. The following commands assume the
target directory does not already exist:

```bash
cd "$HOME"
curl -L --fail -o lammps-stable_22Jul2025_update4.tar.gz https://codeload.github.com/lammps/lammps/tar.gz/refs/tags/stable_22Jul2025_update4
echo '411088d9c03339e025f6a975e0a5741bb9e3f351cc39eda220ab22ac318fe2fb  lammps-stable_22Jul2025_update4.tar.gz' | sha256sum -c -
tar -xzf lammps-stable_22Jul2025_update4.tar.gz
cd lammps-stable_22Jul2025_update4/src
make yes-molecule yes-kspace yes-rigid yes-mc yes-yaff yes-extra-molecule
make serial -j4
```

If the checksum differs, do not proceed. Then run `check`, `smoke`, and `pilot`
from the pilot directory using the full path to `lmp_serial`.

## Model provenance and limitations

The framework force field and initial geometry are unchanged from
Neirynck, Geerinckx, and Rogge (2026) ([Ref. 34](../references.md#ref-neirynck)),
[Author repository](https://github.com/SvenRogge/supporting-info), Commit
`12ac39727f750a2ea12b22d1de18b62b7fc57715`. Originals, checksums, and
provenance are in `source_reference/`. License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
including the derived parameter files; see `ATTRIBUTION.txt`.

CO₂ uses TraPPE parameters from Potoff and Siepmann ([Ref. 35](../references.md#ref-trappe)).
**The framework–CO₂ cross interactions are a project adaptation, not a
published, validated complete potential for MIL-53/CO₂.** MM3 framework radii
are mapped to LJ minimum positions and mixed using Lorentz–Berthelot; the
mapping was adopted from a MIL-53/water study ([Ref. 36](../references.md#ref-mil53-water))
and applied here to CO₂. Gaussian framework charges receive a correction
relative to the guest's point charges. Details and all cross parameters are in
`campaign/assets/validation` (JSON, explicitly `not_validated`).

The three rigid CO₂ atoms are connected by three zero-energy exclusion bonds
to exclude all intramolecular pair energies. Their geometry requires
`rigid/nvt/small`. The host retains its published exclusion rules. `reinit no`
preserves internal rigid-body definitions between warm-up and measurement.
With native NPT cell scaling, however, the reported CO₂ distances in the local
1000-step test still differ from the template by up to 0.0001181 Å; in the two
fixed-cell branches the deviation is below 3×10⁻¹⁴ Å. This is not strict
preservation of the reported NPT coordinates. Timestep dependence and effects
on MC energies still need to be checked before scientific use; the package
does not correct coordinates afterward. Tabulated potentials have no
analytical tail correction here; MC rejects overlaps below 0.75 Å. The
published tables are used unchanged. LAMMPS reports energy/force consistency
warnings, especially in the distance column of `eibonded.table`, which is
rounded to four decimal places. These warnings are documented but have not
been fully assessed physically. The logs also contain warnings about image
flags and GCMC neighbor exclusions; the original periodically connected host
topology was not rewritten. The initial structure is the published dry
structure, with no additional minimization or prior equilibration. Comparison
with the unchanged source input gives the same dry initial energy and pressure;
the pressure is about 38183 atm and has not yet equilibrated to 1 bar.

Reliable adsorption or breathing claims still require, in particular,
validation of cross interactions, checks of the tables and energy conservation,
pore-phase stability and free energies, cell-size and timestep studies,
sufficient equilibration, exchange statistics, and repeated transitions. The
pilot duration and a changed cell volume do not meet these requirements.

## Read the results

`campaign/results/status.json` records the run status.
`campaign/evaluation/module_d_report.json` and `rigid_vs_flexible.csv` contain
the analysis. Each case has `console.log`, `measurements.txt`,
`mc_attempts.txt` (cumulative attempts/acceptances), `cell_history.txt`, the
trajectory, `final.data`, and restart. Cell lengths are in Å and cell stresses
in atm (`units real`). For NPT, RMSD includes affine cell deformation; it is
not a pure measure of internal linker motion. Stationarity over short blocks
does not prove equilibration.


## Archived protocol: prepared six-pressure MIL-53-Al-CO2 campaign

This section records the configuration and commands for a prepared short
campaign. It is not the 800-cycle campaign summarized above and does not change
the current outcome status. Use its paths and commands only when reproducing
that archived configuration.

The executable input is
[`benchmark_module_d_mil53_co2_isotherm.json`](../../input_json_files/benchmark_module_d_mil53_co2_isotherm.json).
It uses the classical LAMMPS model already in use.

| Setting | Value |
| --- | --- |
| Temperature | 300 K |
| CO₂ pressure points | 0.1; 0.5; 1; 2; 5; 10 bar |
| Variants | Rigid framework, flexible NVT, flexible NPT (`tri`) |
| Seeds | 12345, 23456, 34567 |
| Scope | 54 independent cases |
| Timestep | 0.25 fs |
| Warm-up per case | 3000 steps = 0.75 ps |
| Observation per case | 800 × 100 steps = 20 ps |
| Output | Measurement blocks every 0.025 ps; trajectory every 0.25 ps, coordinates at 16 significant digits |
| Diagnostic window | Last two windows of 10 blocks each = 0.25 ps each |
| Mechanical NPT external pressure | Fixed at 1 bar, independent of CO₂ reservoir pressure |
| Gas reservoir | Explicit Peng–Robinson fugacities at 300 K, gas root |

The planned short sampling budget is 0.75 + 20 ps; it is not a guaranteed
equilibration duration. Each case starts independently from the same original
dry structure. No loading is carried over from a previous pressure point. This
is an isotherm campaign with independent starting points; it does not include
an adsorption/desorption hysteresis protocol. The previous 20-ps results are
retained as a reference and are not treated as established equilibrium cases.

Gas fugacities were calculated with `pipeline.eos.mixture_fugacities`; the
equation, root, and CO₂ constants are documented in the JSON. At 1 bar,
f ≈ 0.99465 bar; at 10 bar, f ≈ 9.4710 bar. This replaces the old pilot's
explicit ideal approximation f=p. This gas EOS is not a calibration of the
TraPPE model. Framework–CO₂ cross interactions and potential validation retain
their existing project status.

The LAMMPS input specifies gas pressure and fugacity coefficient separately,
see [LAMMPS GCMC](https://docs.lammps.org/fix_gcmc.html). The higher coordinate
precision uses
[`dump_modify ... format float`](https://docs.lammps.org/dump_modify.html).

## Launch directly from the existing checkout

The JSON remains under `input_json_files/`, and the code stays in the existing
repository. No distribution archives are created. Preparation places parameter
files and checksums in the results directory once; all individual jobs use
relative links to these shared parameters. Existing results are retained.

From the local repository root, transfer only the required changed files:

```bash
rsync -avP --relative input_json_files/benchmark_module_d_mil53_co2_isotherm.json scripts/run_module_d_mil53.py modules/registry.py modules/module_d/__init__.py modules/module_d/flexibility.py modules/module_d/general.py modules/module_d/mil53.py pipeline/planning.py pipeline/prepare.py pipeline/materialization.py analysis/module_d_flexibility.py USER@CLUSTER:/home/USER/MOF_benchwork/
```

Prepare on the cluster from the existing checkout:

```bash
cd /home/USER/MOF_benchwork
conda activate MOF_sim
python benchmark.py input_json_files/benchmark_module_d_mil53_co2_isotherm.json --prepare
```

The new results directory is
`outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1/`.
The JSON points to existing force-field files under
`data/module_d/mil53_co2_pilot/`; as with the previous pilot, these must be
present in the cluster checkout. Preparation requires the existing project
environment. Prepared individual jobs run with Python 3.10 or later using the
standard library and the already checked YAFF LAMMPS build.

Check the installation and inputs inside an existing interactive CPU allocation:

```bash
python3 scripts/run_module_d_mil53.py check --directory outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1 --command /home/USER/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Then start all 54 cases sequentially in this CPU allocation:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 scripts/run_module_d_mil53.py all --directory outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1 --command /home/USER/lammps-stable_22Jul2025_update4/src/lmp_serial
```

The command runs a short smoke test before each full case. It runs in the
foreground and submits no scheduler jobs. After an interruption, fully
completed cases are detected and skipped; a case interrupted while running is
retained and must be prepared again in a new results directory. To run
individual cases, indices 1–54 correspond to the data rows in `cases.csv`:

```bash
python3 scripts/run_module_d_mil53.py case --directory outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1 --case-index 1 --command /home/USER/lammps-stable_22Jul2025_update4/src/lmp_serial
```

Results are under `jobs/CASE_ID/` in the results directory. Assets are stored
once under `assets/`; cases use relative links to them.

## Retrieve and analyze results

After all cases finish, retrieve them from the cluster and analyze locally:

```bash
rsync -avP USER@CLUSTER:/home/USER/MOF_benchwork/outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1/ outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1/
python3 scripts/run_module_d_mil53.py collect --directory outputs/module_D_mil53_co2/runs/classical_isotherm_short_6p_v1
```

The collector checks for complete cases and unchanged plans. It creates
`cycle_results.csv`, `evaluation/module_d_report.json`, and
`evaluation/rigid_vs_flexible.csv` in the results directory. The raw data import
contains 43200 measurement blocks. The merged CSV is not overwritten. Failed
stationarity diagnostics remain visible; the validation status remains
`not_validated`. Automatic isotherm plots are not part of this runner.
