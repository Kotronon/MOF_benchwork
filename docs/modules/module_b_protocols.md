# Module B: Detailed protocols and historical evidence

Companion to [the scientific module chapter](module_b.md). This appendix preserves detailed procedures and dated development evidence. Historical statuses and commands are not assertions of current completion; use the archived configuration and environment for the particular run. 

See [References](../references.md) for simulation-software and adsorption-data citations.

The implementation lives in `modules/module_b/`. For file ownership and import
paths, see [module architecture](../architecture_modules.md). Detailed protocols
are in the [general campaign guide](module_b_protocols.md),
[cluster guide](module_b_protocols.md), and
[validation notes](module_b_protocols.md).

## 1. Objective

Module B evaluates mixture adsorption in MOFs and investigates whether active learning can reduce the number of expensive simulation points while maintaining sufficient prediction accuracy.

Separate active-learning campaigns are maintained for each material. Other rigid frameworks can be prepared when compatible inputs are available.

## Scientific decision path

1. Define the mixture composition, conditions, component uptakes, and
  selectivity direction. Keep component loading and selectivity as separate
  observables because one can improve while the other worsens.
2. Resolve compatible molecular and framework parameters, then calculate
  component fugacities for the specified gas composition before GCMC.
  Reference comparisons must preserve composition and adsorption basis.
3. For an active-learning study, define the candidate domain, initial design,
  surrogate, acquisition rule, budget, and holdout before selecting new
  simulations. This makes the claimed efficiency testable against its stated
  prediction task.
4. Evaluate component errors and selectivity on held-out conditions, and report
  simulation precision separately from surrogate uncertainty. Neither a
  finished budget nor GP uncertainty alone establishes physical validity.

The common evidence pipeline and a decision-record template are in the
[scientific workflow guide](../scientific_workflow.md).


## 3. Methodology

### 3.1 Simulation

LAMMPS is used to perform the configured adsorption simulations.



The simulation requires:
- MOF structure
- Force-field parameters
- Atomic charges
- Molecular models
- Temperature, pressure and gas composition
- Sampling and convergence settings

Module B extends the same LAMMPS path as module A to mixtures. A valid mixture config
contains at least two components and gas-phase mole fractions:

```json
{
  "adsorbates": {
    "components": ["CO2", "N2"],
    "mixture": {"CO2": 0.15, "N2": 0.85}
  }
}
```

For each pressure point, the rigid-guest input builder creates one `fix gcmc_*`
per active component, uses mixture fugacities `f_i = y_i * P_total * phi_i`
from multicomponent Peng–Robinson (or explicitly supplied fugacities), writes component
count variables such as `v_nco2` and `v_nn2`, and evaluates selectivity as:

```text
S_CO2/N2 = (x_CO2 / x_N2) / (y_CO2 / y_N2)
```

Run the local CO2/N2 smoke benchmark with:

```bash
python benchmark.py \
  input_json_files/benchmark_mof5_co2_n2_mixture_smoke_test.json \
  --run-test --skip-registry-update --overwrite
```

The full mixture path writes `mixture_results.csv` and
`selectivity_surface.csv` in the run directory.


### 3.2 Active Learning

A noise-aware Gaussian Process (GP) is used as the surrogate model.

Separate models are maintained for the gas components.

The active-learning workflow consists of:

1. Generate a reproducible initial design.
2. Execute simulations at the selected conditions.
3. Extract uptake and uncertainty estimates.
4. Fit or update the GP models.
5. Evaluate the acquisition function.
6. Select the next simulation condition.
7. Repeat until the stopping criterion is reached.

### 3.3 Evaluation Metrics

| Metric | Purpose |
|---|---|
| Component 1 uptake | Component 1 adsorption |
| Component 2 uptake | Component 2 adsorption |
| Selectivity | Separation performance |
| MRE | Prediction accuracy |
| R² | Agreement with reference data |
| Number of simulation points | Computational effort |
| Saved simulation points | Active-learning efficiency |
| Predictive uncertainty | Reliability of surrogate predictions |



## 4. Validation

Predictions are compared against available experimental or published reference data.

Comparison conditions must be compatible regarding:
- MOF identity and structure
- Temperature
- Gas composition
- Adsorption definition (absolute/excess)
- Pressure and measurement conditions

`--evaluate` and `--evaluate-all` detect mixtures and write component-resolved
results to `evaluation_corrected/`. CO2, N2, total loading and both selectivity
directions are separate quantities. Pure-gas references are excluded; NIST
mixture comparisons require matching material, component set, mole fractions,
temperature (default tolerance 2 K), pressure range and an explicit absolute
adsorption basis. Pressure interpolation uses only points at the same composition
(absolute mole-fraction tolerance 1e-6). Excess and unknown-basis mixture references
are reported as excluded; no pure-gas density correction is applied to a mixture.

```bash
python benchmark.py input_json_files/benchmark_mof5_co2_n2_mixture_validation.json \
  --evaluate --skip-registry-update
```

The report recomputes Student-t intervals for components and paired-seed Fieller
intervals for selectivity. A point passes the configured precision target only
when every component and pairwise selectivity passes, with at least three
independent seeds. Unbounded/undefined intervals fail the precision target.
This is between-seed precision, not proof of equilibration. Missing raw logs
are noted. If framework data are absent, a consistent positive framework mass
from the original `evaluated_isotherm.csv` is reused with provenance; otherwise
only molecule counts and selectivity are reported. Existing single-gas evaluation
is unchanged. Original mixture simulation summaries are preserved and the old
single-gas-style report is marked obsolete.

## 5. Limitations

- Surrogate models are material-specific.
- Predictions outside the sampled domain require additional validation.
- Experimental and simulated adsorption definitions may differ.
- GP uncertainty does not automatically capture force-field bias.
- Convergence and sampling quality affect training labels.

## 6. Output

Each campaign should produce:
- Simulation results
- Trained surrogate models
- Active-learning history
- Uncertainty estimates
- Reference comparisons
- Evaluation metrics
- Reproducibility metadata


### General Module B campaigns and flexible guests

Module B uses the same material resolver, framework conversion, charge schemes,
cell checks and framework forcefields as Module A. There is no additional MOF
allowlist. Any number of components can be configured, provided all molecular
definitions and interaction parameters are available. Zero fractions are allowed;
undefined selectivities are explicitly marked. Framework atoms and cell stay fixed.

The general schema-2 campaign API supports pressure, optional temperature and
the complete composition simplex. Its default pool contains 4,096 Sobol candidates
with seed 2026. One GP is fitted per component; holdout labels are excluded from
training and acquisition. Older CO2/N2 states remain readable and separate.

```bash
python -m pip install -r requirements-module-b-al.txt
python -m modules.module_b.campaign init CONFIG.json STATE.json --budget 24
python -m modules.module_b.campaign propose STATE.json
python -m modules.module_b.campaign report STATE.json
```

`init`, `propose` and `report` do not launch simulations. An explicitly authorized
campaign can execute a bounded number of requests with
`python -m modules.module_b.campaign run STATE.json --max-requests 1`.

Six pinned Cu-BTC paper profiles separate published settings (`paper`), GitHub
algorithm behavior (`upstream_compat`) and seed-noise-aware learning (`noise_aware`).
They prepare algorithm reproduction; they do not establish physical agreement
with the paper. Unverified structure, charge/model details and uptake units remain
open. Flexible acyclic guests use Python-orchestrated whole-tree CBMC with LAMMPS
energies/forces and optional Metropolis-corrected HMC. Flexible rings are rejected.

See [configuration, reproduction scope and short-test instructions](module_b_protocols.md).
The short flexible examples are analytic Gaussian-tree fixtures, not physical gas models.

### Legacy CO2/N2 active learning

The schema-1 GP workflow is a fixed-temperature CO2/N2 adaptation of the
published mixture-adsorption active-learning study ([Ref. 18](../references.md#ref-mixture-al)), not an exact paper
reproduction. Install the optional dependency in the environment used for AL:

```bash
python -m pip install -r requirements-module-b-al.txt
python -m modules.module_b.active_learning init \
  input_json_files/benchmark_mof5_co2_n2_mixture_validation.json \
  outputs/module_B_mixture_selectivity/runs/mof5_co2_n2_validation_pilot/isotherm_summary.json \
  outputs/module_B_mixture_selectivity/campaigns/mof5_co2_n2_gp/state.json
python -m modules.module_b.active_learning propose \
  outputs/module_B_mixture_selectivity/campaigns/mof5_co2_n2_gp/state.json
```

Initialization refuses to overwrite an existing state. Default candidate pressures
come from the base config, and CO2 fractions are 0.05, 0.15, 0.5 and 0.85;
`init --pressures ... --fractions ...` overrides these. `propose` writes a normal
benchmark input under `requests/` and an `acquisition_report.json`, without
launching a simulation. Repeated proposals return the pending request. Run its
config explicitly, then ingest its original run summary and propose again:


```bash
python benchmark.py REQUEST_CONFIG.json --run-isotherm --skip-registry-update
python -m modules.module_b.active_learning ingest STATE.json RUN/isotherm_summary.json
python -m modules.module_b.active_learning propose STATE.json
```

Each import verifies material, force field, cell, temperature and input-asset
identity, and rejects a different pending candidate. Re-importing the same data
is idempotent. A longer replacement run replaces that candidate's observation;
the previous observation remains in history and is not double-counted.

Before expanding the domain, imprecise pilot points receive one retry by default
with four times the base equilibration and production steps, in a new run
directory. This does not guarantee convergence; failed retries remain flagged.
After this, initial coverage uses maximin distance in scaled `(log10(P), y_CO2)`
space until at least three usable points and two compositions exist. Separate
Matérn-5/2 GPs then fit `log1p` component molecule counts with per-point noise from
the seed standard errors. The model uses scikit-learn's
[per-observation `alpha` variance](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html),
rescaled consistently with the transformed targets.

Acquisition maximizes the larger normalized component 95% latent GP interval.
The denominator has a 0.05 molecule/cell floor near zero loading. Predictions are
back-transformed posterior medians; derived selectivity has no claimed GP
confidence interval because cross-component GP covariance is not modelled.
The default stopping target is 20%, also requiring all observed GCMC points to
pass their seed-precision target. Budget/pool exhaustion is a separate status,
never a claim of successful validation. Default budget: 24 distinct state points.
Settings are recorded in the state under `options`.

Once enough precise points at multiple compositions exist, reserve at least two
candidate IDs as holdout and compare AL, maximin and seeded random acquisition:

```bash
python -m modules.module_b.active_learning validate STATE.json \
  --holdout p1_yco2_0p5 p5_yco2_0p85 --budgets 3 6 9 --repeats 5
```

This offline replay excludes holdout labels from fitting and acquisition, uses
the same initial design and point budgets, and reports component MAE/RMSE,
latent interval coverage, selectivity MAE, seed counts and available simulation
time. Equal point budgets need not mean equal compute time. The four existing
15%-CO2 pilot points cannot validate a two-dimensional surrogate; no efficiency
gain or external physical validation is claimed from them. The old
`--init-module-b-campaign`/maximin state API remains a legacy initialization path;
use the commands above for the complete GP workflow.


## CO2/N2 active learning: MOF-5, ZIF-8, Cu-BTC

Three separate `noise_aware` campaigns in rigid frameworks. Technical readiness
is checked with real LAMMPS smoke tests. NIST comparison and scientific
reproduction of the primary paper remain open. ZIF-8 is **not a NIST reference
model** here. Flexible frameworks are covered in Module D.



## Launch on the cluster

For the coordinated Module B plus uMOF completion command, see
[Coordinated Remaining Campaigns](../outputs.md#coordinated-remaining-campaigns).
The Module B-specific runner and its seed, holdout, and resume options are
documented below.

Transfer the repository **including `outputs/module_B_active_learning/`**.
This directory is excluded from Git; a Git clone alone contains none of the
prepared models, pilot data, or validation results. Preserve its relative
location within the repository; the repository's absolute path may change.
The prepared bundle contains the CIFs, force-field and guest files, LAMMPS
inputs, model manifests, campaign state, and archived pilot evidence.

The Python/LAMMPS environment must provide `lmp` (GCMC and PPPM), NumPy, SciPy,
ASE, Matplotlib, and scikit-learn; see `requirements.txt` and
`requirements-module-b-al.txt`. The helper uses `python`, or alternatively
`export PYTHON_BIN=/path/to/environment/bin/python`. `lmp` is resolved through
`PATH`.

```bash
cd /path/to/MOF_benchwork
bash scripts/run_module_b_al.sh prepare all
bash scripts/run_module_b_al.sh status all

tmux new -s module-b-al
bash scripts/run_module_b_al.sh start all --max-requests 2
```

`prepare` checks dependencies and frozen models, creates campaigns and inputs
only when needed, and does not start a simulation. Existing state is not reset.
`start` and `resume` operate on the same resumable queue. `all --max-requests 2`
means **up to two requests per MOF**, with three seeds per request; MOFs are
processed sequentially.

```bash
# Resume; an interrupted request remains the same request:
bash scripts/run_module_b_al.sh resume all --max-requests 2

# Optional: run three independent seed processes concurrently (requires sufficient resources):
bash scripts/run_module_b_al.sh resume mof5 --max-requests 2 --jobs 3

# Simulate separately held-out validation points, in smaller batches if needed:
bash scripts/run_module_b_al.sh holdout all --max-requests 16

# Current status and English reports/plots:
bash scripts/run_module_b_al.sh status all
bash scripts/run_module_b_al.sh report all
```

The default is one LAMMPS process; `--jobs` accepts 1–3 parallel seeds.
OpenMP/BLAS threads are limited to one. Slurm is not required. Only one process
may write to a campaign at a time; the operating system releases locks even
after a process abort. A queued validation request must be continued with
`holdout`; a training request must be continued with `start`/`resume`.

## Configuration and budgets

| MOF | Structure/charges | T / K | Cell | Atoms |
|---|---|---:|---|---:|
| MOF-5 (IRMOF-1) | CRAFTED DDEC | 298.15 | conventional | 424 |
| ZIF-8 | CRAFTED PACMOF | 300 | 2×2×2 conventional cell | 2208 |
| Cu-BTC | RASPA CIF, charges from CIF | 300 | conventional | 624 |

UFF, existing CRAFTED CO2/N2 guest models, a 12.8 Å cutoff, and PPPM 1e-4.
The shared Module A checks remain enabled. For Cu-BTC, the six asymmetric charge
entries are expanded unambiguously using CIF symmetry. Conflicting charges on
equivalent sites prevent preparation.

Version-controlled initial configurations:
`input_json_files/benchmark_module_b_al_{mof5,zif8,cubtc}.json`.
The resolved configurations and SHA-256 manifests for each campaign are stored
in `production/<mof>/config.json` and `model_manifest.json`. They explicitly
select all archived model files.

Per MOF: 4096 Sobol candidates (seed 2026), logarithmic pressure from 0.1–10 bar,
and additional pure-component boundary states; twelve reproducible maximin
initial states; 24 distinct training states and 16 held-out validation points.
Seeds: 12345, 23456, 34567. Each seed initially uses 5000 equilibration and
50000 production steps. Raw logs, dumps, and restarts are saved.

MOF-5 already contains four points from the longer pilot. They count toward the
twelve initial states and the 24 training states. The shorter overlapping pilot
is not pooled. Import has been checked for content, is interruptible, and is
idempotent.

**Precision repeats are longer runs:** An imprecise training state receives at
most one additional request with 20000 equilibration and 200000 production
steps per seed. This replaces the active observation; the earlier one remains
in `history`. A repeat consumes a request but does not add a training state.
The first MOF-5 requests can therefore improve the already imported 0.1/1-bar
points. Validation points are not repeated automatically and do not control
training, acquisition, or stopping.

## Uncertainty and interpretation

The classical component-wise t intervals and paired Fieller intervals remain
available under `classic_seed_components` / `classic_seed_selectivity`. For the
new campaigns, between-seed variance and autocorrelation/batch variance from
the raw logs are added conservatively. This may double-count sampling noise; it
is not calibrated additional validation. Missing batch uncertainty prevents
import into the GP.

Identical seed means with fluctuating raw logs therefore still produce positive
GP noise. Constant time series at positive fugacity do not meet the precision
target and receive a documented lower bound of 0.05 molecules for the GP
standard error. Pure-component boundary states have exactly zero loading for
the absent component and undefined selectivity; only the present component is
checked for precision.

The precision target requires at least three seeds and a relative interval
half-width ≤20% for both present components and defined selectivity. It is **not
evidence of full equilibrium convergence**. In the imported longer pilot, 5 and
10 bar meet the target; 0.1 and 1 bar do not. Status: **“Pilot analyzed;
quantitative reference validation remains open.”**

`execution_budget_exhausted`, `budget_exhausted`, `simulation_precision_unmet`,
`surrogate_uncertainty_target_met` and `technical_error` remain distinct
statuses. Errors are stored in `campaign.json` with a message and log directory.
Meeting the GP target does not constitute external physical validation.

## Reports and technical test

Under `production/<mof>/report/` or `smoke/<mof>/report/`:

- `observations.csv`, `uncertainties.csv`: component-wise loading, total,
  selectivity, classical and conservative uncertainties; mass provenance by state.
- `surrogate_predictions.csv`: predictions and latent GP intervals.
- `holdout_predictions.csv`, `validation_report.json`: GP errors against
  independent LAMMPS validation points; imprecise points are explicitly marked.
- English-labeled PNG and SVG plots for selected states, loadings and
  selectivity, uncertainty, validation-point parity, and learning curves.
- `learning_curve.csv`: analysis snapshots where validation labels are available.
  No accuracy metric is reported until validation labels are available.

`overview.csv` / `overview.json` summarize training and validation point counts,
seed runs including replaced observations, compute time, and outstanding
precision checks. Times are the summed process times of seed runs, not a
cluster-runtime estimate.

```bash
# Optional: repeat/resume the technical test on the cluster:
bash scripts/run_module_b_al.sh smoke all
```

The isolated test uses `(P/bar,yCO2)=(0.1,0.1),(10,0.1),(1,0.9)` as training
points and `(5,0.5)` as a validation point for each MOF, with three seeds and
100+100 steps per point and thermo output at every step. There are no precision
repeats. In total, it runs 36 short seed simulations, GP training, acquisition,
and resume. A repeated call reuses completed test data. Test data cannot be
imported as production observations. The proposed fourth training request
remains queued as a resume test and is not run by the `smoke` helper.

For a completely new technical test series, choose a new relative directory,
for example `--root outputs/module_B_al_cluster_check`.

The included `outputs/module_B_active_learning_prepared.tar.gz` contains the
prepared output directory. Transfer it to the cluster along with the current
repository code and extract it **at the repository root**:



```bash
tar -xzf /path/to/module_B_active_learning_prepared.tar.gz
bash scripts/run_module_b_al.sh prepare all
```

The package provides an initial state. Extracting it again into an existing
cluster project would overwrite its campaign state; use `resume` for those
campaigns. Version control alone does not transfer this Git-excluded package.

## Separate MOF-5 continuation: 0.1–20 bar

Activate `MOF_sim` before running the commands below. Preparation copies verified
completed observations and evidence; it does not launch production simulations.
The source campaign must have no active writer during preparation.

```bash
bash scripts/run_module_b_al.sh prepare mof5 \
  --root outputs/module_B_active_learning_mof5_20bar \
  --pressure-min 0.1 --pressure-max 20 \
  --import-from outputs/module_B_active_learning/production/mof5/campaign.json

bash scripts/run_module_b_al.sh resume mof5 \
  --root outputs/module_B_active_learning_mof5_20bar \
  --max-requests 2 --jobs 3

bash scripts/run_module_b_al.sh report mof5 \
  --root outputs/module_B_active_learning_mof5_20bar

# Compute up to two outstanding holdouts after finishing a pending training request:
bash scripts/run_module_b_al.sh holdout mof5 \
  --root outputs/module_B_active_learning_mof5_20bar \
  --max-requests 2 --jobs 3
```

Pressure options and `--import-from` are preparation-only. Subsequent commands
inherit the stored bounds. Repeating preparation with the same source path and
bounds preserves progress; different settings require another destination root.
The import is a snapshot, not an ongoing synchronization with the old campaign.

The new design retains the original candidate pool and twelve initial states,
adds 4,096 logarithmic-pressure Sobol candidates over 10–20 bar, and schedules
20 bar / 15% CO2 as the next unobserved initial state. Adaptive GP selection begins
only after the initial design is complete. Twenty-four distinct training states
(including imported states) and at most one precision retry per state are allowed.
`--max-requests` counts requests including retries, not necessarily new states.

The sixteen previous holdouts remain locked; four additional holdouts cover
12/18 bar at 15/50% CO2. Existing inspected holdouts are marked as such and must
not be presented as a fresh final test set. Reports separate the old domain,
the extension, and the full domain, explicitly marking missing holdout data.
The new learning curve starts with the extended domain; old reports and original
simulation files are retained byte-for-byte under `provenance/source`. Working evidence is copied separately under `evidence`, with internal paths and
summary checksums adjusted. The provenance archive retains original paths and
checksums. No claims of external physical
validation or advantage over random sampling follow from this extension alone.

## Parallel MOF-5 comparison and validation

Use `bash scripts/run_module_b_comparison.sh prepare` to prepare a separate random
control and independent holdout worker while the 20-bar AL campaign runs.
Detailed protocol, commands and limitations: `docs/modules/module_b_protocols.md`.
The shared report never writes holdout labels into a live training campaign.


## Module B AL: technical completion report

Checked on 2026-10-22. The three CO2/N2 campaigns for MOF-5, ZIF-8, and Cu-BTC
are technically ready to start. External quantitative validation and scientific
reproduction of the paper remain open.

## Tests

- 156 distinct regression tests passed: 152 in the main suite; four LAMMPS tests skipped there because of the default `PATH` later passed in the LAMMPS environment.
- All six paper profiles were checked statically; existing pure-gas, mixture, reference, t/Fieller, material, and resume tests passed.
- 36 real AL seed runs: for each MOF, three training states and one held-out validation state, each with three seeds and 100+100 steps.
- For each MOF: GP training, next-point acquisition, validation report, and the same queued request on resume.
- Completed seeds were reused from their actual logs; the test prohibits launching new LAMMPS processes.
- Framework coordinates and cell boundaries remained unchanged in all 36 saved trajectories.
- Checked directory transfer without the original CRAFTED tree, checksums, write protection, budgets, repeat limit, and separation of roles.
- No AL production campaign was started. MOF-5 contains only the four imported longer-pilot points; ZIF-8 and Cu-BTC have no production labels yet.

An earlier pure-gas smoke test initially inherited 120000 steps from
`benchmark.json`. That run was stopped; the test is now explicitly limited to
100 equilibration plus 100 production steps and has passed. The full logs record
this event.

## Compute time for the 36 AL smoke runs

| Material | Seed runs | Total seed runtime / s |
|---|---:|---:|
| mof5 | 12 | 273.00 |
| zif8 | 12 | 3268.93 |
| cubtc | 12 | 739.45 |

These are local measurements, not a cluster runtime estimate. The short test
labels are only for functional checks; most do not meet the scientific
precision target.

## Artifacts and launch

- [Cluster guide](module_b_protocols.md#co2n2-active-learning-mof-5-zif-8-cu-btc)
- `outputs/module_B_active_learning/validation/`: complete test logs and `summary.json`.
- `outputs/module_B_active_learning/{production,smoke}/<mof>/`: states, model files, manifests, inputs, and English reports as PNG/SVG/CSV.
- `outputs/module_B_active_learning_prepared.tar.gz`: prepared output directories for transfer with the current repository code.

```bash
bash scripts/run_module_b_al.sh prepare all
bash scripts/run_module_b_al.sh start all --max-requests 2
bash scripts/run_module_b_al.sh resume all --max-requests 2
bash scripts/run_module_b_al.sh holdout all --max-requests 16
bash scripts/run_module_b_al.sh report all
```

`--max-requests` applies per MOF. There are three seeds per request; precision
repeats use four times as many steps. The longer MOF-5 pilot remains classified
as **“Pilot analyzed; quantitative reference validation remains open.”**


## MOF-5: interim assessment status

As of 2026-10-30: [Diagnostics, reference comparison, and remaining work](../../outputs/module_B_mof5_al_comparison/audit/20261030T133824Z/abschluss_status.md).

Analyzed: eight training states and five of twenty holdouts; 31 of 39 size
checks were plausible. Ongoing training and holdout runs were not changed. The
report documents a frozen interim state, not a completed scientific result.


## MOF-5: parallel training, random control and shared holdouts

The live AL campaign remains in `outputs/module_B_active_learning_mof5_20bar`.
Its current tmux process is not stopped, restarted or edited by the comparison tools.
Activate `MOF_sim` for every command below.

For unattended completion within the existing budgets, use
`bash scripts/run_remaining.sh module-b`. It waits for existing writers,
continues AL and shared holdouts, starts the random control once the common
initial design is ready, and saves training checkpoints after each request.
For Module B plus POLAR/MH use `bash scripts/run_remaining.sh all --gpu 0`.
See [the coordinated runner instructions](../outputs.md#coordinated-remaining-campaigns)
for CPU/GPU use, logs, restart behavior and the read-only `--plan` option.

## Prepared experiment

`outputs/module_B_mof5_al_comparison/comparison.json` freezes the physical model,
0.1–20 bar candidate set, thirteen common initial states, twenty locked holdouts,
24-state training budget, three simulation seeds and one permitted precision retry.
A precision retry uses the existing fourfold simulation-length rule.

The random control uses a deterministic pseudo-random ranking of candidate IDs
(seed 2026), without fitting a GP for selection or reading holdout labels. Both
strategies use the same GP for evaluation. Uniform candidate selection refers to
the fixed candidate pool, which has a deliberately dense extension above 10 bar;
it does not imply a uniform distribution over the continuous pressure interval.

The random control reuses completed common initial states and their retries from
AL. It does not duplicate their simulations. Until all thirteen common initial
states and eligible initial precision retries are finished, `random` reports
`waiting_for_shared_initial_design` and starts no simulation. Five existing
initial states are the frozen baseline. Therefore differences before the common
initial design is complete are not evidence about AL versus random selection.

The holdout worker has a separate campaign, output directory and writer lock.
It prioritizes the new high-pressure holdouts, then the remaining original
holdouts. Existing completed labels are reused. After every holdout has an initial
label, eligible imprecise labels receive at most one precision retry. Labels that
remain imprecise are reported; precision is never guaranteed by a retry.

## Commands

Preparation is idempotent and safe while the AL writer runs. It reads atomic
completed-data snapshots and verifies their physical model and raw-log evidence.
Simulation files for an unfinished request are not imported.

```bash
bash scripts/run_module_b_comparison.sh prepare

# Separate tmux window: up to two new holdout requests, three CPU cores.
bash scripts/run_module_b_comparison.sh holdout --max-requests 2 --jobs 3

# Refresh shared starts and run up to two random requests once the starts are ready.
bash scripts/run_module_b_comparison.sh random --max-requests 2 --jobs 3

# Read-only with respect to both training campaigns; safe while workers run.
bash scripts/run_module_b_comparison.sh report
bash scripts/run_module_b_comparison.sh status
```

Continue AL with its existing `run_module_b_al.sh resume mof5 --root
outputs/module_B_active_learning_mof5_20bar --max-requests 2 --jobs 3` command,
after its current invocation ends. Do not launch a second writer for the same
campaign. Repeat the shared report after each small contingent: it saves immutable
checkpoints of completed training results, not partial runs. Checkpoints from
before comparison preparation cannot be reconstructed if they were never saved.
The random runner also saves a checkpoint after every completed request.



## Assessment decided before the strategy comparison

- Primary metrics: CO2 and N2 RMSE (molecules/cell), plus absolute CO2/N2 selectivity
  MAE. Relative errors and GP interval coverage are supplementary diagnostics.
- Intended comparisons: 13 common initial states, then 16, 20 and 24 training states.
  The report only pairs budgets actually captured for both strategies. It also
  shows error against sums of seed runtimes, including all precision retries.
  This is not elapsed campaign time or a measured CPU-time counter.
- The same available holdout labels evaluate every checkpoint, with a recorded
  test-set hash. Metrics are split at 10 bar and show missing regional labels.
- The existing 20% relative-error scale is an exploratory diagnostic, not an
  application-specific acceptance threshold. Such a threshold still needs a
  physical/use-case justification; it is not chosen after looking at the winner.
- A complete internal assessment requires all twenty holdouts, disclosure of
  imprecise training/test labels and interval coverage, and completed common
  initial designs. Previously inspected holdouts are identified explicitly.
- One random trajectory is a pilot comparison. Replicated random seeds are needed
  before a statistical superiority claim. Another trajectory can be prepared with
  `--random-seed 2027 --root outputs/module_B_mof5_al_comparison_seed2027`; each root
  currently has its own worker, so do not rerun already computed labels blindly.
- Physical validation against reference data remains separate from GP/LAMMPS
  prediction accuracy and from demonstrating an acquisition-policy advantage.

Artifacts: `report/comparison_report.json`, `report/learning_curve.csv`,
`report/learning_curve.png`, `report/simulation_diagnostics.csv`, and `report/report.md`.
The strategy checkpoints can be re-evaluated with a growing shared test set;
all curves in one generated report always use exactly the same labels.

## Existing reference candidates and precision issues

Existing archived reference files are under the live campaign's
`evidence/pilot_evidence/source/references`:

- `10.1039b807470d.Isotherm14.json`: IRMOF-1 CO2/N2, simulation reference, CO2
  fraction 0.1 at 298 K, excess loading in mmol/g, including points near 1, 3, 5,
  10 and 20 bar. The live campaign reports absolute loading at 298.15 K; basis
  conversion and physical-model matching are required before quantitative comparison.
- `10.1016j.seppur.2018.01.013.Isotherm4.json`: experimental metadata at 297 K,
  approximately equimolar CO2/N2; it does not directly match the 298.15 K, 15/85
  initial isotherm. Its zero-pressure point is outside this campaign's domain.
- The DDEC/UFF CO2 and N2 CSV files contain pure-gas reference curves, pressure in
  Pa and loading in mol/kg. They must not be compared directly to mixture labels.

Reference metadata alone does not verify force fields, absolute/excess basis,
framework treatment or experimental sample equivalence. No new reference
simulation is launched automatically.

The 0.1-bar mixed point and the almost-pure-CO2 point near 0.352 bar currently
miss precision after their allowed retry. The latter belongs to the prescribed
initial design, so its selection is not an adaptive-policy failure. Small
minority-component populations and relative errors near zero require explicit
reporting. Inspect the diagnostic CSV before changing tolerances or adding retries.


## Module B: general mixtures in rigid Module-A frameworks

See [completed checks and remaining scientific validation](module_b_protocols.md#implementation-validation--2026-10-19).

Module B shares `MaterialResolver`, forcefield resolution, `prepare_benchmark`
and `materialize_benchmark` with Module A. It accepts the same supplied CIFs,
aliases, available charge schemes, cell representations and framework forcefields.
Existing geometry, cutoff and parameter checks still apply. Flexible frameworks
and changing cells belong to Module D and are outside this implementation.
Catalog parity is a preparation-path check, not 1,357 completed simulations.
For example, the local `NEUTRAL/ZIF-8.cif` has no `_atom_site_charge` records
and is rejected by the common converter; Module B does not silently invent charges.

## Gas models and reservoir

`adsorbates.components` contains stable, distinct IDs (letters, digits,
underscores; normalized to uppercase). `adsorbates.mixture` assigns every ID a
finite, nonnegative mole fraction summing to one. For example:

```json
{"adsorbates": {"components": ["CO2", "CH4", "N2", "AR"],
  "mixture": {"CO2": 0.4, "CH4": 0.3, "N2": 0.3, "AR": 0.0}}}
```

Definitions can be selected explicitly with
`simulation.forcefield.definitions: {"MY_GAS": "path/model.json"}`.
Legacy RASPA `.def` files and JSON molecule definitions are supported; see the
JSON definitions in `models/`. Geometry uses Å, masses u, charges elementary
charge, critical pressure Pa and critical temperature K. Pseudoatom bundles
provide masses/charges and LJ parameters (epsilon K, sigma Å). Bonded terms
use LAMMPS `real` units. `simulation.forcefield.parameter_files` supplies
additional `{source, files: {pseudo_atoms, mixing_rules}, atom_types}` bundles.
Only explicitly scoped or required types are merged; conflicting definitions
fail. Use distinct type IDs for distinct models. Adding another gas must not
silently replace an existing gas's parameters. Missing parameters stop the run.

Component-specific LAMMPS type IDs keep molecule counts separate even when gases
share a pseudoatom. Source assets and SHA-256 checksums are archived with each
prepared run; campaign states also record physical identity and package versions.
Use model `schema_version` and source descriptions in custom model files.

Multicomponent Peng–Robinson computes `f_i = y_i P phi_i(T,P,y)` using each
definition's critical parameters. Optional symmetric binary interactions are
passed as `simulation.reservoir.binary_interactions` (pair keys such as `"CO2/CH4": 0.0`).
The vapor root is the default; `root: "liquid"` must be explicit. Root selection
does not perform phase-stability/flash calculations. Explicit component
fugacities in bar can be supplied as `simulation.reservoir.fugacities_bar`; all
components must be mapped, with zero fugacity exactly for zero gas fraction.
No componentwise pure-gas EOS fallback is used for mixtures.

## Flexible guests

Map flexible IDs to model files through `adsorbates.models`. Molecule definitions
provide atom positions/types; model files provide a rooted growth tree,
reference springs, physical bonded terms, intramolecular exclusions and the
ideal Rosenbluth normalization at each requested temperature. Supported bonded
styles are harmonic bonds/angles/impropers and OPLS dihedrals. Atom indices in
model topology are zero-based. Flexible rings and constrained flexible models
are rejected. The proposal interface (`draw`, `reference_energy`, `log_ideal`)
is the extension point for future topologies.

The multiple-try CBMC implementation proposes entire linear or branched trees
from normalized Gaussian reference bonds `U_ref = sum(k r²)`. It includes
insertion, deletion and regrowth with consistent reverse trial sets. The supplied
dimensionless normalization is
`log E_ref[exp(-beta (U_intra - U_ref))]`; a documented value is mandatory at
the actual temperature. This is not an arbitrary tuning parameter. The physical
intramolecular Hamiltonian and exclusions must match its derivation.

LAMMPS computes physical energies and forces for every trial. Python only
orchestrates proposals and acceptance. This correctness-oriented backend rebuilds
topology per trial and is substantially slower than the native rigid GCMC path.
It currently requires one common `special_bonds` convention across flexible
species. Mixed multisite rigid guests require a zero 1–2 weight. MPI/threaded
CBMC pressure-point execution is not supported.

Optional `simulation.sampling.hmc` contains `steps`, `every` and `step_size`.
Leapfrog updates flexible guest coordinates only and uses a Metropolis correction.
`step_size` is a fictitious integration parameter, **not a time in femtoseconds**.
Framework coordinates/cell and rigid guest internal coordinates never move in
these steps. CBMC checkpoints include molecules, RNG state, counters and samples.

`gaussian_linear` and `gaussian_branched` are synthetic analytic test models.
They deliberately are not claimed to represent physical gases. Their normalization
is exactly known because physical and reference intramolecular energies coincide.

## General campaign workflow

Run commands from the repository root with the core requirements, the LAMMPS
executable/Python API and `requirements-module-b-al.txt` installed.

```bash
# Configuration and requests only; no simulation starts here.
python -m modules.module_b.campaign init CONFIG.json CAMPAIGN/state.json --budget 24
python -m modules.module_b.campaign propose CAMPAIGN/state.json

# Explicit bounded execution, only when a simulation campaign is authorized:
python -m modules.module_b.campaign run CAMPAIGN/state.json --max-requests 1

# Alternatively run a generated request through the existing benchmark CLI,
# then import its completed summary:
python -m modules.module_b.campaign ingest CAMPAIGN/state.json RUN/isotherm_summary.json
python -m modules.module_b.campaign report CAMPAIGN/state.json
```

The default pool is 4,096 scrambled Sobol points (seed 2026): logarithmic pressure,
uniform Dirichlet(1) composition coverage and optional linear temperature.
Pressure bounds come from `conditions.pressures_bar`; optional temperature bounds
come from `conditions.temperatures_K`, otherwise `temperature_K` stays fixed.
Explicit point lists are accepted by the Python `initialize(..., candidates=...)`
API. Each point has `pressure_bar`, `temperature_K` and full `mixture`.

Noise-aware GPs use log1p component loadings and seed standard errors. Acquisition
maximizes the largest component-relative latent interval, with a molecule-count
floor near zero. Zero-fraction components are excluded from that score and their
predicted loading is zero. Selectivity involving a zero fraction is undefined.
The total training budget counts distinct states; precision retries (one by
default, with four times the steps) replace an observation and remain in history.
`--max-requests` separately bounds executions, including retries. A pending request
is idempotent; changed assets or inconsistent imports fail before reuse.

Holdout coordinates are reserved at initialization. `propose --holdout` and
`run --holdout --max-requests N` process these separately. Their labels never
enter fitting, acquisition or stopping decisions. Reports separate surrogate
errors against LAMMPS holdouts from external physical validation. The statuses
`pac_target_met`, `surrogate_uncertainty_target_met`, `budget_exhausted`,
`execution_budget_exhausted`, `simulation_precision_unmet` and `technical_error`
have distinct meanings; none implies paper reproduction or equilibration.

Reports contain component/total molecule counts, all unordered selectivity pairs,
seed intervals, surrogate CSVs, projection plots and a holdout learning curve.
Higher-dimensional projections do not represent complete adsorption surfaces.
Cross-component GP covariance is not modeled; ratios of GP predictions have no
claimed joint confidence interval.

## NIST pressure screen in UiO-66

For a one-seed pressure screen against a local experimental mixture curve, use
`input_json_files/benchmark_uio66_co2_ch4_nist_pressure_screen.json` from the
repository root. It runs CO2/CH4 = 50/50 in UiO-66(Zr) at 303 K at ten exact
NIST pressures. After `--run-isotherm`, execute
`python -m analysis.uio66_mixture_reference_comparison` to create a CSV and a
two-panel uptake/selectivity plot in the run's `analysis/uio66_nist_reference/`
directory. The reference is NIST ISODB `10.1021jp202633t.Isotherm25.json`,
experimental absolute uptake in `cm3(STP)/cm3`. The plot converts simulated
molecules per simulation cell using the local CIF cell volume. The local CIF has
zero framework charges and the simulation uses a rigid UFF framework, unlike
the paper's charged dehydroxylated flexible model. A single seed shows the
pressure trend, but does not establish statistical precision or quantitative
paper reproduction.



## Six paper cases

The algorithm profiles are pinned to
[upstream commit 0415e03](https://github.com/mukherjee07/Active-Learning-for-multicomponent-adsorption-in-a-MOF/tree/0415e03f2a67657cf88d8964ad665177c54bbde8).
Each of CO2/CH4, Xe/Kr and H2S/CO2 has P–X and P–X–T profiles under
`paper_profiles/`. Paper pressure grids are **linear in physical pressure**,
with 2,499 P–X or 2,541 P–X–T points. Initial designs contain 54 or 90 coordinates;
64 or 96 independent holdout coordinates are reserved before fitting.

```bash
python -m modules.module_b.campaign init VERIFIED_CUBTC_CONFIG.json CAMPAIGN/state.json \
  --case CO2-CH4 --space P-X --mode paper --budget 100
```

`paper` uses published kernels and a 90% PAC target with beta 0.02 (P–X) or 0.05
(P–X–T). `upstream_compat` reproduces repository kernel/selection/stopping choices,
including the H2S/CO2 P–X–T kernel discrepancy and the maximum relative uncertainty
threshold 0.005. Both select the component with the worst relative log-space
uncertainty, then its largest absolute sigma. Deliberate differences remain:
fixed optimizer seed, no duplicate acquisition, locked holdouts and LAMMPS labels.
`noise_aware` uses the general seed-noise model on these coordinates.

Training and holdout labels in live campaigns must come from new LAMMPS runs.
The original CO2/CH4 training file in `fixtures/` is used only for an independent
algorithm regression test; its checksum, source and unverified loading unit are
documented alongside it. It is not a physical calibration/reference import.

The profiles explicitly leave unresolved physical parameters open. Verify the
Cu-BTC structure, charges, guest parameters, interactions, reservoir, adsorption
basis and source loading unit before claiming physical reproduction. Set
`benchmark.paper_uptake_unit` explicitly to the verified `mol/kg` or
`molecules/cell`; log-space PAC is unit-dependent. Automated paper execution also
requires an explicit `benchmark.paper_model_verified: true` declaration in the
user-supplied physical configuration; this declaration is not an automatic
verification of the literature. Source assets/checksums are still enforced.
No production campaign or dense reference grid was run in this implementation.

## Statistics, pilot and short checks

Components use 95% Student-t intervals across independent seeds. Selectivities
are ratios of component means with paired-seed Fieller intervals; unbounded and
undefined intervals are explicitly identified. At least three seeds and at most
20% relative interval half-width are required for each active component and each
defined, configured pair. This measures statistical precision, not complete
equilibrium convergence. Zero-fraction pairs are reported undefined and do not
prevent precision assessment of the active subsystem.

For an existing Module-B run with raw LAMMPS logs, generate a time-series report
without rerunning or modifying the simulation:

```bash
python -m analysis.module_b_convergence_report \
  outputs/module_B_mixture_selectivity/runs/RUN_NAME
```

The report writes JSON, CSV and Markdown under
`RUN_NAME/analysis/module_b_convergence/`. Per-seed uncertainties use
autocorrelation-informed batch means combined with independent-seed variation;
selectivity intervals use paired-seed Fieller inference with the same uncertainty
propagation. By
default, it compares the first 20,000 production steps with the remaining last
30,000 steps, targets 20% relative interval half-width and uses 0.05
molecules/cell as the small-loading absolute-difference floor. These operational
thresholds are recorded in the report and do not prove equilibrium.

References must match material, component set, composition, temperature, pressure
range and known adsorption basis. Total mixture uptake is never compared as CO2
uptake to a pure-gas isotherm. The corrected MOF-5 pilot stays in its original
`evaluation_corrected` folder with archived framework mass 6158.936 u and the
missing-raw-log limitation. Its status remains:
**Pilot analyzed; quantitative reference validation remains open**.

```bash
python -m unittest discover -s tests -p 'test_module_b*.py'
python benchmark.py input_json_files/benchmark_module_b_co2_ch4_smoke.json \
  --run-isotherm --skip-registry-update
python benchmark.py input_json_files/benchmark_module_b_flexible_guests_smoke.json \
  --run-isotherm --skip-registry-update
```

The last two commands are deliberately short technical tests with three independent
seeds. Existing run directories are not overwritten by default. Tests cover shared
material preparation across the local catalog, representative charge schemes/cells,
binary/ternary/quaternary mixtures, component order and zero fractions, reference
exclusions, t/Fieller statistics, analytic ideal-gas/inner-coordinate distributions,
nontrivial Rosenbluth normalization, HMC, fixed frameworks, paper transforms,
holdouts, budgets and resume/import behavior. They do not demonstrate production
sampling precision or scientific reproduction of the paper.


## Implementation validation — 2026-10-19

The code/configuration/short-test implementation step is complete. Scientific
reproduction of the paper remains open; no production campaign or complete
reference grid was executed.

## Automated checks

- Full existing test discovery: **304 tests, OK, 13 skipped** (150 s), using
  `python -m unittest discover -s tests -p 'test_*.py'`.
  Skips are environment/dependency-conditional tests; they are not counted as passes.
- Focused Module B discovery before the final small regression addition:
  **59 tests, all passed**. The extra zero-fraction precision regression and the
  existing RASPA molecule-resolution regression also passed separately.
- `git diff --check` passed. Component/interval and ternary surrogate-projection
  figures were generated and visually inspected.
  
- Shared preparation checked for **1,357 local material catalog entries**.
  Representative full materializations: MOF-5/DDEC, IRMOF-7/EQeq and ZIF-8/PACMOF.
  This does not claim 1,357 validated adsorption simulations.

The test suite covers the pinned paper-coordinate/GP-transform fixture, all six
profile definitions, binary/ternary/quaternary components, zero fractions,
component-order invariance in the EOS/candidate pool, source identity, holdout
isolation, distinct PAC/budget/precision statuses, archived-input tampering,
component t intervals, paired Fieller intervals and reference exclusions.
Flexible sampling checks include ideal molecule counts, physical/reference
partition functions with unequal springs, inner-coordinate distributions,
Metropolis HMC, exact stochastic checkpoint restoration and LAMMPS energy/forces
with a fixed framework.

## Actual LAMMPS short runs

Artifacts are below `outputs/module_B_mixture_selectivity/runs/`:

| Run directory | Seeds | Scope | Result |
| --- | --- | --- | --- |
| `general_co2_ch4_technical_smoke_verified` | 12345, 23456, 34567 | MOF-5, 300 K, 1 bar, 100 equilibration + 100 production steps | All completed |
| `general_flexible_guests_technical_smoke_verified` | 12345, 23456, 34567 | MOF-5, two synthetic Gaussian-tree guests, 10 equilibration + 20 production moves, two CBMC trials, optional HMC | All completed |

Native CO2/CH4 dump checks found **0 Å framework displacement** and identical
cells across saved frames. Flexible runs exercised accepted insertion, deletion,
regrowth and HMC moves; all three checkpoints resumed without new moves and
retained identical component summaries. Corrected CSVs, uncertainty plots and
reports are in each run's `evaluation_corrected/` subdirectory.

These deliberately short runs **do not meet the statistical precision target**
and are not production adsorption data. The flexible Gaussian models are
technical fixtures, not forcefields for real chemical species.



## Corrections and remaining scientific work

Adding methane previously merged an entire fallback bundle and could replace
CRAFTED CO2 parameters. Fallback types are now scoped to their owning components;
conflicting explicit parameters fail. The `_verified` CO2/CH4 run uses this
corrected assignment. Older technical results must not be used in its place.

The local neutral ZIF-8 CIF lacks atom-site charge records. It fails the same
shared converter checks as in Module A; no neutral-charge model is silently
invented. A charged, available ZIF-8/PACMOF asset was used for the positive test.

Remaining before a scientific reproduction claim:

1. Establish the paper's exact structure, charges, forcefield/reservoir details,
   adsorption basis and source loading units, with source provenance.
2. Run explicitly budgeted LAMMPS training and independent held-out points at
   adequate precision, investigating equilibration from retained time series.
3. Report surrogate errors against those LAMMPS holdouts separately from
   LAMMPS deviations against compatible paper data, including learning curves.

The corrected historical MOF-5 pilot is preserved with its archived **6158.936 u**
framework mass and missing-raw-log limitation:
**Pilot analyzed; quantitative reference validation remains open**.
Flexible MOFs remain reserved for Module D.
