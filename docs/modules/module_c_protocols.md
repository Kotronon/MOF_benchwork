Companion to [the scientific module chapter](module_c.md). This appendix preserves detailed procedures and dated development evidence. Historical statuses and commands are not assertions of current completion; use the archived configuration and environment for the particular run. 
# Module C: Detailed protocols and historical evidence

Software and model citations for MACE, MACE-MP-0, FLAMES, CP2K, and the
adsorption reference datasets are collected in the project
[References](../references.md).

The implementation lives in `modules/module_c_mlips/`. See
[module architecture](../architecture_modules.md) for its subpackages,
[additional procedures](module_c_protocols.md) for focused runs, and the active-learning
[committee implementation](../../modules/module_c_mlips/active_learning/training.py).

## 1. Objective

Module C groups workflows that assess interatomic potentials and their use in
adsorption calculations. Depending on the selected configuration, this includes
static energy/force benchmarks, MLIP-MC Widom or GCMC calculations, pretrained
model comparisons, and CP2K-labelled active learning. These workflows do not
all use the same engine or produce the same metrics.

## 2. Supported Materials

Applicability is checked per workflow from the structure, model element
coverage, cell dimensions, adsorbate definition, and required metadata. An
unregistered but technically applicable system may be marked
`screening_only`; that status is not quantitative validation. MOF-5 and ZIF-8
have several example workflows.

## Scientific decision path

1. Choose the evidence level that matches the question: static energy/force
  accuracy, low-loading Widom properties, or finite-loading adsorption.
2. Resolve the model, reference split, structure, and workflow-specific
  metadata. Record checkpoint identity and keep training, validation, and
  assessment data distinct where the protocol permits.
3. Execute only the selected branch. A static DFT comparison tests potential
  errors on its configurations; Widom and GCMC add different sampling and
  adsorption questions rather than extending that result automatically.
4. Interpret each metric against its compatible reference and sampling checks.
  Do not infer adsorption validity from static errors alone or treat a smoke
  run as production evidence.

The [scientific workflow guide](../scientific_workflow.md) explains the common
pipeline and how to record documented rationale separately from assumptions.

## 3. Methodology

### 3.1 Simulation

The execution backend is selected by the workflow. Module C supports MLIP-MC,
LAMMPS, and optional FLAMES adsorption paths; CP2K can provide labels for the
active-learning workflow. Check each workflow's setup and hardware requirements
before starting a calculation.

Inputs depend on the workflow. They may include a periodic structure, a
potential/checkpoint and its element mapping, adsorbate definitions, reference
data, thermodynamic conditions, and sampling settings. Classical LAMMPS paths
also require compatible charges and force-field parameters; these are not
universal requirements for every MLIP workflow.
### Metrics

| Metric family | Examples |
|---|---|
| Potential quality | Energy and force MAE/RMSE against an explicitly identified reference set |
| Low-loading adsorption | Widom insertion energy, Henry coefficient, and zero-loading isosteric heat |
| Adsorption comparison | Loading/isotherm differences against compatible simulation or experiment references |
| Cost | Runtime and, for active learning, number of labelled/simulated configurations |

Not every workflow computes every metric. A static DFT test, a Widom run, and
an active-learning campaign answer different questions; passing one is not
evidence that the others are validated. See [the validation notes](../validation.md)
and [output conventions](../outputs.md).



## 4. Validation

Results are compared only with references compatible with the measured
quantity, material, conditions, and data split. Held-out configurations are
distinct from training or validation data.

Comparison conditions must be compatible regarding:
- MOF identity and structure
- Temperature
- Gas composition
- Adsorption definition (absolute/excess)
- Pressure and measurement conditions


## 5. Limitations

- A low energy/force error on a static test does not alone validate adsorption properties.
- Experimental and simulated adsorption definitions may differ.
- Screening and smoke results are technical checks, not production validation.
- Sampling, training-data coverage, and the independence of held-out data affect interpretation.

## 6. Output

Workflow-specific result files are written below the configured output
directory. Preserve the model/checkpoint identity, reference split, settings,
and run metadata when comparing results; see [the output guide](../outputs.md).



### Extensible campaign workflow

The `campaign` workflow accepts a direct periodic CIF and evaluates
applicability from structure, model element coverage, minimum-image cell size,
pore accessibility, adsorbate definitions, and any required charge/DFT
metadata. An unregistered but technically valid MOF is run as
`screening_only`; it is not presented as quantitatively validated.

```bash
# Property-based assessment without simulation
python benchmark.py \
  input_json_files/benchmark_mof5_co2_module_c_campaign_screening.json \
  --assess-module-c --skip-registry-update

# Optional dependencies are installed only with --install-missing
python benchmark.py CONFIG.json \
  --setup-module-c --install-missing --skip-registry-update

# Zero-shot screening, production stages, and an optional FLAMES cross-check
python benchmark.py CONFIG.json --run-module-c --stage screening
python benchmark.py CONFIG.json --run-module-c --stage widom --resume
python benchmark.py CONFIG.json --run-module-c --stage gcmc-pilot --resume
python benchmark.py CONFIG.json --cross-check-engine flames --stage screening
python benchmark.py CONFIG.json --analyze-module-c
```

### uMOF pretrained strategy comparison

The uMOF comparison is treated as a CP2K-free pretrained strategy. It does not
launch CP2K and does not fine-tune locally. The configured uMOF-MH and
uMOF-POLAR checkpoints are stored under `external/models/umof/` or under the
explicit paths in the JSON. The release stores both checkpoints inside
`umof_models.zip`; setup extracts the corresponding `umof_models/uMOF-*.model`
member. The comparison selects the `r2scan+d4` head. uMOF-POLAR uses the
PolarMACE loader and requires `graph_longrange==0.4.0`, which setup checks and
installs with `--install-missing`.
When the files are missing, setup can download the
required model assets from the uMOF Figshare release, but only when
`--install-missing` is passed. If CP2K labels already exist from the local
active-learning workflow, the report includes energy and force MAE against
those labels. Without labels, the CP2K error columns are left empty and the run
still records model outputs and runtime.

Prepare/check the plan:

```bash
python benchmark.py \
  input_json_files/benchmark_mof5_co2_umof_strategy_comparison.json \
  --dry-run --skip-registry-update
```

Download/check the uMOF checkpoints and runtime dependencies:

```bash
python benchmark.py \
  input_json_files/benchmark_mof5_co2_umof_strategy_comparison.json \
  --setup-module-c --install-missing --skip-registry-update
```

For a machine without a free CUDA GPU, use
`input_json_files/benchmark_mof5_co2_umof_strategy_comparison_cpu.json` instead.
It runs all three models on CPU and writes to a separate run directory; its
runtime measurements are CPU timings.

Run the comparison after setup:

```bash
python benchmark.py \
  input_json_files/benchmark_mof5_co2_umof_strategy_comparison.json \
  --compare-strategies --skip-registry-update
```

Expected outputs are written to the run directory:

- `results/strategy_comparison.json`
- `results/strategy_comparison.csv`
- `results/strategy_comparison_progress.json` saves completed evaluations during the run
- `reports/cp2k_reference_comparison.png` when CP2K reference labels exist

Configured `exclude_regions` filters are applied before model evaluation, including
the synthetic overlapping structures in the smoke set.

The intended scientific comparison is:

```text
local CP2K-labeled MACE fine-tuning
vs.
uMOF pretrained MOF-specific model without new CP2K labels
```

### uMOF-MH adsorption fine-tuning on a CPU cluster

The offline v2 campaign uses released CO2/N2/CH4 adsorption labels and a shared
1000/100 MatPES-r2SCAN replay train/validation selection. It prepares four
nested fractions (10/25/50/100%, seed 12345), separate heads and per-run manifests.
Before first preparation, fetch and verify the required assets on a machine
with network access, then prepare the campaign:

```bash
bash scripts/run_module_c_umof_finetuning.sh setup --download-missing
bash scripts/run_module_c_umof_finetuning.sh prepare
```

For offline preparation, transfer the replay dataset to
`external/umof_replay/matpes-r2scan-replay-data.extxyz`, or set
`UMOF_REPLAY_SOURCE` to its existing path for both setup and preparation.
Production training is started explicitly on the cluster:

```bash
bash scripts/run_module_c_umof_finetuning.sh status
bash scripts/run_module_c_umof_finetuning.sh train
# After interruption, or to finish evaluation independently:
bash scripts/run_module_c_umof_finetuning.sh resume
bash scripts/run_module_c_umof_finetuning.sh evaluate
bash scripts/run_module_c_umof_finetuning.sh report
```

The coordinated helper that finishes uMOF together with the Module B campaigns
is documented in [Coordinated Remaining Campaigns](../outputs.md#coordinated-remaining-campaigns).

Only `setup --download-missing` may download. `prepare` builds datasets without
training; `smoke` runs a separate real-data 2-epoch test followed by resume to
3 epochs. Results go to `outputs/module_C_umof_finetuning_matrix_v2`.
The campaign manifest and the commands above record the selected environment,
splits and model exports. Current data are pure-gas configurations; mixture and
framework-flexibility validation remain open.

Further [Widom convergence, reference comparison, and energy-diagnostic
recipes](module_c_protocols.md) are collected separately.

The optional FLAMES adapter is pinned to release 0.4.8 and an immutable Git
commit because 0.4.9 is not an available release. The setup command reports a
missing dependency without changing the environment unless
`--install-missing` is supplied.

The three paper systems are available as one regression campaign. Select a
single system with `--systems` when running on a workstation:

```bash
python benchmark.py \
  input_json_files/benchmark_module_c_reference_campaign.json \
  --assess-module-c --skip-registry-update

python benchmark.py \
  input_json_files/benchmark_module_c_reference_campaign.json \
  --run-module-c --stage screening --systems ZIF-8
```

For `validation.mode: active_learning`, the first call creates separate,
stratified fit, validation, and permanently held-out test splits, plus
empty-framework and isolated-CO2 baselines and CP2K cutoff-test jobs.
`--submit` submits CP2K jobs when a scheduler is configured, or executes them
directly on the current host when `scheduler: local` is configured. MACE
training requires the separate `--train` flag so it cannot start accidentally
on a login node.

```bash
python benchmark.py \
  input_json_files/benchmark_mof5_co2_module_c_active_learning.json \
  --run-module-c --stage active-learning

python benchmark.py CONFIG.json \
  --run-module-c --stage active-learning --submit --resume
```

The ZIF-8 workflow is wrapped in a helper for a directly accessed cluster
without Slurm. Its `setup` mode installs the pinned CP2K package into the
currently active Conda environment. The compatible one-environment pin is
`conda-forge::cp2k=2026.1=ha306f6e_2` together with
`conda-forge::dbcsr=2.9.1=mpi_openmpi_hcf4b7bf_3`. This CP2K build requires
`libdbcsr.so.2.9`, which DBCSR 2.10 does not provide. LibXC and libxc-c are
also pinned to CPU builds of 7.0.0 because 7.1.2 fails during initialization
with this CP2K build. Setup verifies CP2K through MPI and re-imports ASE,
Torch, MACE, MLIP-MC, and optional NequIP. The OVITO application and optional
Python module are reported separately; the Python module is not required
for active learning. The CP2K
configuration uses one local MPI job with 16 ranks; adjust
`mpi_processes_per_job` and `max_parallel_jobs` to the actual node before
production. `start` and `advance` block while their CP2K jobs run, so launch
them in `tmux` or another persistent shell. When the state reaches
`training_prepared`, run `train` on a host with CUDA:

```bash
bash scripts/run_module_c_zif8_active_learning.sh setup
bash scripts/run_module_c_zif8_active_learning.sh assess
bash scripts/run_module_c_zif8_active_learning.sh start
bash scripts/run_module_c_zif8_active_learning.sh status
bash scripts/run_module_c_zif8_active_learning.sh advance

# Only on a host with an accessible CUDA GPU:
bash scripts/run_module_c_zif8_active_learning.sh train

# Only after the state reports dft_validated, also on a GPU node:
bash scripts/run_module_c_zif8_active_learning.sh widom
bash scripts/run_module_c_zif8_active_learning.sh gcmc-pilot
```

If a cutoff test ends with `cutoff_not_converged`, append higher values to
`active_learning.cp2k.cutoff_test_Ry` in the input configuration and resume with
`advance` or `production`. The existing cutoff jobs and data splits are preserved;
only the added cutoffs run. The ZIF-8 configuration includes 1000 and 1200 Ry.
Physical and numerical CP2K settings must remain unchanged when reusing results.

When individual DFT jobs abort with `SCF run NOT converged`, use
`bash scripts/run_module_c_zif8_active_learning.sh retry-scf`, then resume
`production`. The preparation archives failed inputs, outputs, logs and restart
wavefunctions, raises `MAX_SCF` to the configured `max_scf` (1000 for ZIF-8),
and uses `SCF_GUESS RESTART`. Successful jobs and the SCF tolerance are preserved.
Only failures explicitly caused by SCF convergence are prepared for retry.

If CP2K and CUDA are available on the same directly accessed node, the full
adaptation loop can instead be run with one blocking command:

```bash
bash scripts/run_module_c_zif8_active_learning.sh production
```

This resumes an existing state, executes every pending CP2K batch, trains the
three-model committee, and stops at either `dft_validated` or a reproducible
failure state. It does not automatically start Widom or GCMC production.

For example, start a persistent direct-host session with:

```bash
conda activate MOF_sim
tmux new -s zif8-active-learning
bash scripts/run_module_c_zif8_active_learning.sh setup
bash scripts/run_module_c_zif8_active_learning.sh assess
bash scripts/run_module_c_zif8_active_learning.sh production
```

Do not run `start` or `advance` concurrently on two hosts against the same
state directory. The active-learning state updates are intentionally serial.
`assess` checks scientific and structural applicability only. `setup` reports
the actual CP2K, MPI, Python-backend, and CUDA availability on the current
host. During a direct CP2K batch, `status` can be called from a second shell to
count pending, running, completed, and failed calculations.

The 50 initial host/guest configurations are partitioned into 24 fitting,
6 validation, and 20 test configurations. The two isolated baselines are
training-only. The test split is never passed to `mace_run_train`.

The state machine performs CP2K cutoff validation, MACE-MP-0a committee
fine-tuning, held-out energy/force evaluation, and disagreement-based candidate
selection. It records `dft_validated` only after two consecutive passing
rounds. Budget exhaustion produces `adaptation_not_converged` and blocks
automatic Widom/GCMC production. CP2K and MACE are intentionally not launched
by setup or assessment commands.


## Additional Module C Procedures

These focused procedures complement the main [Module C guide](module_c_protocols.md) and
cover convergence analysis, reference comparisons, and model diagnostics.

### Widom convergence runs

Three production templates use independent seeds and 10,000 attempts each.
Each run reports cumulative results after 1,000, 5,000, and 10,000 attempts,
plus non-overlapping block SEM and normal 95% intervals:

```bash
python benchmark.py \
  input_json_files/benchmark_zif8_co2_mlip_mc_widom_10000_seed12345.json \
  --run-mlip-mc --skip-registry-update
```

Repeat with the `seed23456` and `seed34567` input files. Every run writes
`widom_analysis.json`, `widom_convergence.csv`, and
`widom_convergence.png` below its `engine/mlip_mc/widom` directory. Henry
coefficients are reported in both `mol kg^-1 Pa^-1` and
`mmol g^-1 bar^-1`; zero-loading isosteric heat is reported in `kJ mol^-1`.

Aggregate the three independent seeds without manually copying values:

```bash
python -m analysis.mlip_widom_replicates \
  outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_seed12345 \
  outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_seed23456 \
  outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_seed34567 \
  --output-dir outputs/module_C_potential_benchmark/widom_zif8_co2_replicates \
  --compare-references
```

The aggregate uses a Student-t confidence interval across seeds and marks the
result converged only when all configured criteria are met. With
`--compare-references`, it also creates the layered reference report below
`reference_comparison/`.

Compare the pooled result with the matching CRAFTED baselines and the curated
298 K experimental ZIF-8/CO2 isotherm already stored in NIST ISODB:

```bash
python -m analysis.mlip_widom_reference \
  outputs/module_C_potential_benchmark/widom_zif8_co2_replicates/widom_replicate_summary.json \
  --crafted-root CRAFTED-2.0.0 \
  --isodb-root isodb-library \
  --output-dir outputs/module_C_potential_benchmark/widom_zif8_co2_replicates/reference_comparison
```

The comparison writes a layered JSON/CSV report and one plot. CRAFTED is
labelled as a classical simulation baseline, while the Hwang et al. isotherm
is fitted only over the configured low-pressure interval. A locally curated
Goeminne or other DFT-derived Widom result can be added with a repeatable
`--curated-reference reference.json` option. Material, adsorbate, and
temperature are validated before the values are accepted.

The curated reference format is intentionally small and provenance-aware:

```json
{
  "reference_id": "goeminne_zif8_finetuned",
  "label": "Goeminne finetuned NequIP",
  "reference_class": "dft_finetuned",
  "material": "ZIF-8",
  "adsorbate": "CO2",
  "temperature_K": 298.15,
  "metrics": {
    "isosteric_heat_zero_loading_kj_mol": {
      "value": 14.0,
      "uncertainty": 0.3
    }
  },
  "provenance": {
    "doi": "10.5281/zenodo.7904959",
    "model": "model_ZIF8_N=1000.pth"
  }
}
```

The numeric values above only demonstrate the schema and must be replaced by
values obtained at the same temperature and with a documented protocol.

### D3 energy diagnostics

When matching no-D3 and D3 runs use the same seeds, diagnose the potential
change configuration by configuration from their binary Widom traces:

```bash
python -m analysis.mlip_widom_energy_diagnostics \
  --baseline-run outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_seed12345 \
  --baseline-run outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_seed23456 \
  --dispersion-run outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_with_dispersion_seed12345 \
  --dispersion-run outputs/module_C_potential_benchmark/runs/zif8_co2_mlip_mc_widom_10000_with_dispersion_seed23456 \
  --output-dir outputs/module_C_potential_benchmark/widom_zif8_co2_d3_energy_diagnostics
```

The diagnostic validates that paired records contain identical atom positions,
then reports the D3 interaction-energy contribution, its distance dependence,
effective sample size, and concentration of Boltzmann weight. It also exports
the highest-weight configurations as an extended XYZ trajectory for inspection
in OVITO. This comparison uses energies already present in the completed runs
and therefore does not require another MACE calculation.

### Fine-tuned NequIP reference

The Goeminne ZIF-8 model is treated as an interaction-energy model, not a
general total-energy model. Its configurations therefore set
`energy_mode: interaction_direct`: isolated framework and CO2 baseline calls
return zero, while combined host-guest structures are evaluated by NequIP.
This matches the reference workflow and avoids subtracting unrelated baseline
energies a second time. No additional D3 correction is applied to this model.
The published checkpoint also distinguishes framework atoms from guest atoms
through model labels: physical CO2 is stored as O-C-O but evaluated as
Os-Co-Os. These are type labels, not chemical substitutions. The workflow
preserves the physical masses, uses physical O/C van der Waals exclusion
radii, and rejects a run unless the 276-atom ZIF-8 cell, cell dimensions, and
guest labels satisfy the configured model input contract.

The reproducibility archive is about 1 GB, but setup uses HTTP byte ranges to
read its ZIP directory and transfer only the roughly 1 MB
`model_ZIF8_N=1000.pth` member. The member CRC is verified and the resulting
SHA-256 is recorded below the ignored `external/` directory. If byte ranges are
unavailable, setup falls back to the complete archive and verifies its MD5.
It also installs the pinned legacy NequIP loader in the active environment:

```bash
bash scripts/run_zif8_nequip_reference.sh setup
```

The supplied configurations use CPU for local execution. On a GPU cluster,
set the model `device` to `cuda` in the configurations before running. The
legacy model mapping includes all seven exported types (H, C, N, O, Co, Zn, Os).
Run the gates in order. The smoke run checks model loading;
the 10,000-trial pilot checks sign, magnitude, sampling stability, and restart
files. Only then start the paper-length protocol (273 K, 100,000 insertions per
seed):

```bash
bash scripts/run_zif8_nequip_reference.sh smoke
bash scripts/run_zif8_nequip_reference.sh pilot
bash scripts/run_zif8_nequip_reference.sh paper
```

Three seeds are included for an uncertainty estimate; the cited MLIP-MC paper
uses 100,000 Widom insertion attempts for its reported protocol. Aggregate the
paper runs after synchronization:

```bash
python -m analysis.mlip_widom_replicates \
  outputs/module_C_potential_benchmark/runs/zif8_co2_nequip_finetuned_widom_100000_typed_v1_seed12345 \
  outputs/module_C_potential_benchmark/runs/zif8_co2_nequip_finetuned_widom_100000_typed_v1_seed23456 \
  outputs/module_C_potential_benchmark/runs/zif8_co2_nequip_finetuned_widom_100000_typed_v1_seed34567 \
  --output-dir outputs/module_C_potential_benchmark/widom_zif8_co2_nequip_reference
```

For a cheaper failure-mode check, compare the fine-tuned model against the
stored MACE no-D3/D3 energies only on the exported high-weight structures:

```bash
python -m analysis.mlip_reference_configuration_benchmark \
  --structures outputs/module_C_potential_benchmark/widom_zif8_co2_d3_energy_diagnostics/widom_d3_top_weight_configurations.extxyz \
  --model external/models/goeminne_zif8/model_ZIF8_N=1000.pth \
  --framework-atoms 276 \
  --temperature-k 273 \
  --device cuda \
  --loader legacy \
  --species-map identity \
  --supercell 2 2 2 \
  --supercell-count 5 \
  --output-dir outputs/module_C_potential_benchmark/widom_zif8_co2_reference_configuration_check
```

The supercell check detects a finite-cell or periodic-neighbourhood artefact.
The exported structures are deliberately selected from the dominant D3 tail,
so their MAE diagnoses that failure mode but is not an unbiased test-set MAE.

### Cluster-ready ZIF-8 benchmark

The complete corrected validation matrix can be started from the repository
root. Setup downloads and verifies the Goeminne and MACE-DAC checkpoints in
the active environment; smoke checks the model-specific atom typing;
production executes the original nine independent 100,000-insertion runs
sequentially on one GPU:

```bash
conda activate MOF_sim
bash scripts/run_module_c_zif8_benchmark.sh setup
bash scripts/run_module_c_zif8_benchmark.sh smoke
bash scripts/run_module_c_zif8_benchmark.sh production
```

After the GoldDAC screening, run the selected MACE-DAC model without an
additional D3 correction first as a smoke test and then with three independent
100,000-insertion seeds:

```bash
bash scripts/run_module_c_zif8_benchmark.sh dac-setup
bash scripts/run_module_c_zif8_benchmark.sh dac-smoke
bash scripts/run_module_c_zif8_benchmark.sh dac-production
```

`bash scripts/run_module_c_zif8_benchmark.sh dac` combines MACE-DAC setup,
smoke, and production. The `all` mode additionally includes this MACE-DAC
matrix.

After synchronizing the run directories back to the local repository, create
all replicate, convergence, and layered reference comparisons with:

```bash
bash scripts/analyze_module_c_zif8_benchmark.sh
```

The matrix contains three matched-seed runs for fine-tuned NequIP, MACE-MP-0a,
and MACE-DAC at 273 K, plus three fine-tuned NequIP runs at 298.15 K for the
experimental low-pressure comparison. The analysis script includes MACE-DAC
automatically once all three results are present. The source hierarchy and DOI
provenance are stored in `data/references/module_c_zif8_co2.json`.

The fine-tuning study by Kaur et al. supports the later method of starting from
MACE-MP-0 and adapting it with a small, high-quality data set. It does not
provide ZIF-8/CO2 adsorption labels. An adsorption-specific MACE model must
therefore be trained on framework-guest interaction energies and validated on
held-out configurations before it can replace the Goeminne reference model.


## MOF-5 / CO₂: three-model GPU pilot

This package runs MH-Foundation, POLAR-Foundation, and POLAR-Stage-1 on the same MOF-5 structure. It is a new, bounded protocol study, not a continuation of the previous isotherms or an already validated adsorption model.

## Run on the cluster

Transfer the `umof_mof5_pilot.tar.gz` archive to the cluster and extract it:

```bash
tar -xzf umof_mof5_pilot.tar.gz
cd umof_mof5_pilot
```

Activate the environment used for the successful GPU diagnostics: CUDA PyTorch, MACE 0.3.16, graph_longrange 0.4.0, MLIP-MC 0.1.3, ASE, NumPy, and SciPy. The package contains all three sets of model weights, structures, and Python files. It downloads nothing and submits no scheduler jobs.

First check without running a GPU calculation:

```bash
python -m modules.module_c_mlips.guarded_pilot check --directory .
```

Then start **inside a GPU allocation with a visible GPU**:

```bash
bash run_gpu.sh
```

The run is finite and proceeds sequentially:

1. Energy checks for all three models on 60 fixed geometries: CO₂ dimers, approach to a problematic framework contact, deterministic pore positions, and archived states.
2. A technical GCMC test per model with 20 equilibration and 40 production steps.
3. Only after the checks pass: nine pilot runs at **1 bar and 298 K**, three models × three new seeds, each with 20000 equilibration and 40000 production steps. This is 540000 pilot MC steps in total.
4. Analysis using chain diagnostics, effective sample sizes, production halves, and independent seed intervals.

All jobs run serially on the visible GPU. For planning, the earlier 60000-step runs took roughly a few hours per job; the new POLAR float64 run may be slower. A short allocation may complete only part of the work. There is no unlimited extension, and the full pressure series is not started automatically.

## Run in stages and resume safely

Alternatively, run individual phases:

```bash
python -m modules.module_c_mlips.guarded_pilot scan --directory . --max-jobs 3
python -m modules.module_c_mlips.guarded_pilot smoke --directory . --max-jobs 3
python -m modules.module_c_mlips.guarded_pilot pilot --directory . --max-jobs 1
python -m modules.module_c_mlips.guarded_pilot report --directory .
```

`--max-jobs 1` limits the number of newly started jobs, not the number of existing results. Re-running reuses fully completed jobs with identical inputs and runtime environments. Interrupted jobs restart from their original seed in a new `attempt-*` directory. Partial chains are retained but are not counted as additional seeds. The MC package's RNG state is not fully saved, so bitwise identical continuation is not claimed.

After the scan and smoke phases pass, the nine pilot jobs can also be run individually with `--job-index 0` through `--job-index 8`. Each index identifies one model/seed pair. Concurrent jobs each require their own GPU allocation; do not also run the serial launcher against the same results.

## Fixed protocol

- All models use **float64**, the same MOF-5 cell, rigid CO₂, and model-specific isolated-gas energies in a nonperiodic 30 Å cell.
- Insertion/deletion acceptance includes the full fugacity/volume/particle-number factor in the logarithm. Peng–Robinson supplies the fugacity; there is no silent ideal-gas fallback.
- The exclusion threshold is the sum of ASE van der Waals radii minus 0.35 Å **per atom**. Exact values are in `pilot.json`. This is the preselected original MLIP-MC approximation, not a threshold adapted to CRAFTED. The previous 0.8 covalent-radii threshold is not used.
- This changed exclusion rule and shared float64 precision prevent direct pooling with historical runs. Agreement with a reference alone does not validate the new rule.
- An interaction energy below −2 eV per guest in an allowed scan state blocks release. The same coarse anomaly screen aborts an MC calculation if triggered during an energy call. It is **not an accuracy criterion** or an additional MC rejection step; energies are not clipped or removed afterward.
- Even after scans pass, coverage is finite: untested positions, orientations, and high loadings may still be problematic. Saved MC checkpoints are also checked against the exclusion rule.
- Model, code, configuration, and probe files are frozen by SHA-256. The pilot never replaces missing fine-tuned weights with downloaded foundation weights.



## Results and decision

Progress and errors are recorded under `results/scan`, `results/smoke`, and `results/pilot`, in each attempt's `worker.log`. A failed scan does not start pilot runs. If an error occurs, return the log and the corresponding `result.json`, if available; do not simply relax the energy threshold.

The report is in `report/REPORT.md` and `report/assessment.json`. Each chain must reach at least 20 estimated effective samples, a sufficiently narrow block interval, and low drift between halves. In addition, the 95% Student-t interval across the three seed means must meet a tolerance of max(0.02 mmol/g, 20%). Passing does not establish equilibrium, and a single pressure point does not establish isotherm accuracy.

After completion, copy back `results/`, `report/`, `pilot.json`, and `bundle_manifest.json` in full. Decide whether additional pressure points or different sampling budgets are warranted only after reviewing these data.

## Prepare locally

Local checks before packaging: 36 automated tests passed; a real MH-Foundation scan with 60 geometries and a real 60-step GCMC functional test passed on CPU. The functional test accepted insertions, deletions, translations, and rotations; three checkpoint structures met the fixed exclusion rule. This is not a convergence test. The new POLAR GPU run and the full nine-job pilot have not been run locally, so GPU preflight checks are mandatory before production starts.

From the project checkout:

```bash
python -m modules.module_c_mlips.guarded_pilot prepare --directory reports/umof_mof5_pilot
```

The target directory must be new. The original three-model JSON remains the documented model selection; its general campaign execution path is explicitly blocked for this comparison to prevent accidental runs with different rules.


## MOF-5 / CO2: single-seed pressure series

This configuration compares MH pretrained, POLAR pretrained, and POLAR Stage 1
at 298 K and **0.1, 0.5, 1, 5, and 10 bar**. Exactly one MC seed (`49979687`)
is used per model and pressure: **15 scientific runs** in total, each with
20000 equilibration and 40000 production steps (900000 MC steps). This is in
addition to three energy scans and 15 short technical tests. All pressure
points, including 1 bar, are run in a new results directory. Results from the
old bundle are not carried over automatically.



## Prepare locally from the project

```bash
python -m modules.module_c_mlips.guarded_pilot prepare \
  --config input_json_files/benchmark_mof5_co2_umof_single_seed_isotherm.json \
  --directory reports/umof_mof5_single_seed_isotherm
```

This does not start a GPU calculation. The target directory must be new. As
with the original pilot, the local model weights, existing cluster bundle, and
diagnostic probes are required. This creates a standalone bundle and
`reports/umof_mof5_single_seed_isotherm.tar.gz` with its SHA-256 file. Copying
only the JSON is not sufficient: the old frozen launcher supports only one
pressure and three seeds. The new bundle includes the adapted code.

## Run on the cluster

Transfer the archive, extract it in the desired working directory, and activate
the previously successful MOF_sim environment:

```bash
tar -xzf umof_mof5_single_seed_isotherm.tar.gz
cd umof_mof5_single_seed_isotherm
python -m modules.module_c_mlips.guarded_pilot check --directory .
```

Inside a GPU allocation with a visible GPU:

```bash
bash run_gpu.sh
```

All jobs run serially. After the scan and smoke tests pass, individual pilot
jobs can be started with `pilot --directory . --max-jobs 1` or `--job-index 0`
through `14`. The order is model, pressure, seed. Fully completed jobs from
the same bundle are reused; interrupted attempts restart with the original
seed. There is no automatic extension.

## Scope and interpretation

This is a **screening study**, not a final isotherm validation. One seed does
not provide variation across independent chains. The report therefore gives
no 95% seed intervals and cannot meet the seed precision target. Single-chain
diagnostics are retained. Apparently stable chains alone do not establish
equilibrium; model differences remain descriptive.

The models, heads, float64 precision, rigid MOF-5 and CO2, fugacity, overlap
rule (ASE van der Waals radius minus 0.35 Å per atom), and anomaly abort below
−2 eV interaction energy per guest match the new 1-bar pilot. CRAFTED UFF/DDEC
is a classical simulation reference. No additional epochs are trained.
Historical runs with a different overlap rule are not included in this
pressure series.

Results: `results/`; summary report: `report/REPORT.md`,
`report/assessment.json`, `report/points.csv`, and `report/seeds.csv`. For later
plots and independent review, copy back the entire bundle with all results,
`pilot.json`, and `bundle_manifest.json`.


## Module C – Scientific Results

### uMOF Fine-Tuning: Atomic Reference Energy (E₀) Diagnostics

#### Objective

Following the MACE fine-tuning guidance ([Ref. 12](../references.md#ref-mace-finetuning-guide)), a retrospective isolated-atom energy diagnostic was performed to investigate potential causes of the unsatisfactory fine-tuning results.

The diagnostic compares the predicted energies of nine isolated elements (Al, C, Cu, H, Mg, N, O, Zn, and Zr) against the published uMOF r2SCAN-D4 reference energies. Both foundation models and their corresponding 25% fine-tuned checkpoints were evaluated using float32 and float64 precision.

This analysis assesses the consistency of the effective atomic reference energies in the final checkpoints rather than the correctness of the original E₀ initialization. Its purpose is to identify potential failure mechanisms, not to optimize or retrain the models.

To investigate the deterioration in energy and force prediction accuracy observed after fine-tuning, the predicted energies of isolated atoms were compared against the corresponding r2SCAN-D4 atomic reference energies. This diagnostic assesses whether fine-tuning introduces a mismatch in the effective atomic reference energies (E₀).

#### Results

| Model | Mean residual (meV/atom) | RMSE (meV/atom) |
|---|---:|---:|
| uMOF-MH Foundation | — | 0.23 |
| uMOF-MH Fine-tuned | −68.9 | 110.6 |
| uMOF-POLAR Fine-tuned | −60.9 | 176.9 |

The uMOF-MH foundation model reproduces the isolated-atom reference energies with high accuracy. After fine-tuning, the RMSE increases substantially, indicating a mismatch between the predicted and reference atomic energies.

Both fine-tuned models exhibit negative mean residuals, indicating a systematic underestimation of isolated-atom energies. The POLAR results remain preliminary because a spin multiplicity of 1 was assumed for all isolated atoms.

#### Interpretation

The observed deviations are consistent with a shift in effective atomic reference energies during fine-tuning. According to the MACE documentation, correct initial E₀ values do not necessarily guarantee accurate isolated-atom predictions after multi-head fine-tuning, since learnable bias contributions may also change during training.

However, the current diagnostic cannot distinguish between incorrect initialization and reference-energy drift introduced during fine-tuning.

A composition-dependent constant energy offset may contribute to absolute total-energy errors. Such an offset cancels when comparing configurations with identical atomic composition. It also cancels in consistently calculated host–guest interaction energies when the same model is used for the combined system and its isolated components.

Furthermore, constant energy offsets do not affect atomic forces, since forces are calculated from spatial energy gradients. Consequently, the observed deterioration in force prediction accuracy cannot be explained by a pure E₀ mismatch alone.

#### Implications for adsorption simulations

- Absolute total-energy errors may partly originate from atomic reference-energy deviations.
- A constant E₀ mismatch alone does not explain incorrect adsorption energies, Henry coefficients, or GCMC loadings when energy differences are evaluated consistently.
- Increased force errors indicate additional inaccuracies in the learned potential energy surface.
- Fine-tuned models require further validation before they can be considered reliable replacements for the foundation models in adsorption simulations.

#### Limitations of the diagnostic analysis

- The isolated-atom diagnostic identifies an effective atomic reference-energy mismatch but does not establish its origin.
- The relative contributions of incorrect E₀ initialization and changes during fine-tuning remain unresolved.
- The POLAR results are preliminary due to the assumed spin multiplicity of 1.
- A constant atomic energy offset cannot explain the observed increase in force prediction errors.
- Additional sources of error may include insufficient training-data coverage, changes in the learned potential energy surface, or the fine-tuning configuration. These remain possible explanations rather than confirmed causes.
- The diagnostic does not establish a direct causal relationship between the atomic reference-energy mismatch and deviations in adsorption predictions.

[comment]: <> (The diagnostic results are recorded in `outputs/module_C_umof_isolated_atom_screen_20261124/summary.json`.)

#### Conclusion

The retrospective analysis identified a substantial atomic reference-energy mismatch in the fine-tuned uMOF-MH model, with preliminary evidence of a similar mismatch in uMOF-POLAR.

This finding provides a possible partial explanation for the increased absolute energy errors. However, the deterioration in force prediction accuracy indicates that additional inaccuracies in the learned potential energy surface are present.

The atomic reference-energy mismatch alone is therefore insufficient to explain the unsatisfactory fine-tuning and adsorption results. The precise contributions of the individual error sources remain unresolved.

The purpose of this analysis is to characterize the limitations of the evaluated fine-tuned checkpoints rather than to develop or optimize further models.
