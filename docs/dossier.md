# MOF adsorption benchmark 




This dossier brings together four related but distinct research questions: single-component adsorption, gas-mixture selectivity and active learning, machine-learned interatomic potentials, and flexible-framework adsorption. The evidence supports bounded conclusions for the tested materials and conditions; it does not establish a general validation of MOF adsorption predictions.

## Contents

| Section | Pages |
|---|---:|
| Front matter: cover, contents, module status | 1-2 |
| Scientific Workflow and Decision Rationale | 3-5 |
| Module A - Single-Component Adsorption | 6-9 |
| Module B - Gas Mixture Selectivity and Active Learning | 10-16 |
| Module C - Interatomic Potential Benchmarks and MLIP Adsorption | 17-24 |
| Module D - Flexible-Framework Adsorption | 25-31 |
| Project References | 32-35 |
| Optional appendix: Validation Workflows | 36-38 |

## Project overview and status

### Module A - Single-component adsorption

**Status: baseline demonstrated.** The current MOF-5/CO₂ calculation covers eight pressures with two independent seeds. Across six matched CRAFTED UFF/DDEC points, the mean relative deviation is 13.34%. NIST records with unspecified uptake basis remain comparison context, not a pooled target. The literature comparison draws on the CRAFTED database and data release and source-level NIST records [15, 23, 24].

### Module B - Mixtures and active learning

**Status: mixture workflows and selected comparisons demonstrated; broader validation remains open.** In the one-trajectory active-learning pilot, random selection had lower component-loading RMSE while active learning had lower selectivity MAE. The separate three-seed 10/90 CO₂/N₂ comparison broadly tracks a matched NIST simulation record from about 3–20 bar after converting absolute to excess uptake; that conversion and the reference's missing uncertainty bounds limit quantitative claims. The active-learning method is related to published mixture-adsorption work [18], and the matched mixture record is from Martín-Calvo et al. [27].

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

### Module C - MLIP potential benchmarks and adsorption

**Status: selected potential and adsorption screens completed; no generally validated model.** In the MOF-5/CO₂ 1-bar three-model pilot, pretrained uMOF-MH is closest to the classical reference at 0.536 ± 0.209 mmol/g versus 0.830 mmol/g, a descriptive −35.5% deviation. Its individual chains pass, but the between-seed precision target does not. This makes it a candidate for further validation, not a production-validated model. The model provenance and classical comparison draw on uMOF and CRAFTED sources [10, 15, 23].

### Module D - Flexible-framework adsorption

**Status: screening and documentation complete; workflow implementation and scientific validation remain open.** The 54-case classical campaign completed technically, but only 12 cases passed the short-window stationarity diagnostic. The latest coupled YAFF runs showed no NP-to-LP opening at 5 or 7 bar across two seeds. A stable CO₂-loaded NP phase, a breathing transition, and an equilibrated phase-resolved isotherm have not been established. The relevant MIL-53 adsorption and structural literature includes Boutin et al., Stracke and Evans, and Yot et al. [31, 32, 33].

### Overall interpretation

The modules provide complementary methods and screening evidence, not one end-to-end proof of predictive accuracy. The most direct cross-reference evidence is the qualified Module B 10/90 mixture comparison. Module A remains limited by seed precision; Module C by sampling and model sensitivity; Module D by unresolved phase stability, transition sampling, and reference comparability. Conclusions should stay specific to each system, model, observable, and condition. 

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

# Scientific Workflow and Decision Rationale

This guide describes how to follow a benchmark from its scientific question to
the claim supported by its results. It shows what scientific evidence each step is intended to produce. A workflow may omit stages that do not apply to its question. (Module A, Module B, Module C, Module D)

## Evidence pipeline

| Stage | What happens | Why it matters | Record in the campaign | Project examples |
|---|---|---|---|---|
| 1. Define the question | State the material, property, model or method being assessed, and the intended comparison. | Keeps the calculation tied to a testable claim rather than to available outputs. | Target quantity, system, conditions, and scope of the claim. | Module A, Module B, Module C, Module D |
| 2. Design the comparison | Select structures, models, reference data, thermodynamic conditions, adsorption basis, data splits, seeds, and controls. | These choices define what can fairly be compared and what uncertainty can be assessed [15, 24]. | Configuration, source and version for each choice; alternatives considered where known. | Validation, Module B, Module C |
| 3. Check applicability and provenance | Resolve assets and verify that the structure, model coverage, parameters, and reference are suitable for the chosen workflow. | Prevents a technically executable run from being mistaken for a scientifically applicable one. | Resolved plan, asset identities or hashes, exclusions, assumptions, and unresolved checks. | Module C applicability, Module D structure evidence |
| 4. Verify execution technically | Run dry-run or smoke checks before production calculations. | Detects setup and integration failures cheaply; it does not establish physical accuracy or convergence. | Exact check performed and its pass/fail status, kept separate from production results. | Testing, Module A |
| 5. Produce evidence | Run the selected simulation, model evaluation, or training workflow with its archived inputs and settings. | Reproducible outputs require the model, settings, seeds, and conditions to remain identifiable. | Run IDs, software/environment, model/checkpoint, inputs, logs, seeds, and completion state. | Outputs, Module D |
| 6. Analyze with matched quantities | Compute metrics and compare only compatible materials, conditions, units, and adsorption definitions. | A mismatch in reference or observable can change the apparent ranking or error [15, 16, 17, 24]. | Metric definition, sign convention, unit, reference matching rule, and exclusions. | Validation, Module A, Module B |
| 7. Validate uncertainty and limits | Check independent seeds, sampling diagnostics, held-out data, reference provenance, and sensitivity controls as applicable. | A completed calculation or small error alone does not establish convergence, generalization, or physical validity [13, 18, 31, 32, 33]. | Which criteria passed, which failed, and what the check cannot establish. | Validation, Module C, Module D |
| 8. State the bounded conclusion | Summarize the result at the same scope as the evidence. | Keeps conclusions from extending beyond the materials, conditions, or tests actually run. | Claim, supporting artifacts, limitations, and next evidence needed. | Module A, Module B, Module C, Module D |

## Explain decisions without inventing intent

For each consequential protocol choice, distinguish its source and status. This is the project's reporting convention; the module chapters illustrate it with paper-derived settings, project choices, implementation limits, and open checks. 

| Decision record | Question to answer |
|---|---|
| Choice | What was selected, including the exact configuration value or artifact? |
| Basis | Does it follow a cited paper, a published dataset, a software constraint, a controlled comparison, or a project-specific choice? |
| Rationale | What question does this choice help answer, and why is it appropriate for that question? |
| Evidence | Which paper, input file, test, result, or code path supports the description? |
| Consequence | Which comparisons or claims does the choice permit, and which remain unsupported? |

If the repository records a choice but not its original motivation, say that the
rationale is undocumented. A later scientific explanation may justify a new
protocol, but should not be presented as the historical reason for an old run.
Keep paper-derived settings separate from project choices and implementation
constraints, especially when reproducing a published method. 


## How the pipeline differs by module

| Module | Scientific path | Why the stages are distinct | Module source |
|---|---|---|--|
| A | Single-component adsorption in a rigid framework → loading/isotherm analysis → compatible reference and sampling checks. | A single gas isolates the configured adsorption question from mixture competition; it still does not validate every material or force field. | Module A |
| B | Mixture conditions → component-resolved GCMC → uptake and selectivity → optional surrogate/active-learning loop → held-out evaluation. | Component loadings and selectivity are separate observables. Active learning tests whether selected simulations improve a defined prediction task within a budget. | Module B |
| C | Potential test or training → static energy/force assessment →, where applicable, Widom or GCMC adsorption → separate sampling and reference validation. | Static errors, low-loading properties, and isotherms test different parts of the workflow; success at one stage does not imply success at another. | Module C |
| D | Define rigid/flexible or paper-profile question → prepare the corresponding MD/GCMC or imported-data path → validate structure evolution and adsorption separately. | Planning, technical completion, stationarity, and scientific validation are different statuses. Paper-profile parameters and project diagnostics must remain distinguishable. | Module D |

Use the module pages for the current workflow boundary and the specific
validation rules: Module A, Module B,
Module C, and Module D. Personal
research reviews and audit notes are maintained separately and are not part of
the manuscript or documentation package.




<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

# Module A: Single-Component Adsorption

## 1. Objective and scope

Module A establishes the classical rigid-framework adsorption baseline of the benchmark. It evaluates pressure-dependent uptake of a single adsorbate in a metal–organic framework (MOF) using grand canonical Monte Carlo (GCMC). By excluding competition between guest species and framework motion, the workflow provides a controlled starting point for the mixture, potential and flexibility studies in Modules B–D. This restriction is a modeling assumption rather than a statement that all MOFs are rigid under adsorption conditions.

The default example is CO₂ in MOF-5 (IRMOF-1); ZIF-8 also has representative configurations and tests. Other materials can be prepared when the corresponding structure, charges, force field and molecular definition are available and compatible. Material availability does not imply validated adsorption predictions. 

## 2. Scientific background and methodology

### 2.1 Thermodynamic ensemble

GCMC samples configurations at fixed temperature, volume and reservoir chemical potential, allowing the number of adsorbate molecules to fluctuate. At equilibrium, the mean guest population determines the absolute loading. Pressure is a reservoir condition; fugacity is the corresponding effective pressure entering the chemical potential. The specific reservoir treatment must be taken from the resolved configuration rather than assumed to be ideal [1].

For a mean guest count $\langle N\rangle$ and a dry framework mass $M_\mathrm{host}$ in kg per simulation cell, the absolute gravimetric uptake is

$$q_\mathrm{abs}=\frac{\langle N\rangle}{N_A M_\mathrm{host}}.$$

The resulting unit is mol kg⁻¹ (numerically equal to mmol g⁻¹). Excess uptake is a distinct observable requiring a consistent gas density and adsorption-volume convention. The evaluation configuration controls these choices; the equation above defines the physical quantity and is not a claim that every reference uses the same convention [15, 23, 24].

### 2.2 Classical simulation model

The workflow resolves a periodic framework structure, atomic charges, nonbonded force-field parameters and a guest molecular model. LAMMPS executes the configured rigid-framework GCMC simulation [1]. The framework positions and cell remain fixed; structural relaxation and flexible adsorption are addressed separately in Module D.

The common normalizer supplies UFF as the default force field, CO₂ at 298.15 K and a standard pressure grid. These are configuration defaults, not universal recommendations. The actual resolved asset sources, guest model, charge scheme, cutoff, electrostatic treatment, cell size, reservoir settings and sampling budgets must accompany each reported isotherm. The input files and logs, rather than defaults, are authoritative for completed runs. 

### 2.3 Sampling and uncertainty

Each pressure point requires equilibration and production sampling. Independent random seeds allow assessment of variability between realizations, whereas time-series diagnostics examine sampling within a realization. The common convergence configuration defaults to three replicates and a 5% relative confidence-interval target for single-component calculations. These are operational precision settings; neither their satisfaction nor a stable-looking mean establishes equilibrium. 

## 3. Software implementation

`modules/module_a_adsorption.py` provides Module A-specific helpers. Shared preparation, execution and evaluation are handled by `pipeline/`, `resolvers/`, `engines/` and `analysis/`. The registry selects Module A for ordinary single-component rigid GCMC configurations. 

The workflow resolves the material and guest assets, checks cell/cutoff compatibility, converts structures and generates LAMMPS data, force-field includes and molecular templates. A missing parameter or charge must not be silently invented. 

Run from the repository root:

```bash
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
python benchmark.py input_json_files/benchmark.json --prepare --skip-registry-update
python benchmark.py input_json_files/benchmark.json --run-test --skip-registry-update
```

The dry run inspects the plan; preparation materializes inputs; the smoke test verifies execution. Use `--run-isotherm` only after reviewing the physical model and sampling settings. Use a distinct run ID to preserve earlier results. 

## 4. Experimental design and validation

The supplied MOF-5/CO₂ example is the starting benchmark. A reproducible comparison must specify temperature, pressure grid, cell representation, charge scheme, force field, guest model, equilibration and production settings, seed list and loading basis. The archived run configuration, evaluated isotherm, and convergence report are the sources for the production values cited here.

CRAFTED provides simulated adsorption isotherms, not experimental ground truth. NIST ISODB records may provide experimental or simulation references; the original publication determines their interpretation. Match material identity, structural state, adsorbate, temperature, pressure range, units and absolute/excess definition before calculating reference deviations [15, 23, 24].

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

| Metric | Interpretation |
|---|---|
| Uptake and isotherm | Mean loading and pressure dependence |
| Independent-seed uncertainty | Statistical precision of the reported loading |
| Reference deviation | Agreement with a compatible reference, not proof of equilibrium |
| Runtime | Recorded cost under the specified execution settings |
| Applicability | Availability and compatibility of inputs, not physical accuracy |


## 5. Documented evidence and discussion

### 5.1 Adsorption isotherm and reference comparison

The current MOF-5/CO₂ run contains eight pressures and two independent seeds. The comparison below places the GCMC curve beside the CRAFTED UFF/DDEC reference and four NIST ISODB records for IRMOF-1/CO₂ at 298 K. The curves show a broadly similar pressure-dependent uptake and order of magnitude across much of the shared range. They are not identical: deviations grow at higher pressure, and one NIST record is explicitly excess while most selected NIST records do not specify the uptake basis in the stored metadata. This is a consistency check, not a pooled reference curve or a claim that every reference agrees quantitatively. The literature sources are Wells and Chaffee, Mullen et al., Babarao and Jiang, and Martín-Calvo et al. [15, 23, 24, 27, 28, 29, 30].

![MOF-5/CO₂ GCMC isotherm compared with CRAFTED and NIST ISODB records at 298 K. GCMC error bars show sample standard deviation over two seeds; NIST records retain their reported uptake basis.](figures/module_a/mof5_co2_crafted_nist_reference_context.png)

The CRAFTED reference is a matched classical simulation benchmark. Over its six matched points from 0.1 to 10 bar, the two-seed run reports a mean relative deviation of 13.34%. The separate NIST records provide context only: three selected records have unspecified adsorption basis, and the 10.1039/b807470d record is reported as excess. Do not combine these into a single error metric. The relevant literature sources are [15, 23, 24, 27, 28, 29, 30].

### 5.2 Seed reproducibility and convergence

The GCMC error bars show only the observed standard deviation across two seeds, not a 95% confidence interval. The run's convergence rule requires at least three seeds; none of its eight pressure points qualifies yet, so the plotted curve is descriptive. 

![Between-seed spread for the two-seed MOF-5/CO₂ isotherm. Error bars are the sample standard deviation; two seeds are not enough to pass the convergence rule.](figures/module_a/mof5_co2_two_seed_spread.png)

 Shared classical parity tests compare Module A and Module C energies and atomwise forces using identical UFF/DDEC settings, a 12.8 Å cutoff and PPPM accuracy of 1e-4. These are deterministic baseline checks, not evidence that stochastic adsorption averages agree. 



## 6. Limitations

Rigid-framework GCMC cannot describe adsorption-induced structural relaxation or breathing. Predictions depend on the selected force field, charge model, cell size and sampling quality. Reference agreement may be affected by sample differences and incompatible loading definitions. Technical execution alone does not establish physical accuracy.

## 7. Reproducibility and outputs

Retain the input JSON, resolved model assets, generated LAMMPS input, seeds, logs, trajectories, restart files and evaluation reports.




# Module B: Gas Mixture Selectivity and Active Learning

## 1. Objective and scope

Module B extends the rigid-framework adsorption workflow to multicomponent mixtures and investigates whether uncertainty-driven active learning (AL) can reduce the simulation effort required to predict adsorption landscapes. Separate campaigns are maintained for each physical model and material. A surrogate trained for one MOF is not assumed to generalize to another. The general workflow supports arbitrary component lists for which compatible molecular definitions and interaction parameters exist, including zero mole fractions. Flexible guests are supported through a separate restricted backend; flexible frameworks belong to Module D.

The approach is related to the published mixture-adsorption active-learning study [18], but the noise-aware workflow is an adaptation rather than an exact reproduction. 

## 2. Scientific background and methodology

### 2.1 Multicomponent GCMC

The reservoir is defined by temperature $T$, total pressure $P$ and gas-phase mole fractions $y_i$, with $\sum_i y_i=1$. The component fugacity is

$$f_i=y_iP\phi_i(T,P,\mathbf y),$$

where $\phi_i$ is evaluated using the multicomponent Peng–Robinson equation of state or replaced by an explicitly supplied fugacity. The vapor root is the default; optional symmetric binary interaction parameters are supported. Selecting an EOS root does not constitute a phase-stability calculation. No independent pure-gas EOS fallback is used for mixtures [37].

The rigid-guest path uses one LAMMPS `fix gcmc_*` per active component. Component-specific atom types keep molecule counts distinguishable even when species share pseudoatom definitions. Framework coordinates and cell vectors remain fixed. Molecular definitions, charge and force-field assets are resolved through the shared Module A pipeline; conflicting parameters are rejected [1].

For component mean loadings $q_i$, adsorption selectivity is defined as

$$S_{i/j}=\frac{q_i/q_j}{y_i/y_j}.$$

Component loadings, total loading and selectivities are separate observables. Selectivity involving an absent component or a zero denominator is undefined, rather than a finite prediction. At a pure-component boundary, the absent component has exactly zero uptake.

### 2.2 Candidate generation and surrogate

The general schema-2 campaign generates a reproducible candidate pool of 4,096 scrambled Sobol points (seed 2026), with logarithmic pressure, Dirichlet(1) composition coverage and optional linear temperature. Explicit candidates are also supported. The production CO₂/N₂ designs add pure-component boundaries and use maximin initial coverage before adaptive selection. 

A separate Gaussian process (GP) models each component's `log1p`-transformed loading. Seed-derived uncertainties provide observation-specific noise. In the earlier schema-1 CO₂/N₂ implementation, the documented kernel is Matérn-5/2, the inputs are scaled log-pressure and composition, and the per-observation `alpha` variance is transformed consistently with the target. Its back-transformed predictions are posterior medians. Kernel and optimizer settings for a particular schema-2 campaign should be taken from its recorded profile/state; the legacy kernel is not assumed to apply to every profile. 

The general noise-aware acquisition selects the candidate with the largest component-relative latent predictive interval, excluding zero-fraction components. The loading denominator is floored near zero; the documented legacy floor is 0.05 molecules/cell. The model does not estimate cross-component GP covariance, so ratios of GP predictions have no claimed joint confidence interval. 

### 2.3 Simulation uncertainty and precision

Component means are evaluated using 95% Student-t intervals across independent seeds; selectivity uses paired-seed Fieller intervals for ratios of means. Unbounded or undefined intervals for active, defined pairs cannot demonstrate adequate precision. The production campaigns additionally combine between-seed variation with autocorrelation-informed batch uncertainty from raw time series. 

For independent seed means with sample variance $s^2$ and within-seed standard errors $u_k$, the documented conservative combination can be expressed as

$$u_\mathrm{combined}^2=\frac{s^2}{n}+\frac{\sum_{k=1}^{n}u_k^2}{n^2}.$$

This construction may count finite-sampling noise twice because the dispersion of seed means already includes within-run sampling uncertainty. It is not a calibrated decomposition of independent variance sources. Missing batch uncertainty prevents import into the noise-aware GP. Constant time series at positive fugacity fail the precision target and receive the documented 0.05-molecule standard-error floor. 

At least three independent seeds and a relative interval half-width of at most 20% are required for all present components and defined configured selectivity pairs. This is a statistical precision criterion, not proof of equilibration or an application-specific accuracy threshold. 

An imprecise training state can receive one retry with four times the equilibration and production steps. The new observation replaces the previous observation in training, while the original is preserved in history. A retry consumes an execution request but does not increase the number of distinct training states. Budget exhaustion, technical failure, insufficient simulation precision and meeting a surrogate uncertainty target are distinct outcomes.

### 2.4 Flexible molecular guests

The restricted flexible-guest backend uses Python-orchestrated multiple-try configurational-bias Monte Carlo (CBMC) with whole-tree proposals and LAMMPS energies and forces. Linear or branched acyclic guests require a rooted topology, normalized Gaussian reference bonds, physical bonded terms, exclusions and a temperature-specific ideal Rosenbluth normalization. The normalization is the logarithm of the reference expectation of $\exp[-\beta(U_\mathrm{intra}-U_\mathrm{ref})]$. It is a physical normalization, not a fitting parameter. Optional Metropolis-corrected hybrid Monte Carlo (HMC) updates flexible guest coordinates without moving the framework. Its integration step is fictitious, not a physical timestep. Rings, constrained flexible guests and parallel CBMC pressure-point execution are not supported. Synthetic Gaussian-tree fixtures verify the implementation but do not validate real gas models.

## 3. Software implementation

The package `modules/module_b/` contains `campaign.py` (general campaign API), `active_learning.py` (legacy interface), `profiles.py` (candidate and literature profiles), `runtime.py` (locks, fingerprints and uncertainty), `cluster.py`, `extension.py`, `comparison.py` and reporting modules. 

A campaign persists the physical-model identity, candidate roles, observations, pending requests, budgets and acquisition history. Holdout coordinates are locked before acquisition and their labels are never used for fitting, acquisition or stopping. Import verifies input identity, and repeated imports or proposals are idempotent. One writer per campaign is allowed. 

```json
{
  "adsorbates": {
    "components": ["CO2", "N2"],
    "mixture": {"CO2": 0.15, "N2": 0.85}
  }
}
```

```bash
python -m pip install -r requirements-module-b-al.txt
python -m modules.module_b.campaign init CONFIG.json STATE.json --budget 24
python -m modules.module_b.campaign propose STATE.json
python -m modules.module_b.campaign run STATE.json --max-requests 1
python -m modules.module_b.campaign report STATE.json
```

Only the execution command launches simulations. See Detailed protocols for gas schema, flexible sampling, cluster transfer, legacy commands, resume, and reference profiles.

## 4. Experimental design

### 4.1 CO₂/N₂ campaigns

| Material | Structure/charges | Temperature (K) | Cell | Framework atoms |
|---|---|---:|---|---:|
| MOF-5 | CRAFTED DDEC | 298.15 | Conventional | 424 |
| ZIF-8 | CRAFTED PACMOF | 300 | 2×2×2 conventional | 2208 |
| Cu-BTC | RASPA CIF / CIF charges | 300 | Conventional | 624 |

The configured campaigns use UFF, existing CRAFTED CO₂/N₂ models, a 12.8 Å cutoff and PPPM accuracy 1e-4. The initial pressure domain is 0.1–10 bar, with 12 maximin initial states, a 24-state training budget and 16 locked holdouts per material. Seeds are 12345, 23456 and 34567. Each seed initially uses 5,000 equilibration and 50,000 production steps; precision retries use 20,000 and 200,000. Four longer-pilot MOF-5 observations are imported as initial states; overlapping shorter results are not pooled.

### 4.2 Extended MOF-5 comparison

The separate 0.1–20 bar extension retains the original pool and adds 4,096 logarithmic-pressure candidates above 10 bar. It adds 20 bar/15% CO₂ to the initial design and four holdouts at 12 and 18 bar and CO₂ fractions 0.15 and 0.50.

The comparison freezes the physical model, 13 common initial states, 20 holdouts, 24 distinct training states, three simulation seeds and the precision-retry policy. Random sampling uses a deterministic pseudo-random candidate ranking (seed 2026). Both policies fit the same GP for evaluation and share initial observations and holdout labels. Random selection is uniform over the defined candidate pool rather than over continuous physical pressure. This project-specific acquisition policy is related to published mixture-adsorption active learning, but is not an exact reproduction [18]. The planned comparisons are at 13, 16, 20 and 24 training states, when paired checkpoints exist. Primary metrics are component RMSE in molecules/cell and absolute CO₂/N₂ selectivity MAE. Relative error and latent interval coverage are supplementary. Summed seed-process runtimes include retries and are not wall-clock campaign duration or measured CPU-time counters. The report separates the original and extended pressure regions and flags previously inspected holdouts. One random trajectory is a pilot comparison, not a statistical demonstration of superiority.

### 4.3 Literature reproduction profiles

Six Cu-BTC profiles cover CO₂/CH₄, Xe/Kr and H₂S/CO₂ in pressure–composition and pressure–composition–temperature domains. The `paper`, `upstream_compat` and `noise_aware` modes distinguish published settings, pinned upstream algorithm behavior and the project's noise-aware adaptation. The paper grids contain 2,499 or 2,541 points; initial designs contain 54 or 90 states, with 64 or 96 reserved holdouts. Exact physical reproduction remains conditional on verified structure, charges, interactions, reservoir, adsorption basis and loading units. Algorithm regression fixtures are not physical validation labels. 

## 5. Validation

Internal validation compares GP predictions against independently simulated LAMMPS holdouts. External physical validation compares the simulation itself against compatible literature or experimental data. A good surrogate cannot remove force-field bias. 

The corrected mixture evaluation excludes pure-gas data, excess and unknown-basis references. NIST comparisons require the same material, component set, composition (absolute tolerance 1e-6), temperature (default tolerance 2 K), pressure range and explicit absolute loading basis. Pressure interpolation is restricted to matched compositions. Missing raw logs and any recovered framework mass are recorded. No pure-gas density correction is used for mixtures. 

```bash
python benchmark.py input_json_files/benchmark_mof5_co2_n2_mixture_validation.json \
  --evaluate --skip-registry-update
```

Technical verification includes component ordering, zero fractions, multicomponent EOS, charge/parameter resolution, statistical routines, holdout isolation, resume, and fixed-framework trajectories. 

## 6. Documented results and discussion

The technical report records 156 distinct passing regression tests and 36 real short AL seed runs across the three materials (100 equilibration + 100 production steps per seed). GP fitting, acquisition and queued-request reuse were exercised; framework positions and cells were unchanged. These runs are technical checks, not production adsorption data.

### MOF-5 active learning versus random selection

The completed pilot compares both strategies at 24 training states on the same 20 holdouts. Six holdouts fail the configured precision screen, and the comparison includes one trajectory per strategy. The learning curves report component-loading RMSE; selectivity is evaluated separately. 

![Holdout component RMSE versus training-set size and total seed runtime for the MOF-5 AL and random pilots. Each method has one trajectory.](figures/module_b/mof5_al_vs_random_learning_curve.png)

At 24 states, the observed holdout metrics are:

| Target | Active learning | Random selection | Lower error |
|---|---:|---:|---|
| CO₂ RMSE (molecules/cell) | 3.047 | 1.122 | Random |
| N₂ RMSE (molecules/cell) | 0.665 | 0.074 | Random |
| CO₂/N₂ selectivity MAE | 0.465 | 0.692 | Active learning |

Thus this pilot shows a trade-off: random selection has lower component RMSEs, while active learning has lower selectivity MAE. With one trajectory per strategy, this does not establish a general efficiency or accuracy advantage. 

![Observed fraction of shared holdouts within relative-error thresholds. These thresholds are diagnostics, not calibrated acceptance criteria.](figures/module_b/mof5_observed_holdout_hit_rates.png)

At 24 states and using all 20 holdouts, the ≤10% hit rates are 19/20 and 17/20 for AL CO₂ and N₂, versus 18/20 for each random component. At ≤20%, AL gives 20/20 for CO₂ and 18/20 for N₂; random gives 18/20 and 19/20. Relative error uses `|reference loading| + 0.001 molecules/cell` as its denominator. Six points are imprecise, so these fractions should be read alongside the precision-qualified subset in the report. The plotted thresholds are descriptive and do not demonstrate calibrated GP intervals or physical validity. 

The strategy comparison uses a fixed shared holdout set and one random trajectory. Its per-strategy accumulated seed runtimes include repeated and replaced observations; they are not wall-clock campaign times or a replicated cost comparison. 

The newer three-seed MOF-5 run at 10/90 CO₂/N₂ gives the clearest mixture-reference comparison in the repository. The figure overlays both component uptake and the derived CO₂/N₂ selectivity against the matched-composition NIST simulation record. It shows the GCMC uptake following the same broad pressure trend and approaching the NIST values through much of the 3–20 bar range. The reference record is based on the simulation study by Martín-Calvo et al. [27].

![Three-seed MOF-5 10/90 CO₂/N₂ GCMC component uptake and selectivity compared with the matched-composition NIST simulation record. GCMC absolute loadings are converted to excess; NIST reports excess uptake.](figures/module_b/mof5_co2_n2_nist_matched_10_90.png)

At matched pressures from about 3 to 20 bar, the converted GCMC CO₂ excess uptake differs from NIST by approximately −6% to +4%, and N₂ by approximately +4% to +17%. Near 1 bar, deviations are larger (about +19% for CO₂ and +28% for N₂). The NIST record is reported as excess uptake; GCMC absolute loadings are converted using a pore volume of 0.845545 cm³/g. This is evidence of broad agreement, but not a strict quantitative validation because the comparison depends on that excess-volume conversion and the reference provides no uncertainty bounds. Both selectivity curves are ratios derived from their own component loadings and feed composition; the NIST ratio is excess-based rather than an absolute-loading selectivity [27].

The active-learning results are a project-specific pilot and do not establish a general advantage for either selection strategy.


## 7. Limitations

The surrogates are model-specific and domain-specific; uncertainty intervals do not capture all physical bias or guarantee calibrated coverage. The conservative noise model may double-count sampling variation, and three seeds give limited variance information. Low loading and ratio statistics can yield unstable relative precision. A finite candidate pool and an uncertainty-driven acquisition do not themselves guarantee improved predictive efficiency. Strict quantitative validation against a basis-compatible external mixture reference remains unestablished; the 10/90 NIST comparison above supports broad trend agreement only. 

## 8. Reproducibility and outputs

Retain `campaign.json`, resolved `config.json`, `model_manifest.json`, raw logs, dumps, restarts, observations and all checkpoint histories. Reports include `observations.csv`, `uncertainties.csv`, `surrogate_predictions.csv`, `holdout_predictions.csv`, `validation_report.json` and `learning_curve.csv`. The comparison writes `comparison_report.json` and `simulation_diagnostics.csv` under its report directory. Preserve the shared holdout hash and regional coverage. 

```bash
bash scripts/run_module_b_al.sh prepare all
bash scripts/run_module_b_al.sh status all
bash scripts/run_module_b_al.sh start all --max-requests 2
bash scripts/run_module_b_al.sh report all
```


<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

# Module C: Interatomic Potential Benchmarks and MLIP Adsorption

## 1. Objective and scope

Module C investigates the suitability of machine-learned interatomic potentials (MLIPs) for adsorption in MOFs. It separates three scientific questions: accuracy on fixed configurations, prediction of low-loading thermodynamic properties, and finite-loading adsorption sampling. The workflows support pretrained models, adsorption-specific fine-tuning, CP2K-labelled active learning and classical comparison calculations. A successful static benchmark is not sufficient evidence for accurate adsorption [6, 7, 8, 9, 10, 11, 12, 13, 14].

Applicability depends on periodic structure, model element/type coverage, cell size, pore accessibility, guest definitions and required metadata. Technically applicable but unregistered systems may be labelled `screening_only`. Representative systems include ZIF-8/CO₂ and MOF-5/CO₂. 

## 2. Scientific background and methodology

### 2.1 Energy and force benchmarks

MLIPs approximate a potential energy surface, with forces obtained from the negative gradient of energy with respect to atomic positions. For a total-energy model, a single-guest host–guest interaction energy can be defined consistently as [6, 7, 8, 9, 10, 12]:

$$
E_\mathrm{int}=E_\mathrm{host+guest}-E_\mathrm{host}-E_\mathrm{guest}.
$$

The three evaluations must use compatible model heads and energy conventions. Interaction-only models instead predict the interaction energy directly; applying the baseline subtraction a second time would be inappropriate. 

The GoldDAC v3 benchmark compares MACE-MP and MACE-DAC-1 against held-out DFT interaction energies and combined-system forces. The smoke subset contains six region-balanced configurations; the full CO₂ test subset contains 156 configurations. A four-way dispersion ablation compares both models with and without external D3 on identical structures. Errors are reported globally, by MOF and by energy region using MAE/RMSE and signed mean/median energy deviations. Training and validation splits are excluded as assessment references. Independence from any external checkpoint's original training data must be assessed separately [9, 13, 25].

### 2.2 Widom insertion

Widom insertion estimates infinite-dilution adsorption properties from test-particle insertion energies. The Boltzmann factor $\exp(-\beta\Delta U)$, with $\beta=1/(k_BT)$ for energies per particle, gives disproportionate weight to favorable configurations. Consequently, rare overly attractive configurations can strongly affect Henry coefficients even if typical energy errors are modest [11].

The documented 10,000-attempt protocol uses three independent seeds (12345, 23456, 34567), cumulative estimates after 1,000, 5,000 and 10,000 attempts, non-overlapping block standard errors and normal 95% intervals within runs. Aggregation uses Student-t intervals across seeds and configured convergence checks. Henry coefficients are reported in mol kg⁻¹ Pa⁻¹ and mmol g⁻¹ bar⁻¹; zero-loading isosteric heat is reported in kJ mol⁻¹. 

Paired D3/no-D3 diagnostics verify identical positions and evaluate the interaction-energy contribution, its distance dependence, effective sample size and concentration of Boltzmann weight. High-weight configurations are exported for inspection. Errors on deliberately selected tail configurations diagnose a failure mode but are not unbiased test-set errors. 

### 2.3 Finite-loading GCMC

The guarded MOF-5 protocol uses the same rigid host and rigid CO₂ geometry, float64 precision, model-specific isolated-gas energies in a nonperiodic 30 Å cell, and Peng–Robinson fugacity. Insertion and deletion acceptance include the full fugacity, volume and particle-number factors in logarithmic form. The geometric exclusion rule uses ASE van der Waals radii reduced by 0.35 Å per atom (combined threshold for a pair). This is an approximation fixed before the comparison, not calibrated against CRAFTED. 

A coarse anomaly gate aborts if an allowed configuration produces an interaction energy below −2 eV per guest. It is not an accuracy criterion or a new rejection move; energies are not clipped or selectively discarded after simulation. The finite probe set cannot establish valid energies at every geometry or loading. Earlier runs with different exclusion rules or precision must not be pooled with this protocol. 

Chain analysis checks effective sample size (at least 20 for the guarded pilot), block precision and drift between production halves. For the three-seed pilot, the Student-t interval must meet the configured tolerance of max(0.02 mmol/g, 20%). This assesses operational precision, not equilibrium or physical accuracy. 

### 2.4 Pretrained models and fine-tuning

The uMOF pretrained strategy uses released MH and POLAR checkpoints with the `r2scan+d4` head, without generating new CP2K labels or training in that comparison. POLAR uses the PolarMACE loader and `graph_longrange==0.4.0`. Model selection, checkpoint hashes and heads must be preserved [10].

The documented offline uMOF-MH v2 adaptation uses released CO₂/N₂/CH₄ adsorption labels, a shared 1,000/100 MatPES-r2SCAN replay training/validation selection, nested 10%, 25%, 50% and 100% data fractions (seed 12345), separate heads and manifests. Replay and nested fractions allow controlled comparisons of the configured training variants; the supplied documentation does not establish that every prepared fraction completed training. Exact optimizer, loss weights, epoch schedules, E₀ initialization and checkpoint selection must be recovered from the per-run manifests before manuscript use. The data are pure-gas configurations and do not establish mixture or flexible-framework performance. 

### 2.5 CP2K-labelled active learning

A separate adaptation workflow creates stratified fit, validation and permanently held-out test sets, generates isolated framework/CO₂ baselines, performs CP2K cutoff tests and trains a three-model MACE-MP-0a committee. Model disagreement selects additional candidates. The documented ZIF-8 initial design contains 50 host–guest configurations (24 fitting, 6 validation and 20 test), plus two training-only baselines. Test configurations are never passed to `mace_run_train` [6, 7, 20, 25, 26].

The state machine requires two consecutive passing rounds for `dft_validated`; budget exhaustion yields `adaptation_not_converged` and blocks automatic adsorption production. This status refers to the configured DFT assessment gates, not experimental adsorption validation. A completed adaptation campaign is not established by the supplied record. 

## 3. Software implementation

`modules/module_c_mlips/` coordinates campaigns, model loading, dataset handling, MLIP-MC execution and training. Its `active_learning/`, `datasets/` and `potential_backends/` subpackages separate candidate/label/training logic from reference data and calculator adapters. The execution backend may be MLIP-MC, LAMMPS or optional FLAMES; CP2K provides DFT labels for selected adaptation tasks. FLAMES is pinned to 0.4.8 and the recorded immutable commit. 

```bash
python benchmark.py CONFIG.json --assess-module-c --skip-registry-update
python benchmark.py CONFIG.json --setup-module-c
python benchmark.py CONFIG.json --run-module-c --stage screening
python benchmark.py CONFIG.json --run-module-c --stage widom --resume
python benchmark.py CONFIG.json --analyze-module-c
```

Assessment and setup are separate from production; `--install-missing` explicitly permits downloads or package installation. 

## 4. Experimental design

| Study | Models / systems | Configured protocol |
|---|---|---|
| GoldDAC static validation | MACE-MP, MACE-DAC-1; CO₂ subset | 6 smoke / 156 test configurations; optional D3 ablation |
| ZIF-8 Widom convergence | Configured MLIP-MC models | Three seeds, 10,000 insertions each |
| ZIF-8 reference matrix | Fine-tuned NequIP, MACE-MP-0a, MACE-DAC | Three matched seeds at 273 K, 100,000 attempts each; additional NequIP runs at 298.15 K |
| uMOF-MH adaptation | Released adsorption labels and MatPES replay | Four nested data fractions |
| MOF-5 guarded GCMC pilot | MH Foundation, POLAR Foundation, POLAR Stage 1 | 298 K, 1 bar, three seeds/model, 20,000 equilibration + 40,000 production MC steps |
| MOF-5 pressure screen | MH Foundation, POLAR Foundation, POLAR Stage 1 | 298 K, 0.1/0.5/1/5/10 bar; one seed (49979687) per model and pressure; same sampling budget |

The listed protocols are configured study designs; the results sections distinguish configured cases from completed runs.

The guarded GCMC pilot first checks 60 fixed geometries per model, including dimers, approach to a problematic contact, pore positions and archived states, followed by a 20+40-step smoke calculation. The nine planned pilot runs total 540,000 MC steps. The separate pressure screen comprises 15 configured runs totaling 900,000 MC steps, excluding scans and smoke tests. One seed per point does not support between-seed uncertainty intervals. These design counts must not be interpreted as verified completion counts. 

### NequIP reference model contract

The Goeminne ZIF-8 checkpoint is an interaction-energy model (`energy_mode: interaction_direct`) with no added D3. The physical CO₂ atoms O–C–O are mapped to model type labels Os–Co–Os without changing physical masses or exclusion radii. The documented workflow checks the 276-atom framework, cell dimensions and model-specific type contract. Its reference archive and checkpoint provenance are preserved. Supercell checks investigate periodic-neighborhood or finite-cell artifacts. 

## 5. Validation

The reference hierarchy distinguishes DFT energies/forces, adsorption-specific reference MLIPs, classical simulations (CRAFTED) and experimental isotherms (e.g. Hwang et al. for ZIF-8/CO₂). Each comparison is matched by observable, material, temperature, pressure, composition, loading basis and data split. Experimental low-pressure Henry coefficients require a documented fitting interval; curated values must have genuine source provenance rather than example schema values [13, 14, 15, 16, 17, 24, 25].

The shared classical parity tests use identical UFF/DDEC settings to compare Module A and Module C energy components and forces on fixed configurations. These establish baseline implementation consistency, not equality of adsorption averages. 

## 6. Documented results and discussion

### 6.1 Technical evidence

The guarded MOF-5 packaging report records 36 passing automated tests, a completed MH-Foundation scan on 60 geometries and a real 60-step CPU GCMC functional test. Insertions, deletions, translations and rotations were accepted; three checkpoint structures satisfied the fixed exclusion rule. The documentation at packaging time did not establish completion of the new POLAR GPU scan or the nine production pilot jobs. Final Widom, GCMC and static benchmark numerical tables are not supplied here. The selected model sources include LAMMPS, FLAMES and uMOF [1, 4, 10]. These project tests establish execution behavior, not model validity.

### 6.2 Retrospective atomic reference-energy diagnostic

Following the MACE fine-tuning guidance [12], the predicted isolated-atom energies of Al, C, Cu, H, Mg, N, O, Zn and Zr were compared with published uMOF r2SCAN-D4 references [10]. Foundation and corresponding 25%-data fine-tuned checkpoints were evaluated in float32 and float64. This is a retrospective assessment of effective energies in the final checkpoints, not a reconstruction of their original E₀ initialization. 

| Model | Mean residual (meV/atom) | RMSE (meV/atom) |
|---|---:|---:|
| uMOF-MH Foundation | Not reported | 0.23 |
| uMOF-MH Fine-tuned | −68.9 | 110.6 |
| uMOF-POLAR Fine-tuned | −60.9 | 176.9 |

The MH foundation checkpoint closely reproduces the isolated-atom references, whereas the fine-tuned checkpoint exhibits a substantially larger deviation. Both fine-tuned checkpoints have negative mean residuals. The POLAR diagnostic is preliminary because spin multiplicity 1 was assumed for all isolated atoms; the supplied table does not give a POLAR foundation value or precision-specific breakdown. 

The deviations are consistent with an effective atomic reference-energy mismatch. They do not distinguish incorrect initialization from changes in learnable bias contributions during training. For a purely composition-dependent energy offset $\delta E=\sum_Z n_Z\delta E_Z$, the contribution cancels between configurations with identical composition and in consistently evaluated host–guest energy differences. Its spatial derivative vanishes, so it cannot change forces. The reported deterioration in force accuracy therefore cannot be explained by constant atomic offsets alone. 

The diagnostic provides a possible partial explanation for elevated absolute energy errors, but does not establish a causal explanation for the unsatisfactory adsorption predictions. Changes to the learned potential-energy surface, data coverage and training configuration remain possible additional factors rather than confirmed causes. The aim of this analysis is to characterize existing checkpoints, not to propose additional training. 


![Float32 RMSE of effective isolated-atom reference energies for uMOF-MH and uMOF-POLAR foundation and 25%-fine-tuned checkpoints. The POLAR result assumes spin multiplicity 1 for every isolated atom.](figures/module_c/effective_atomic_reference_energy_rmse.png)

The plot is generated from the existing isolated-atom screen and requires no new simulation. It visualizes a diagnostic, not a direct adsorption-energy error: composition-linear offsets cancel from consistently evaluated same-composition differences, and the assumed POLAR spin state limits that comparison. 


### 6.3 Adsorption and follow-up fine-tuning evidence

The latest MOF-5 comparison of uMOF-MH pretrained and 25%-fine-tuned checkpoints covers three pressures at 298 K, with one trajectory per model and pressure. It remains `inconclusive_sampling`: the evaluated points have unresolved sampling, and the descriptive CRAFTED UFF/DDEC RMSE is 3.99 mmol/g for the pretrained checkpoint versus 7.08 mmol/g for the fine-tuned checkpoint. This pilot does not establish a stable ranking. The model and comparison references are uMOF and CRAFTED [10, 15, 23].

![MOF-5/CO₂ CRAFTED comparison for uMOF-MH foundation and 25%-fine-tuned models. One trajectory per model and pressure; sampling convergence is unresolved.](figures/module_c/mof5_umof_mh_foundation_vs_finetuned_pilot.png)

For ZIF-8, the 298 K isotherm screen compares four models over five pressures, with three independent seeds per model and pressure. The error bars show the between-seed sample standard deviation. Every model is marked screening-only and sampling is `completed_unassessed`; these curves do not establish equilibrium or a definitive model ranking. CRAFTED UFF/DDEC is a classical simulation reference, not experiment. 

![Three-seed ZIF-8/CO₂ isotherm screen at 298 K for four MLIPs compared with the matched CRAFTED simulation reference. Sampling convergence was not established.](figures/module_c/zif8_model_isotherm_pilot.png)

The separate 273 K reference assessment pools three 100,000-insertion Widom runs per model. Its Henry-coefficient and zero-loading heat comparisons complement the finite-loading screen but do not constitute an isotherm or a universal ranking across MOFs. 

![Three-seed ZIF-8/CO₂ Widom comparison at 273 K, with reference values for Henry coefficient and zero-loading adsorption heat.](figures/module_c/zif8_three_seed_widom_reference_comparison_273K.png)

A later five-epoch continuation of the POLAR Stage 1 model was also evaluated on the same 46 configurations. The selected checkpoint after two additional epochs reduced force RMSE from 58.39 to 52.54 meV/Å relative to Stage 1, while energy RMSE rose from 63.51 to 70.61 meV/atom. The last export after five epochs had worse energy and force RMSE than that intermediate checkpoint. The short ZIF-8/CO₂ CRAFTED comparison likewise did not show an additional adsorption advantage over Stage 1. These results argue against treating lower force error as proof of better adsorption. 

![Validation energy and force RMSE across five additional POLAR fine-tuning epochs.](figures/module_c/umof_polar_followup_training_rmse.png)

The associated ZIF-8 follow-up is a one-seed, short GCMC comparison. Its UFF/DDEC and DREIDING/DDEC reference outcomes give different model rankings, and half-chain and block diagnostics show drift. It is retained as a qualified comparison, not as evidence of experimental accuracy or convergence. 

Regenerate the derived atomic-reference and MOF-5 comparison figures from their archived CSV/JSON inputs with `python analysis/create_documentation_figures.py`.

## 7. Limitations

Static accuracy does not establish sampling precision or adsorption validity. Widom estimates can be dominated by a small number of configurations, and the geometric exclusion approximation affects the sampled domain. Finite-loading predictions also depend on guest–guest interactions and accessible configurations. The one-seed pressure screen is descriptive only. Fine-tuned model transfer to mixtures and flexible frameworks remains unvalidated in the supplied material. Model-specific energy conventions and dispersion corrections must be respected. 

## 8. Reproducibility and outputs

Retain model/checkpoint hashes, head, loader and precision, dataset splits, configuration, software environment, seeds, raw energies, chain diagnostics and reference metadata. Widom runs produce `widom_analysis.json`, `widom_convergence.csv` and plots; uMOF strategy comparisons produce `strategy_comparison.json`/`.csv`; guarded pilots retain `pilot.json`, `bundle_manifest.json`, `report/assessment.json`, `points.csv` and `seeds.csv`. Interrupted guarded runs restart from the original seed in a new attempt directory; partial chains are not extra independent replicates and bitwise RNG continuation is not claimed. 

See Detailed protocols, Outputs and References for exact commands, asset provenance and citations.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

# Module D: Flexible-Framework Adsorption

**Status: Screening and documentation complete; technical and scientific work remains open.** The current evidence establishes which workflows can be run and what the available MIL-53(Al)/CO₂ and MOF-5/CO₂ calculations do and do not show. It does not establish a stable CO₂-loaded narrow-pore (NP) phase, a breathing transition, an equilibrium isotherm, or quantitative agreement with experiment. The scientific context is described in the MIL-53 adsorption and flexibility literature [31, 32, 33]; the status statements below refer to the project's recorded calculations.

## 1. Scope and current capability

Module D examines how framework flexibility and cell deformation affect adsorption. The general classical profile can prepare, run, and evaluate LAMMPS MD/GCMC cases for already parameterized periodic structures, including rigid, flexible NVT, and flexible NPT variants. Separate YAFF-based MIL-53 screens [5] and an initial FLAMES/uMOF-MH rigid MOF-5 control are also available. 

This is a partially implemented workflow, not a complete end-to-end capability for arbitrary flexible MOFs. A CIF alone does not provide a validated flexible force field. The cross potential used in the MIL-53 classical work is not fully validated; native MLIP execution and the NbOFFIVE-1-Ni/water paper profile remain gated. 

## 2. Results and evidence

### MIL-53(Al)/CO₂

- The classical 300 K campaign covered six pressures (0.1–10 bar), three variants, three seeds, and 800 measurement cycles in each of 54 cases. All cases completed technically, but only 12/54 passed the short-window stationarity diagnostic. Its curves are screening data, not an equilibrated isotherm. 
- The separate rigid-host YAFF branches show distinct narrow and open loadings. The 46-hour pressure-step test did not show a confirmed pressure jump. A coupled GCMC/NPT pilot at 5 and 7 bar, with two seeds, showed no narrow-to-open transition; reported loadings are short-run means, not equilibrium points. 
- Public Stracke/Evans CO₂-loaded snapshots provide useful structural starting points, but have no associated pressure values and do not validate local-model phase stability. The uMOF-MH relaxation of the narrow snapshot did not converge to a stable NP state. CCDC 1004911 is a pressure-induced closed-pore (CP) structure, not a CO₂-loaded NP structure [10, 32, 33].
- A weighted narrow/open mixture inferred algebraically from the experimental curve is a diagnostic only: its phase fractions are fitted to that reference rather than predicted independently. 

![Coupled GCMC/NPT pilot trajectories at 5 and 7 bar for two seeds. No opening was observed.](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/coupled_trajectories.png)


![Short-run coupled loadings compared with the NIST record. The simulation points are not equilibrated and the reference does not specify adsorption basis or branch.](../outputs/module_D_mil53_co2/yaff_coupled_2026-12-07/coupled_isotherm_comparison.png)


![Reference-inferred open-phase fractions for the rigid-host branches. These fractions are diagnostic and are not an independent transition prediction.](../reports/module_d_phase_mix_diagnostic_2026-12-07/mixture_diagnostic.png)


The older classical 800-cycle campaign also records cell expansion and drift. Dry and loaded controls expand by similar amounts, so the change cannot be assigned to adsorption-induced breathing. 

![Three-seed 5 bar flexible-NPT loading and cell response. The trace drifts and contains no discrete volume jump.](figures/module_d/mil53_co2_5bar_npt_loading_volume_cell.png)


![MIL-53(Al)/CO₂ six-pressure campaign and Boutin reference. Most cases are nonstationary; temperature and adsorption basis are not matched.](figures/module_d/mil53_co2_6point_800cycle_isotherm_vs_boutin.png)




### MOF-5/CO₂ control

A rigid-geometry classical–FLAMES control was prepared at matched temperature, reservoir pressures, fugacity inputs, structure, and seed. The checked-in comparison record contains the 1-bar FLAMES result; the 5-bar FLAMES calculation is still missing. Since the models and sampling lengths differ, the available comparison tests predictions under matched external conditions and does not isolate an engine effect. 

## 3. What remains

1. **Validate framework structures:** obtain a CO₂-loaded NP structure that is mechanically stable under a stated model and verify its stability at the target temperature.
2. **Validate flexible sampling:** establish and check a method that samples NP/LP transitions and phase populations without prescribing fractions from the experimental curve.
3. **Extend simulations:** sample pressures around the step with longer trajectories, independent starts and seeds, and convergence and hysteresis checks.
4. **Benchmark consistently:** resolve the experimental reference's adsorption basis and branch, match temperature and model assumptions where possible, and complete the missing MOF-5 5-bar control before interpreting cross-model differences.

The order matters: a longer run alone cannot validate a starting phase or a potential. A stable structure and a tested sampling method are prerequisites for interpreting a phase-resolved isotherm. 

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

## 4. Method and reproducibility

The classical hybrid method combines full-energy GCMC acceptance with MD in one LAMMPS process. Rigid molecular guests use exchange moves plus rigid-body translation and rotation. In NPT, the mechanical pressure acting on the framework is separate from the gas reservoir pressure. NVT permits internal framework motion but cannot produce a volume-changing breathing transition [1, 31, 32].

Uptake is reported as absolute mol CO₂ per kg of dry framework. Loading, framework RMSD, cell volume, energy, exchange attempts, and trajectories are retained for analysis. Short-window stationarity is a diagnostic, not proof of equilibrium; cell volume is not accessible pore volume. Model, structure, temperature, fugacity, uptake definition, and sampling length must be matched before physical comparisons are interpreted. 

See Detailed protocols, Outputs, and References for archived inputs, commands, attribution, and detailed historical measurements.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>
# References

This page lists the primary papers, datasets, and software used by the
benchmark workflows. Cite the source that matches the method or model actually
used in a run. A software citation documents the implementation; it does not
validate a force field or establish experimental accuracy.
Numbered citations in the module chapters point to the matching item below.
Links to run reports document project-generated data and are separate from
these literature citations.

## Simulation software

1. <a id="ref-lammps"></a> **LAMMPS** — A. P. Thompson et al., “LAMMPS - a flexible simulation tool for
   particle-based materials modeling at the atomic, meso, and continuum scales,”
   *Computer Physics Communications* 271 (2022), 108171.
   [DOI: 10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171).
2. <a id="ref-cp2k"></a> **CP2K** — T. D. Kühne et al., “CP2K: An electronic structure and molecular
   dynamics software package - Quickstep: Efficient and accurate electronic
   structure calculations,” *The Journal of Chemical Physics* 152 (2020),
   194103. [DOI: 10.1063/5.0007045](https://doi.org/10.1063/5.0007045).
3. <a id="ref-raspa"></a> **RASPA** — D. Dubbeldam, S. Calero, D. E. Ellis, and R. Q. Snurr,
   “RASPA: Molecular simulation software for adsorption and diffusion in
   flexible nanoporous materials,” *Molecular Simulation* 42 (2016), 81–101.
   [DOI: 10.1080/08927022.2015.1010082](https://doi.org/10.1080/08927022.2015.1010082).
4. <a id="ref-flames"></a> **FLAMES** — L. P. Oliveira et al., FLAMES (Flexible Lattice Adsorption by
   Monte Carlo Engine Simulation), software release 0.4.8
   [Pinned source commit](https://github.com/lipelopesoliveira/flames/tree/c7eaae1).
   The project uses FLAMES as an optional cross-check engine. 
5. <a id="ref-yaff"></a> **YAFF (Yet Another Force Field)** — T. Verstraelen, L. Vanduyfhuys, S. Vandenbrande, and S. M. J. Rogge, “Yaff, yet another force field,” software. 

## Machine-learned interatomic potentials

6. <a id="ref-mace"></a> **MACE architecture** — I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner,
   and G. Csányi, “MACE: Higher Order Equivariant Message Passing Neural
   Networks for Fast and Accurate Force Fields,” *Advances in Neural
   Information Processing Systems* 35 (2022).
   [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html).
7. <a id="ref-mace-mp0"></a> **MACE-MP-0 foundation model** — I. Batatia et al., “A foundation model for
   atomistic materials chemistry,” *The Journal of Chemical Physics* 163
   (2025), 184110. [DOI: 10.1063/5.0297006](https://doi.org/10.1063/5.0297006).
8. <a id="ref-nequip"></a> **NequIP** — S. Batzner et al., “E(3)-equivariant graph neural networks
   for data-efficient and accurate interatomic potentials,” *Nature
   Communications* 13 (2022), 2453.
   [DOI: 10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5).
9. <a id="ref-mace-dac"></a> **MACE-DAC-1**
    [DOI: 10.1016/j.matt.2025.102203](https://doi.org/10.1016/j.matt.2025.102203).
10. <a id="ref-umof"></a> **uMOF** — T. J. Inizan, P. D. Kamath, A. M. Elena, and K. A. Persson,
   “uMOF: A Universal Database, Benchmark, and Machine Learning Interatomic
   Potentials for Metal-Organic Frameworks,” preprint (2026).
   [arXiv:2608.28100](https://arxiv.org/abs/2608.28100).
11. <a id="ref-mlip-mc"></a> **MLIP-MC** — J. Edwards et al., “MLIP-MC: A Framework for Adsorption
    Simulations using Machine-Learned Interatomic Potentials,” preprint (2026).
    [arXiv:2602.13725](https://arxiv.org/abs/2602.13725).
12. <a id="ref-mace-finetuning-guide"></a> **Mace Fine-tuning Guide** - Tompa et al. (2026). Fine-tuning MLIP foundation models: strategies for accuracy and transferability. arXiv:2606.12704

## Datasets and adsorption references

13. <a id="ref-golddac"></a> **GoldDAC v3** 
    [Dataset DOI: 10.6084/m9.figshare.27978474.v3](https://doi.org/10.6084/m9.figshare.27978474.v3).
    The benchmark protocol is described in [MOFSimBench](https://doi.org/10.1038/s41524-025-01872-3).
14. <a id="ref-goeminne"></a> **Goeminne et al. ZIF-8/CO₂ NequIP** — R. Goeminne et al., “DFT-Quality
    Adsorption Simulations in Metal-Organic Frameworks Enabled by Machine
    Learning Potentials,” *Journal of Chemical Theory and Computation* 19
    (2023), 6313–6325. [DOI: 10.1021/acs.jctc.3c00495](https://doi.org/10.1021/acs.jctc.3c00495).
    [Model dataset DOI: 10.5281/zenodo.7904959](https://doi.org/10.5281/zenodo.7904959).
15. <a id="ref-crafted"></a> **CRAFTED** — F. L. Oliveira, C. Cleeton, R. Neumann Barros Ferreira,
    B. Luan, A. H. Farmahini, L. Sarkisov, and M. Steiner, “CRAFTED: An
    exploratory database of simulated adsorption isotherms of metal-organic
    frameworks,” *Scientific Data* 10 (2023).
    [DOI: 10.1038/s41597-023-02116-z](https://doi.org/10.1038/s41597-023-02116-z).
16. <a id="ref-zif8-experiment"></a> **Experimental ZIF-8/CO₂ isotherms** — J. Hwang et al., “H₂, N₂, CO₂, and
    CH₄ Unary Adsorption Isotherm Measurements at Low and High Pressures on
    Zeolitic Imidazolate Framework ZIF-8,” *Journal of Chemical & Engineering
    Data* 67 (2022), 1674–1686.
    [DOI: 10.1021/acs.jced.1c00900](https://doi.org/10.1021/acs.jced.1c00900).
17. <a id="ref-mof5-experiment"></a> **Experimental MOF-5 adsorption** — D. Saha et al., “Adsorption of CO₂,
    CH₄, N₂O, and N₂ on MOF-5, MOF-177, and Zeolite 5A,” *Environmental
    Science & Technology* 44 (2010), 1820–1826.
    [DOI: 10.1021/es9032309](https://doi.org/10.1021/es9032309).
18. <a id="ref-mixture-al"></a> **Active learning for mixture adsorption** — K. Mukherjee, E. Osaro, and
    Y. J. Colon, “Active learning for efficient navigation of multi-component
    gas adsorption landscapes in a MOF,” *Digital Discovery* 2 (2023),
    1506–1521. [DOI: 10.1039/D3DD00106G](https://doi.org/10.1039/D3DD00106G).
19. <a id="ref-finetuning"></a> **Fine-tuning foundation potentials** — H. Kaur et al., “Data-efficient
    fine-tuning of foundational models for first-principles quality sublimation
    enthalpies,” *Faraday Discussions* 256 (2025), 120–138.
    [DOI: 10.1039/D4FD00107A](https://doi.org/10.1039/D4FD00107A).
20. <a id="ref-mof-al"></a> **Active learning for MOF potentials** — S. Hajinazar, C. J. Bartel, and
    A. van de Walle, “Quantum-accurate machine learning potentials for
    metal-organic frameworks using temperature driven active learning,” *npj
    Computational Materials* 10 (2024).
    [DOI: 10.1038/s41524-024-01427-y](https://doi.org/10.1038/s41524-024-01427-y).
21. <a id="ref-flexible-mof-potential"></a> **Flexible MOF potential** — X. Wang et al., “Machine Learning
    Interatomic Potentials for Modeling Framework Flexibility and Water Uptake
    in NbOFFIVE-1-Ni Metal-Organic Framework,” *The Journal of Physical
    Chemistry C* 130 (2026), 2833–2846.
    [DOI: 10.1021/acs.jpcc.6c00023](https://doi.org/10.1021/acs.jpcc.6c00023).
22. <a id="ref-zif8-experiment-2025"></a> **Experimental ZIF-8/CO₂ adsorption** — S. Klomkliang et al.,
    “Experimental and molecular simulation study of CO₂ adsorption in ZIF-8:
    Atomic heat contributions and mechanism,” *Journal of Industrial and
    Engineering Chemistry* (2025).
    [DOI: 10.1016/j.jiec.2024.11.004](https://doi.org/10.1016/j.jiec.2024.11.004).
23. <a id="ref-crafted-data"></a> **CRAFTED data release** — F. L. Oliveira et al., CRAFTED dataset,
    version 2.0.0 (2023). [Dataset DOI: 10.5281/zenodo.8190237](https://doi.org/10.5281/zenodo.8190237).
    Cite this separately from the CRAFTED paper when referring to the data files.
24. <a id="ref-nist"></a> **NIST adsorption database** — National Institute of Standards and
    Technology, [NIST Data Resources for Adsorption Science and Technology](https://adsorption.nist.gov/).
25. <a id="ref-dft-methods"></a> **DFT methods used for labels** — J. P. Perdew, K. Burke, and
    M. Ernzerhof, “Generalized Gradient Approximation Made Simple,” *Physical
    Review Letters* 77 (1996), 3865–3868,
    [DOI: 10.1103/PhysRevLett.77.3865](https://doi.org/10.1103/PhysRevLett.77.3865);
    S. Grimme et al., “A consistent and accurate ab initio parametrization of
    density functional dispersion correction (DFT-D) for the 94 elements
    H–Pu,” *The Journal of Chemical Physics* 132 (2010), 154104,
    [DOI: 10.1063/1.3382344](https://doi.org/10.1063/1.3382344).
26. <a id="ref-cp2k-cutoff"></a> **CP2K cutoff guidance** — CP2K Developers, [Cutoff and relative cutoff
    in CP2K/Quickstep](https://github.com/cp2k/cp2k/blob/master/docs/methods/dft/cutoff.md).
27. <a id="ref-martin-calvo"></a> **IRMOF-1/CO₂-N₂ mixture simulation** — A. Martín-Calvo, E. García-Pérez, J. M. Castillo, and S. Calero, “Molecular simulations for adsorption and separation of natural gas in IRMOF-1 and Cu-BTC metal-organic frameworks,” *Physical Chemistry Chemical Physics* 10 (2008), 7085–7091. [DOI: 10.1039/b807470d](https://doi.org/10.1039/b807470d). 
28. <a id="ref-phast-co2"></a> **PHAST CO₂ potential** — A. L. Mullen et al., “A Polarizable and Transferable PHAST CO₂ Potential for Materials Simulation,” *Journal of Chemical Theory and Computation* 9 (2013), 5421–5429. [DOI: 10.1021/ct400549q](https://doi.org/10.1021/ct400549q).
29. <a id="ref-babarao-jiang"></a> **MOF-5/CO₂ simulation** — R. Babarao and J. Jiang, “Molecular Screening of Metal–Organic Frameworks for CO₂ Storage,” *Langmuir* 24 (2008), 6270–6278. [DOI: 10.1021/la800369s](https://doi.org/10.1021/la800369s).
30. <a id="ref-wells-chaffee"></a> **MOF-5 Ewald simulation** — B. A. Wells and A. L. Chaffee, “Ewald Summation for Molecular Simulations,” *Journal of Chemical Theory and Computation* 11 (2015), 3684–3695. [DOI: 10.1021/acs.jctc.5b00093](https://doi.org/10.1021/acs.jctc.5b00093).
31. <a id="ref-boutin"></a> **MIL-53(Al)/CO₂ breathing and adsorption** — A. Boutin et al., “The Behavior of Flexible MIL-53(Al) upon CH₄ and CO₂ Adsorption,” *The Journal of Physical Chemistry C* 114 (2010), 22237–22244. [DOI: 10.1021/jp108710h](https://doi.org/10.1021/jp108710h).
32. <a id="ref-stracke-evans"></a> **MIL-53 simulations under gas environments** — K. Stracke and J. D. Evans, “Investigating the Temperature-Induced Expansion of MIL-53 under Different Gas Environments Using Molecular Simulations,” *The Journal of Physical Chemistry C* 129 (2025), 3226–3233. [DOI: 10.1021/acs.jpcc.4c06893](https://doi.org/10.1021/acs.jpcc.4c06893). 
33. <a id="ref-mil53-pressure-cp"></a> **Pressure-induced MIL-53(Al) closed-pore structure** — P. G. Yot, Z. Boudene, J. Macia, D. Granier, L. Vanduyfhuys, T. Verstraelen, V. Van Speybroeck, T. Devic, C. Serre, G. Férey, N. Stock, and G. Maurin, “Metal–organic frameworks as potential shock absorbers: the case of the highly flexible MIL-53(Al),” *Chemical Communications* 50 (2014), 9462–9464. [DOI: 10.1039/C4CC03853C](https://doi.org/10.1039/C4CC03853C). 
34. <a id="ref-neirynck"></a> **Anisotropic stress in flexible frameworks** — J. Neirynck, S. Geerinckx, and S. Rogge, “Challenges and best practices in modeling anisotropic stresses in soft polymorphic materials,” *ACS Physical Chemistry Au* 6 (2026), 356–366. [DOI: 10.1021/acsphyschemau.5c00141](https://doi.org/10.1021/acsphyschemau.5c00141).
35. <a id="ref-trappe"></a> **TraPPE CO₂ and mixture parameters** — J. J. Potoff and J. I. Siepmann, “Vapor–liquid equilibria of mixtures containing alkanes, carbon dioxide, and nitrogen,” *AIChE Journal* 47 (2001), 1676–1682. [DOI: 10.1002/aic.690470719](https://doi.org/10.1002/aic.690470719).
36. <a id="ref-mil53-water"></a> **MIL-53(Al)/water flexibility model** — A. Lamaire, J. Wieme, A. E. J. Hoffman, and V. Van Speybroeck, “Atomistic insight in the flexibility and heat transport properties of the stimuli-responsive metal–organic framework MIL-53(Al) for water-adsorption applications using molecular simulations,” *Faraday Discussions* 225 (2021), 301–323. [DOI: 10.1039/D0FD00025F](https://doi.org/10.1039/D0FD00025F). 
37. <a id="ref-peng-robinson"></a> **Peng–Robinson equation of state** — D.-Y. Peng and D. B. Robinson, “A New Two-Constant Equation of State,” *Industrial & Engineering Chemistry Fundamentals* 15 (1976), 59–64. [DOI: 10.1021/i160057a011](https://doi.org/10.1021/i160057a011).









<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

# Validation Workflows

This page collects concrete validation procedures from Modules B and C. These
checks answer different questions; passing a technical smoke test or a static
potential test does not by itself establish converged adsorption results.
The literature supporting the datasets and methods is cited from the project
[References](references.md), while reports retain provenance for project runs.

### Module B corrected evaluation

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


### GoldDAC DFT validation gate

Before running long Widom or GCMC calculations, validate the potential on the
held-out GoldDAC test set used by MOFSimBench. The integrated task compares
MACE-MP and MACE-DAC-1 against DFT interaction energies and combined-system
forces. It never uses the GoldDAC train or validation splits as benchmark
references.

On a network-enabled cluster login node, install the active-environment
dependencies and download the checksummed GoldDAC v3 data and MACE-DAC-1
checkpoint:

```bash
conda activate MOF_sim
bash scripts/run_module_c_golddac_benchmark.sh setup
```

Then run the balanced six-configuration gate and inspect its automatically
generated JSON, CSV, and plot:

```bash
bash scripts/run_module_c_golddac_benchmark.sh smoke
```

Only after the smoke result is technically sound should the complete CO2
test subset be evaluated:

```bash
bash scripts/run_module_c_golddac_benchmark.sh production
```

To isolate the effect of the external D3 correction, run the four-way
ablation matrix (MACE-MP and MACE-DAC, each with and without D3) on identical
configurations. The second script argument selects this profile while the
original one-argument commands remain unchanged:

```bash
bash scripts/run_module_c_golddac_benchmark.sh setup dispersion
bash scripts/run_module_c_golddac_benchmark.sh smoke dispersion
bash scripts/run_module_c_golddac_benchmark.sh production dispersion
```

The smoke profile uses six region-balanced test configurations. The production
profile evaluates all 156 CO2 configurations from the held-out GoldDAC test
split. Its aggregate report includes signed mean and median energy differences
in addition to MAE/RMSE, so systematic overbinding or underestimated repulsion
is not hidden by absolute errors.

Results are written below
`outputs/module_C_potential_benchmark/runs/golddac_co2_*`. The aggregate JSON
reports MAE/RMSE globally, by potential-energy region, and by MOF. GoldDAC v3
is downloaded from DAC-SIM and the protocol follows MOFSimBench ([Ref. 13](references.md#ref-golddac)). The model checkpoint
is pinned to a DAC-SIM Git commit and verified by SHA-256.

This static DFT test diagnoses potential quality. Passing it does not by
itself validate Henry coefficients, adsorption heats, or isotherms; those
remain separate downstream sampling tests.

The MLIP-MC integration uses the active Python environment. It does not create
or switch to another environment. The selected backend is read explicitly from
the benchmark JSON, so installing multiple supported calculators does not
change which model is executed.

Prepare the pinned MLIP-MC package, the selected backend, and its model
checkpoint on a workstation or cluster login node:

```bash
python benchmark.py \
  input_json_files/benchmark_zif8_co2_mlip_mc_widom_smoke.json \
  --setup-mlip-mc \
  --skip-registry-update
```

Inspect the resolved run without performing a calculation:

```bash
python benchmark.py \
  input_json_files/benchmark_zif8_co2_mlip_mc_widom_smoke.json \
  --dry-run \
  --skip-registry-update
```

Run the Widom smoke benchmark:

```bash
python benchmark.py \
  input_json_files/benchmark_zif8_co2_mlip_mc_widom_smoke.json \
  --run-mlip-mc \
  --skip-registry-update
```

If setup and execution must happen in one command, add `--install-missing`.
This invokes pip through the same interpreter that runs `benchmark.py`:

```bash
python benchmark.py CONFIG.json --run-mlip-mc --install-missing
```

For offline compute nodes, always run `--setup-mlip-mc` on a network-enabled
login node first. MLIP-MC is pinned in `requirements-mlip-mc.txt`; model and
dependency metadata are recorded in every Module C run directory.

For detailed commands and historical evidence, see [Module B protocols](modules/module_b_protocols.md), [Module C protocols](modules/module_c_protocols.md), and [Module D protocols](modules/module_d_protocols.md).
