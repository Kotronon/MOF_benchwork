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
