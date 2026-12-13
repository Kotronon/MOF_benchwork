# Architecture

## Pipeline architecture

This page describes the **software execution pipeline**. The scientific
evidence pipeline, including why each stage exists and how to bound its claims,
is documented in the [Scientific workflow and decision rationale](scientific_workflow.md).

`benchmark.py` is the CLI orchestrator. It loads and normalizes the input JSON,
builds a run plan, and delegates module-specific behavior through the explicit
registry in `modules/registry.py`. Keeping module selection and metadata in the
registry avoids hard-coding those details in the CLI.

Registered modules share the same public contract from `modules/base.py`:

- metadata: `id`, `name`, `slug`, `task_aliases`, `default_metrics`
- selection: `selection_score(config)`
- execution hooks: `assess`, `prepare`, `materialize`, `run_test`, `run`, `evaluate`

Modules A, B, and C reuse the shared planning and materialization pipeline
where possible. Module D also has a general classical LAMMPS path for NVT/NPT
MD/GCMC with a supplied flexible potential. Its separate NbOFFIVE paper profile
supports planning and analysis of imported measurements; that profile does not
execute MD/GCMC. See [module architecture](architecture_modules.md) for the
code boundaries and [Module D](modules/module_d.md) for the workflow limits.


## Module selection rules

Automatic selection is property-based and centralized in `modules/registry.py`.

- Module A is the default for single-component rigid-framework GCMC.
- Module B is selected for multi-component mixture cases.
- Module C is selected for Widom/Henry or potential-benchmark workflows.
- Module D is selected for flexible-framework or MD/GCMC-flexibility workflows.

If a user provides one component with `mixture: {"CO2": 1.0}`, the config
normalizer treats it as a single-component case and sets `mixture` to `null`.
That keeps the run in Module A.
Inspect any resolved plan without running a simulation:

```bash
python benchmark.py CONFIG.json --dry-run --skip-registry-update
```

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>


## Adding a new module

To add a module:

1. Implement module-specific preparation, execution, and evaluation functions if
   the shared pipeline is not sufficient.
2. Add a `BenchmarkModule` or subclass instance to `MODULE_REGISTRY`.
3. Define unique `task_aliases`, stable `default_metrics`, and a
   `selection_score(config)` function.
4. Add tests for registry uniqueness, automatic selection, and at least one
   dry-run plan.

Avoid adding module-specific branches to `benchmark.py` unless the module needs
a new CLI command that cannot be expressed through the generic prepare/run/evaluate
path.
