# Output Layout

Output paths are relative to the repository root when commands are run there.
For Modules A-C, the default base is `outputs/<module-slug>/`, such as
`outputs/module_A_co2_isotherm/` for the supplied single-component example.
Setting `output.directory` in the input JSON replaces that base directory.

## Run Directories

Without a run ID, the shared preparation pipeline uses the base directory's
`work/` folder. With `output.run_id` (or CLI `--run-id`), files are isolated at
`<base>/runs/<run-id>/`. `--new-run` creates a timestamp-based run ID. For
repeatable campaigns, choose and record a descriptive ID.

Module A-C preparation commonly creates:

| Path | Contents |
|---|---|
| `inputs/` | Generated LAMMPS input scripts and resume inputs |
| `data/` | Converted framework data for LAMMPS |
| `forcefield/` and `molecules/` | Generated force-field include and guest templates |
| `source/` | Copies of resolved input assets and references |
| `logs/` | LAMMPS logs when enabled |
| `dumps/` | Trajectories when enabled; can consume substantial disk space |
| `restarts/` | LAMMPS restart files when enabled |

Evaluation/report names depend on the workflow. The common run plan names
`benchmark_report.json`, `benchmark_table.csv`, and `isotherm_plot.png`;
mixture workflows also produce component-resolved files such as
`mixture_results.csv` and `selectivity_surface.csv`. Module C workflows have
their own `results/`, `reports/`, and analysis outputs; see [Module C](modules/module_c.md).

## Module D Planning Bundles

The Module D NbOFFIVE paper profile uses its configured base directory and run ID to create a planning
bundle, not a simulation result directory. The supplied profile creates
`outputs/module_D_nboffive_water/runs/planning_lammps_v1/` with a plan, case
table, cycle-results template, README, and archived reference inputs. Imported
cycle measurements are analyzed separately. See
[the Module D guide](modules/module_d.md) for the schema and execution
boundary.

## Preserve Existing Results

For Modules A-C, `output.overwrite` defaults to `true`; reusing the default
`work/` directory can replace its contents during materialization. Use a new
`--run-id` for a new campaign or `--no-overwrite` to protect an existing
directory. `--resume` is for continuing/reusing a compatible run and verifies
that its physical settings and source inputs have not changed. If they have,
start a new run ID rather than editing archived inputs in place.

Module D preparation bundles are immutable: an existing directory is not
overwritten. Use `--prepare --resume` only to verify and reuse an identical
bundle; use a new run ID for changed settings.

The `output` settings `save_logs`, `save_dumps`, `save_restarts`, `save_plots`,
and `save_csv` control optional artifacts where supported. Dumps and restart
files are especially useful for diagnostics/resume but may be large.

## Coordinated Remaining Campaigns

The repository-root helper `scripts/run_remaining.sh` coordinates the prepared
Module B MOF-5 active-learning campaign and the frozen uMOF completion campaign
from Module C. It does not change model parameters, point budgets, or retry
limits. The two campaign-specific guides remain the source for their protocols:
[Module B](modules/module_b.md) and [Module C](modules/module_c.md).

Inspect the plan without launching simulations, or run both branches:

```bash
bash scripts/run_remaining.sh all --gpu 0 --plan
bash scripts/run_remaining.sh all --gpu 0
```

Run only one branch when needed:

```bash
bash scripts/run_remaining.sh module-b
bash scripts/run_remaining.sh umof --gpu 0
```

The Module B branch runs active learning, shared holdouts, and the random
control. The random branch waits for the full common initial design, including
scheduled precision repeats; after that, branches may run concurrently. Its
default worker setting uses three jobs per branch (up to nine CPU cores); with
`--jobs 1`, each branch uses up to three concurrent seed processes. A single
writer per campaign is enforced by locks. A pending holdout resumes with the
holdout command, while a training request resumes with start/resume. If active
learning fails, the waiting random control is stopped; independent completed
branches are retained. The helper does not retry technical failures
automatically.

The uMOF branch completes POLAR first, then missing MH jobs, reusing outputs
only when their archived identities and checksums match. A restarted uMOF job
uses the original seed in a new attempt path.

`--gpu` is a physical `nvidia-smi` index. Before each uMOF job the helper waits
for that GPU and the campaign's write locks, but it does not reserve the GPU
system-wide. Do not select a device used by another process. A technical error
is not retried automatically. Use a persistent `tmux`/`screen` session for
multi-day runs; the helper is a foreground process and will not survive closing
its terminal session.

On Ctrl-C or SIGTERM, the helper stops only process groups it started; processes
that were already running beforehand are outside its control. Logs and
machine-readable state are written below `outputs/remaining_runs/`:

```bash
tail -f outputs/remaining_runs/al.log
tail -f outputs/remaining_runs/holdouts.log
tail -f outputs/remaining_runs/random.log
tail -f outputs/remaining_runs/umof.log
cat outputs/remaining_runs/*.json
```

A second coordinator for the same branches is rejected. After interruption,
repeat the same command. Investigate any stored technical Module B error and
resume it with the campaign-specific bounded command before retrying the
coordinator. A completed helper means the configured work and reports were
processed, not that outstanding precision, sampling, or external
physical-validation issues have been resolved.

For detailed commands and historical evidence, see [Module B protocols](modules/module_b_protocols.md), [Module C protocols](modules/module_c_protocols.md), and [Module D protocols](modules/module_d_protocols.md).
