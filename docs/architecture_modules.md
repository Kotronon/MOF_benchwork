# Module architecture

This page maps the code to the four benchmark modules. For the complete CLI
flow and module selection rules, see [Architecture](architecture.md). Run all
module commands from the repository root.

## Source layout

| Module | Source | Main responsibility |
| --- | --- | --- |
| A | `modules/module_a_adsorption.py` | Single-component rigid adsorption helpers; shared execution lives in `pipeline/` |
| B | `modules/module_b/` | Mixture selectivity and GCMC active-learning campaigns |
| C | `modules/module_c_mlips/` | Potential comparisons, MLIP adsorption, CP2K active learning, and uMOF workflows |
| D | `modules/module_d/` | Flexible-framework planning, classical execution, and MIL-53 assets |

`modules/base.py` defines the shared `BenchmarkModule` interface, and
`modules/registry.py` chooses a module from normalized configuration. The
top-level `benchmark.py` dispatches CLI actions. `pipeline/` handles common
configuration, planning, preparation, execution, and evaluation; `resolvers/`
selects assets; `engines/` wraps simulation-specific execution; `analysis/`
contains post-processing. Module packages import shared services, but shared
services should not contain workflow-specific scientific choices.

## Module B package

| File | Role |
| --- | --- |
| `selectivity.py` | Mixture observables and the earlier CO₂/N₂ candidate interface |
| `campaign.py` | General noise-aware GP campaign state and CLI (`python -m modules.module_b.campaign`) |
| `active_learning.py` | Earlier campaign interface and helpers |
| `profiles.py` | Deterministic candidate and paper-profile definitions |
| `runtime.py` | Locks, asset fingerprints, and uncertainty utilities |
| `cluster.py`, `extension.py`, `comparison.py` | Cluster preparation, extension, and random comparison workflows |
| `reporting.py`, `cluster_reporting.py` | Human-readable and tabular campaign reports |



The general campaign entry point is `modules.module_b.campaign`; the cluster
and comparison shell scripts call their respective package modules. The
[Module B guide](modules/module_b.md) explains the scientific workflow and
campaign procedures.

## Module C package

`modules/module_c_mlips/` already has separate `active_learning/`, `datasets/`,
and `potential_backends/` subpackages. The first holds candidate generation,
CP2K labeling, training, and committee selection. The second loads benchmark
configurations; the third adapts LAMMPS, MACE, and NequIP potentials. Top-level
files in this package coordinate campaigns, MLIP-MC runs, model assets, and
uMOF fine-tuning. See [Module C](modules/module_c.md) and the
[active-learning implementation](../modules/module_c_mlips/active_learning/training.py).

## Module D package

`flexibility.py` defines the framework-flexibility module and its planning
contract. `general.py` implements the explicit classical NVT/NPT MD/GCMC
profile. `mil53.py` prepares and verifies the MIL-53 reference assets. The
NbOFFIVE paper profile remains a planning and imported-data analysis path.
See [Module D](modules/module_d.md) and the
[general profile guide](modules/module_d_protocols.md).

## Adding code and documentation

1. Put files that belong to one module inside its package. Module A can stay a
   single file until it needs multiple source files.
2. Add cross-module behavior to a shared package only when it is genuinely
   shared; keep model-specific assumptions in the owning module.
3. Update `modules/registry.py` when module selection or metadata changes.
4. Document public commands, configuration, output schema, and scientific
   limits in `docs/modules/`. Keep personal research reviews outside `docs/`.
5. Keep `README.md` at the repository root as the short entry point. Source
   documentation belongs under `docs/`; generated run reports remain in their
   run directories.
6. Run the relevant tests from [Testing](testing.md) and a CLI dry run after
   changing imports, packaging, or command paths.

For detailed commands and historical evidence, see [Module B protocols](modules/module_b_protocols.md), [Module C protocols](modules/module_c_protocols.md), and [Module D protocols](modules/module_d_protocols.md).
