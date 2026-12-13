# Configuration Reference

Benchmark inputs are JSON files. Start from an example in
`input_json_files/` and keep workflow-specific fields from that example; not
every Module B or C workflow uses only the common schema described here.

Run commands from the repository root. The CLI accepts a path to a JSON file.
If that path does not exist and is relative, the loader also checks
`input_json_files/` for a file with the same basename. Explicit paths are less
ambiguous. Paths stored inside a configuration are generally interpreted
relative to the current working directory, so repository-relative asset paths
should be used from the repository root.

## Common Sections

| Section | Purpose and common fields |
|---|---|
| `material` | `name` for resolver lookup, or an explicit `cif_path`; optional `charge_scheme`, `cif_source`, and `source` select material metadata/assets. |
| `adsorbates` | `components` is a list of gas IDs. Multi-component cases require `mixture`, mapping every component to a gas-phase mole fraction. |
| `conditions` | `temperature_K` and a non-empty `pressures_bar` list. Pressure values are in bar. |
| `benchmark` | `task` (normally `auto`), requested `metrics`, reference selection, and optional workflow-specific settings. |
| `simulation` | Engine, method, framework rigidity, force field, cell representation, cutoffs, electrostatics, and sampling controls. |
| `evaluation` | Adsorption basis, pore-volume and gas-density settings, and reference matching. |
| `convergence` | Minimum replicate count and relative confidence-interval target. The defaults are three replicates and 5% for one component or 20% for mixtures. |
| `output` | Output base directory, `run_id`, overwrite/resume behavior, and whether logs, dumps, restarts, plots, and CSVs are saved. |

The common normalizer supplies defaults when optional fields are absent. For
example, a single-component configuration defaults to CO2, 298.15 K, the
standard pressure grid, LAMMPS/GCMC, a rigid framework, and UFF. Prefer the
complete supplied example over relying on defaults for a scientific run.

<div style="page-break-after: always; visibility: hidden"> 
\pagebreak 
</div>

## Mixtures

Component identifiers are normalized to uppercase. They must be unique and
match the keys in `adsorbates.mixture` exactly. Fractions must be finite,
nonnegative, and sum to 1.0; zero fractions are allowed. A one-component
configuration is normalized to a non-mixture case.

```json
{
	"adsorbates": {
		"components": ["CO2", "N2"],
		"mixture": {"CO2": 0.15, "N2": 0.85}
	}
}
```

## Module Selection

With `benchmark.task` set to `auto`, a normal single-component rigid GCMC
configuration selects Module A. A multi-component mixture selects Module B;
Widom/Henry and potential-benchmark configurations select Module C; flexible
framework or explicit flexibility workflows select Module D. Module D uses separate profiles: the NbOFFIVE paper profile handles planning and
imported-result analysis, while the general classical profile can execute
NVT/NPT MD/GCMC with explicit, validated force-field assets. See the relevant
module guide for workflow-specific constraints.

## Check a Configuration

From the repository root, resolve a plan without materializing inputs or
starting a simulation:

```bash
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
```

The generated capability registries are refreshed by default for Modules A-C;
`--skip-registry-update` suppresses that side effect. Module D skips the global
registry update automatically.

Common validation failures include missing `material.name`/`cif_path`, an
unknown or unsupported asset, duplicate or invalid component IDs, mixture keys
that do not match `components`, nonpositive pressures, duplicate/nonpositive
seeds, and invalid simulation enum values. A successful dry run is a planning
check, not proof that the requested model or simulation is scientifically
validated.
