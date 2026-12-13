# Troubleshooting

Run commands from the repository root and first check the resolved plan:

```bash
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
```

This separates configuration/resolver problems from simulation failures.

## Common Problems

### Configuration file not found

Use the explicit path under `input_json_files/`. The loader also tries that
directory for a relative filename that is not found in the current directory,
but explicit paths avoid confusion about the working directory.

### `lmp` is missing or a LAMMPS style is unavailable

Activate the environment containing LAMMPS and confirm `command -v lmp` finds
the executable. Check `lmp -h` for the GCMC and K-space styles used by the
generated input. Installing the Python requirements does not install LAMMPS.

### Material, charge, or force-field resolution fails

Check the material name, configured charge scheme, CIF path, and available
force-field/molecule definitions. For an explicit structure, set
`material.cif_path` to an existing CIF and provide compatible charge and
interaction data. The resolver does not invent missing framework charges or
force-field parameters. An applicability warning is not evidence that an
unsupported setup is scientifically valid.

### Minimum-image or cell-size validation fails

The selected periodic cell may be too small for the cutoff. Review the resolved
cell and cutoff, then choose a suitable `simulation.unit_cells` or cell
representation. Do not set `minimum_image_policy` to `warn` or `ignore` simply
to bypass a physically relevant check.

### Mixture configuration is rejected

`adsorbates.mixture` must include exactly the configured component IDs. Each
fraction must be finite and nonnegative, and all fractions must sum to 1.0.
Component IDs are case-normalized to uppercase.

### Existing run cannot be resumed

Resume checks protect the original physical setup and input assets. If settings
or inputs changed, select a new `--run-id`; do not modify an archived run to
make it appear resumable. For Modules A-C, use `--no-overwrite` when an existing
directory must be protected. Module D always preserves an existing preparation
bundle and only resumes an identical plan.

### Module D reports that execution is unavailable

The NbOFFIVE paper profile only prepares a plan and evaluates imported cycle
data. The general classical profile can execute NVT/NPT MD/GCMC when a complete
parameterized potential and compatible LAMMPS build are available. Check
[the Module D guide](modules/module_d.md) for profile-specific prerequisites.

### Module C backend or checkpoint is missing

Use the setup command documented for the selected Module C workflow. A
`--dry-run` can inspect planning but does not guarantee that an optional model
package, GPU runtime, or checkpoint is installed. `--install-missing` may
modify the active Python environment and download assets; use it deliberately
on a network-enabled setup machine.

## Collecting Useful Diagnostics

When reporting a failure, include the input JSON (with private paths removed if
needed), the full command, Python environment, selected module, and the relevant
run log. Avoid sharing only the final error line when earlier LAMMPS or backend
messages identify the cause. For convergence or scientific-validity questions,
include independent seeds and sampling settings as well as the logs.
