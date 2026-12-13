# Installation

Run installation commands from the repository root and use the same Python
environment for installing packages and invoking `benchmark.py`.

## Core Python Packages

The core dependencies cover configuration planning, structure conversion,
LAMMPS input generation, parsing, and analysis:

```bash
conda activate MOF_sim
python -m pip install -r requirements.txt
```

The requirements file installs Python libraries only. It does not install a
LAMMPS executable or optional simulation backends.

## External Tools

- **LAMMPS:** required for the classical simulation workflows. The executable
  must be named `lmp` and available on `PATH`. Use a build that includes the
  styles used by the selected input, including GCMC and the configured
  long-range electrostatics support (for example PPPM).
- **CP2K:** required only for Module C workflows that generate DFT labels or
  run CP2K comparisons. The executable is typically `cp2k` or `cp2k.psmp`.
- **OVITO:** optional visualization application; it is not required for the
  benchmark CLI or analysis scripts unless a specific workflow says otherwise.
- **Git LFS:** only needed to fetch optional large uMOF archives tracked with
  LFS. See the [getting-started guide](getting_started.md).

Check executable discovery in the active environment:

```bash
command -v lmp
command -v cp2k || true
```

`cp2k` may be absent when no CP2K workflow is planned. For LAMMPS, `lmp -h`
prints the build's available styles; confirm it supports the styles required
by your configuration before submitting long runs.

## Optional Python Dependencies

Module B's GP active-learning workflows use scikit-learn:

```bash
python -m pip install -r requirements-module-b-al.txt
```

Module C dependencies vary by backend and model. The pinned MLIP-MC base
requirements are in `requirements-mlip-mc.txt`; the configured backend may
require an additional package or checkpoint. Use the workflow's setup command
from [the Module C guide](modules/module_c.md). `--install-missing` explicitly permits
installation/download in the active environment, so use it only on a machine
where that is intended. Some specialized uMOF workflows have additional
requirements documented in `requirements-module-c-umof.txt` and their
workflow-specific guide.

Do not install every optional backend into one environment by default: model
packages can have incompatible version constraints. Install only what the
selected workflow requires and preserve the environment/version record with
the run.

## Verify the Python Environment

```bash
python -c "import ase, CoolProp, matplotlib, numpy, pandas, scipy; print('core imports OK')"
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
```

The first command checks the core imports. The dry run additionally checks
configuration loading, asset resolution, and planning for the supplied example;
it does not run LAMMPS.
