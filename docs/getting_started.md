# Getting started

Run commands from the repository root. Activate the environment used for the
project; the examples below use the existing `MOF_sim` Conda environment:

```bash
conda activate MOF_sim
```

Install the core Python dependencies with pip inside the active environment:

```bash
python -m pip install -r requirements.txt
```

For a first configuration-only check and a Module A preparation/smoke test:

```bash
python benchmark.py input_json_files/benchmark.json --dry-run --skip-registry-update
python benchmark.py input_json_files/benchmark.json --prepare --skip-registry-update
python benchmark.py input_json_files/benchmark.json --run-test --skip-registry-update
```

The dry run does not launch LAMMPS. The preparation and smoke test require the
configured data assets; the smoke test also requires `lmp` on `PATH`. Use
`--skip-registry-update` when you do not want the CLI to refresh generated
capability registries as part of planning.

### Git LFS for uMOF archives

The optional uMOF ZIP archives are tracked with Git LFS because GitHub rejects
regular Git files larger than 100 MB. On macOS, install/configure Git LFS and
verify the archive rules with:

```bash
bash scripts/setup_git_lfs.sh
```

If the ZIPs have already been committed as regular Git blobs, convert the
current local branch history before pushing. This rewrites local commit IDs, so
run it only with a clean working tree and before publishing those commits:

```bash
git lfs migrate import \
  --include="external/umof_data.zip,external/umof_models.zip" \
  --include-ref="refs/heads/$(git branch --show-current)"
git lfs ls-files
git push
```

`requirements.txt` covers the core Python packages only. LAMMPS must be
installed separately and expose `lmp` on `PATH`. CP2K is needed only for
Module C active-learning workflows; OVITO is optional for visualization.

Module B's optional GP active-learning commands need scikit-learn:

```bash
python -m pip install -r requirements-module-b-al.txt
```

Module C MLIP-MC dependencies are pinned in `requirements-mlip-mc.txt`. For a
configured backend and model, use the matching setup command in
[the Module C guide](modules/module_c.md); adding `--install-missing` allows it to
install missing packages/assets in the active environment and may access the
network. See [installation](installation.md) for the external-tool checklist.
