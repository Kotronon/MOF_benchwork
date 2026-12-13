#!/usr/bin/env bash
# Run classical LP cases, then FLAMES MH at 5 and 7 bar in one allocation.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-python3}"
flames_python_bin="${FLAMES_PYTHON_BIN:-$python_bin}"
flames_device="${FLAMES_DEVICE:-cuda}"
lammps_bin="${LAMMPS_BIN:-/home/ge64zuq/lammps-stable_22Jul2025_update4/src/lmp_serial}"
campaign_dir="${CAMPAIGN_DIR:-outputs/module_D_mil53_co2/runs/classical_phase_lp_5_7bar_seed12345_v1}"
flames_config="input_json_files/module_d_mil53_phase_screen/flames_mh_lp.json"

"$flames_python_bin" scripts/run_module_d_mil53_flames_umof.py "$flames_config" --dry-run
"$flames_python_bin" -c 'import flames.gcmc, torch, sys; assert sys.argv[1] != "cuda" or torch.cuda.is_available(), "FLAMES_DEVICE=cuda requires an allocated CUDA GPU"' "$flames_device"

"$python_bin" scripts/run_module_d_mil53.py all \
  --directory "$campaign_dir" \
  --command "$lammps_bin"

"$flames_python_bin" scripts/run_module_d_mil53_flames_umof.py "$flames_config" \
  --device "$flames_device" \
  --skip-complete
