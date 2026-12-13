#!/usr/bin/env bash
# Run one diagnostic stage at a time; preserve every prior LAMMPS log.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/run_module_d_diagnostics.sh {opening-singlepoints|opening-minimize|opening-continue|classical-poses|classical-selected-poses} /absolute/path/to/lmp" >&2
  exit 2
fi
stage="$1"
lmp="$2"
if [[ ! -x "$lmp" ]]; then
  echo "LAMMPS executable is missing or not executable: $lmp" >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

run_input() {
  local directory="$1" input="$2" log="$3"
  if [[ -e "$directory/$log" ]]; then
    echo "Preserving existing log: $directory/$log" >&2
    exit 1
  fi
  (cd "$directory" && "$lmp" -in "$input" -log "$log")
}

case "$stage" in
  opening-singlepoints)
    python3 "$root/scripts/prepare_module_d_opening_probe.py"
    directory="$root/outputs/module_D_mil53_co2/opening_probe_v1"
    for label in open_000 open_025 open_050 open_075 open_100; do
      run_input "$directory" "${label}_singlepoint.in" "${label}_singlepoint.log"
    done
    ;;
  opening-minimize)
    python3 "$root/scripts/prepare_module_d_opening_probe.py"
    directory="$root/outputs/module_D_mil53_co2/opening_probe_v1"
    for label in open_025 open_050; do
      run_input "$directory" "${label}_fixedcell_min.in" "${label}_fixedcell_min.log"
    done
    ;;
  opening-continue)
    python3 "$root/scripts/prepare_module_d_opening_continue.py"
    directory="$root/outputs/module_D_mil53_co2/opening_probe_v1"
    for label in open_025 open_050; do
      run_input "$directory" "${label}_continue.in" "${label}_continue.log"
    done
    ;;
  classical-poses)
    python3 "$root/scripts/prepare_module_d_pose_energy.py"
    directory="$root/outputs/module_D_mil53_co2/pose_energy_classical_v1"
    for label in mh_p5bar_near_host_O mh_p5bar_median_host_O mh_p7bar_near_host_O mh_p7bar_median_host_O; do
      run_input "$directory/$label" cross_energy.in cross_energy.log
    done
    ;;
  classical-selected-poses)
    python3 "$root/scripts/prepare_module_d_classical_selected_poses.py"
    python3 "$root/scripts/prepare_module_d_pose_energy.py" \
      --poses "$root/reports/module_d_cause_audit_2026-11-23/energy_poses_classical_selected" \
      --directory "$root/outputs/module_D_mil53_co2/pose_energy_classical_selected_v1"
    directory="$root/outputs/module_D_mil53_co2/pose_energy_classical_selected_v1"
    for label in classical_p5bar_near_host_O classical_p5bar_median_host_O classical_p7bar_near_host_O classical_p7bar_median_host_O; do
      run_input "$directory/$label" cross_energy.in cross_energy.log
    done
    ;;
  *)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac
