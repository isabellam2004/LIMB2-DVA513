#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_SCRIPT="${SIM_SCRIPT:-/Users/sarazrno/LIMB-HT25/LIMB Simulation/simulation_from_limb2_commands.py}"
SIM_PYTHON="${SIM_PYTHON:-/Users/sarazrno/LIMB-HT25/LIMB Simulation/.mamba_limb_sim/bin/python}"
OUTPUT_JSON="${OUTPUT_JSON:-$SCRIPT_DIR/json_files/robot_command_tests/latest_selected_sim_commands.json}"

if [[ ! -f "$SIM_SCRIPT" ]]; then
  echo "[ERROR] Missing simulation bridge: $SIM_SCRIPT" >&2
  exit 1
fi

if ! "$SIM_PYTHON" -c "import pybullet" >/dev/null 2>&1; then
  echo "[ERROR] pybullet is not installed for: $SIM_PYTHON" >&2
  echo "Install it in the Python environment used for LIMB-HT25, then rerun:" >&2
  echo "  $SIM_PYTHON -m pip install pybullet" >&2
  echo "If your simulation uses another Python, run with:" >&2
  echo "  SIM_PYTHON=/path/to/python ./Camera_testing/run_selected_dmp_simulation.sh" >&2
  exit 1
fi

SIM_ARGS=()
DMP_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --direct|--sim-direct)
      SIM_ARGS+=("--direct")
      shift
      ;;
    --hold-end|--sim-hold-end|--speed|--sim-speed)
      key="$1"
      value="${2:-}"
      if [[ -z "$value" ]]; then
        echo "[ERROR] Missing value for $key" >&2
        exit 1
      fi
      case "$key" in
        --sim-hold-end) key="--hold-end" ;;
        --sim-speed) key="--speed" ;;
      esac
      SIM_ARGS+=("$key" "$value")
      shift 2
      ;;
    *)
      DMP_ARGS+=("$1")
      shift
      ;;
  esac
done

OUTPUT_JSON="$OUTPUT_JSON" "$SCRIPT_DIR/run_selected_dmp_dry_run.sh" "${DMP_ARGS[@]}"

echo
echo "[INFO] Opening LIMB-HT25 simulation with generated command plan..."
"$SIM_PYTHON" "$SIM_SCRIPT" "$OUTPUT_JSON" "${SIM_ARGS[@]}"
