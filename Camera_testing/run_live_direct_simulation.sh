#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="/Users/sarazrno/LIMB-HT25/LIMB Simulation"
SIM_APP="$SIM_DIR/simulation.py"

SIM_PYTHON="python3"
if [[ -x "$SIM_DIR/.mamba_limb_sim/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.mamba_limb_sim/bin/python"
elif [[ -x "$SIM_DIR/.venv_limb_sim311/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.venv_limb_sim311/bin/python"
elif [[ -x "$SIM_DIR/.venv_limb_sim/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.venv_limb_sim/bin/python"
fi

if [[ ! -f "$SIM_APP" ]]; then
  echo "[ERROR] Missing DVA513 simulation app: $SIM_APP" >&2
  exit 1
fi

if ! pgrep -f "simulation.py --no-sensors --udp-camera" >/dev/null 2>&1; then
  echo "[START] Starting LIMB-HT25 PyBullet simulation.py..."
  (cd "$SIM_DIR" && "$SIM_PYTHON" "$SIM_APP" --no-sensors --udp-camera --control-source pybullet) &
  sleep 3
else
  echo "[START] LIMB-HT25 simulation.py already running."
fi

echo "[START] Starting live camera -> simulation bridge..."
python3 "$SCRIPT_DIR/live_camera_to_dva513_sim.py" "$@" &
BRIDGE_PID=$!

cleanup() {
  kill "$BRIDGE_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[START] Starting camera directly in Live mode (auto-identify subject)..."
printf "2\n0\n" | FORCE_REBUILD="${FORCE_REBUILD:-0}" "$SCRIPT_DIR/run_camera_mac.sh"
