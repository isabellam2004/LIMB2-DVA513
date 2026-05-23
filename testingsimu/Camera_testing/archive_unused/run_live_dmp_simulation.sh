#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_SCRIPT="${SIM_SCRIPT:-/Users/sarazrno/LIMB-HT25/LIMB Simulation/live_simulation_from_camera_bridge.py}"
SIM_PYTHON="${SIM_PYTHON:-/Users/sarazrno/LIMB-HT25/LIMB Simulation/.mamba_limb_sim/bin/python}"

if [[ ! -f "$SIM_SCRIPT" ]]; then
  echo "[ERROR] Missing live simulation bridge: $SIM_SCRIPT" >&2
  exit 1
fi

if ! "$SIM_PYTHON" -c "import pybullet" >/dev/null 2>&1; then
  echo "[ERROR] pybullet is not installed for: $SIM_PYTHON" >&2
  exit 1
fi

echo "[INFO] Starting LIVE camera -> GA smoothstep -> simulation bridge"
echo "[INFO] Keep limb_vision_test running in Live Tracking mode in another terminal."
"$SIM_PYTHON" "$SIM_SCRIPT" "$@"
