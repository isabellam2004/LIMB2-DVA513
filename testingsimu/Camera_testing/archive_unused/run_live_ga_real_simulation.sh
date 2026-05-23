#!/usr/bin/env bash
set -euo pipefail

LIMB_PY="/Users/sarazrno/LIMB-HT25/LIMB Simulation/.mamba_limb_sim/bin/python"
CAMERA_DIR="/Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing"
SELECTION_JSON="$CAMERA_DIR/json_files/robot_bridge/latest_limb_selection.json"

cd "$CAMERA_DIR"

"$LIMB_PY" live_simulation_from_camera_bridge.py \
  --selection-json "$SELECTION_JSON" \
  --trajectory-generator smoothstep \
  --allowed-movements move1,move2,move3 \
  --reset-at-end \
  --table-start \
  --hard-sync
