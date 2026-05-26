#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

EXTRA_ARGS=()
HAS_SIMULATION_FLAG=0
HAS_REAL_FLAG=0
HAS_TRAJECTORY_SOURCE=0
HAS_TRAINING_FILTER=0
HAS_FPS=0
HAS_QUIET=0

for arg in "$@"; do
  case "$arg" in
    --simulate|--no-camera|--replay-once)
      HAS_SIMULATION_FLAG=1
      ;;
    --real)
      HAS_SIMULATION_FLAG=1
      HAS_REAL_FLAG=1
      ;;
    --trajectory-source)
      HAS_TRAJECTORY_SOURCE=1
      ;;
    --training-file-filter)
      HAS_TRAINING_FILTER=1
      ;;
    --fps|--fps=*)
      HAS_FPS=1
      ;;
    --quiet)
      HAS_QUIET=1
      ;;
  esac
done

if [[ "$HAS_SIMULATION_FLAG" -eq 0 ]]; then
  # The normal demo path is camera live -> GA queue -> PyBullet simulation.
  # Real CAN still requires explicitly passing --real and SEND_TO_LIMB=1.
  EXTRA_ARGS=(--simulate)
fi

if [[ "$HAS_REAL_FLAG" -eq 0 ]]; then
  # Simulation should be visually close to the recorded training sequence.
  # Keep real-CAN behavior explicit and separate.
  if [[ "$HAS_TRAJECTORY_SOURCE" -eq 0 ]]; then
    EXTRA_ARGS+=(--trajectory-source guided_training)
  fi
  if [[ "$HAS_FPS" -eq 0 ]]; then
    EXTRA_ARGS+=(--fps "${FPS:-20}")
  fi
fi

if [[ "${VERBOSE:-0}" != "1" && "$HAS_QUIET" -eq 0 ]]; then
  EXTRA_ARGS+=(--quiet)
fi

python3 "$SCRIPT_DIR/live_replay_queue.py" "${EXTRA_ARGS[@]}" "$@"
