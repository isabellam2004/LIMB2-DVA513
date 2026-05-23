#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN_JSON="$SCRIPT_DIR/json_files/robot_command_tests/latest_live_queue_commands.json"

if [[ ! -f "$PLAN_JSON" ]]; then
  echo "[ERROR] No latest command plan found: $PLAN_JSON" >&2
  echo "Run live mode once first so Camera_testing creates latest_live_queue_commands.json." >&2
  exit 1
fi

python3 "$SCRIPT_DIR/send_command_plan_to_dva513_sim.py" "$PLAN_JSON" "$@"
