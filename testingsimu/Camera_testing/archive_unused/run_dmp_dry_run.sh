#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PATIENT_ID="${1:-1}"
if [[ $# -gt 0 ]]; then shift; fi

MOVEMENT="${1:-move1}"
if [[ $# -gt 0 ]]; then shift; fi

PROFILE="$SCRIPT_DIR/json_files/ga_profiles/patient_${PATIENT_ID}_profile.json"
if [[ ! -f "$PROFILE" ]]; then
  echo "[ERROR] Missing GA profile: $PROFILE" >&2
  exit 1
fi

OUTPUT_DIR="$SCRIPT_DIR/json_files/robot_command_tests"
mkdir -p "$OUTPUT_DIR"
OUTPUT_JSON="${OUTPUT_JSON:-$OUTPUT_DIR/patient_${PATIENT_ID}_${MOVEMENT}_dmp_commands.json}"

python3 "$REPO_ROOT/replay_profile.py" "$PROFILE" "$MOVEMENT" \
  --dry-run \
  --duration "${DURATION:-10}" \
  --fps "${FPS:-10}" \
  --init-delay "${INIT_DELAY:-0}" \
  --output-json "$OUTPUT_JSON" \
  "$@"

echo
echo "[OK] Dry-run complete. Review angles here:"
echo "$OUTPUT_JSON"
