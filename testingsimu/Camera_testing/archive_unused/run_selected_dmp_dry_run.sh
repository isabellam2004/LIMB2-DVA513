#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SELECTION_JSON="$SCRIPT_DIR/json_files/robot_bridge/latest_limb_selection.json"

if [[ ! -f "$SELECTION_JSON" ]]; then
  echo "[ERROR] No camera selection found yet: $SELECTION_JSON" >&2
  echo "Start limb_vision_test in Live mode first so it can identify patient + movement." >&2
  exit 1
fi

read -r PATIENT_ID MOVEMENT GA_FILE < <(
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("patient_id", 1), d.get("movement", "move1"), d.get("ga_file", ""))' "$SELECTION_JSON"
)

PROFILE="${GA_FILE%%#*}"
if [[ -z "$PROFILE" || ! -f "$PROFILE" ]]; then
  PROFILE="$SCRIPT_DIR/json_files/ga_profiles/patient_${PATIENT_ID}_profile.json"
fi

if [[ ! -f "$PROFILE" ]]; then
  echo "[ERROR] Missing selected GA profile: $PROFILE" >&2
  exit 1
fi

OUTPUT_DIR="$SCRIPT_DIR/json_files/robot_command_tests"
mkdir -p "$OUTPUT_DIR"
OUTPUT_JSON="${OUTPUT_JSON:-$OUTPUT_DIR/patient_${PATIENT_ID}_${MOVEMENT}_dmp_commands.json}"

echo "[INFO] Camera selected Patient $PATIENT_ID / $MOVEMENT"
echo "[INFO] Using GA profile: $PROFILE"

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
