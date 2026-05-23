#!/usr/bin/env bash
set -euo pipefail

if [[ "${SEND_TO_LIMB:-0}" != "1" ]]; then
  echo "[SAFE STOP] This script sends real CAN commands to LIMB."
  echo "Run the dry test first:"
  echo "  ./Camera_testing/run_dmp_dry_run.sh 1 move1"
  echo
  echo "If the generated angles look safe and CAN is ready, run:"
  echo "  SEND_TO_LIMB=1 ./Camera_testing/run_dmp_real.sh 1 move1"
  exit 1
fi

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

python3 "$REPO_ROOT/replay_profile.py" "$PROFILE" "$MOVEMENT" \
  --duration "${DURATION:-10}" \
  --fps "${FPS:-10}" \
  --init-delay "${INIT_DELAY:-5}" \
  "$@"
