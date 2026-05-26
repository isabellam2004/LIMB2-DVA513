#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <subject_id> <move> [guided_training|hybrid|training|raw_training|template|ga|waypoints|training_filter] [training_filter]"
  echo "Default: guided_training = representative training recordings + GA amplitude"
  echo "Example: $0 1 move3"
  echo "Debug one set with guided training: $0 1 move3 med_set2"
  echo "Raw replay one set only: $0 1 move3 raw_training med_set2"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBJECT_ID="$1"
MOVEMENT="$2"
SOURCE_OR_FILTER="${3:-guided_training}"
EXTRA_FILTER="${4:-}"
SIM_FPS="${FPS:-20}"
QUIET_ARGS=()
if [[ "${VERBOSE:-0}" != "1" ]]; then
  QUIET_ARGS=(--quiet)
fi

case "$SOURCE_OR_FILTER" in
  guided_training)
    EXTRA_ARGS=(--trajectory-source guided_training)
    if [[ -n "$EXTRA_FILTER" ]]; then
      EXTRA_ARGS+=(--training-file-filter "$EXTRA_FILTER")
      SOURCE_LABEL="guided_training filtered by '$EXTRA_FILTER'"
    else
      SOURCE_LABEL="guided_training representative set"
    fi
    ;;
  hybrid|training|template|ga|waypoints)
    EXTRA_ARGS=(--trajectory-source "$SOURCE_OR_FILTER")
    SOURCE_LABEL="$SOURCE_OR_FILTER"
    ;;
  raw|raw_training)
    EXTRA_ARGS=(--trajectory-source raw_training)
    if [[ -n "$EXTRA_FILTER" ]]; then
      EXTRA_ARGS+=(--training-file-filter "$EXTRA_FILTER")
    fi
    SOURCE_LABEL="raw_training${EXTRA_FILTER:+ filtered by '$EXTRA_FILTER'}"
    ;;
  *)
    EXTRA_ARGS=(--trajectory-source guided_training --training-file-filter "$SOURCE_OR_FILTER")
    SOURCE_LABEL="guided_training filtered by '$SOURCE_OR_FILTER'"
    ;;
esac

if [[ "$SOURCE_OR_FILTER" == "guided_training" ]]; then
  echo "[DEBUG] Using selected training sequence with light GA amplitude: $SOURCE_LABEL"
elif [[ "$SOURCE_OR_FILTER" == "hybrid" ]]; then
  echo "[DEBUG] Using GA + all training files."
elif [[ "$SOURCE_OR_FILTER" == "training" ]]; then
  echo "[DEBUG] Using all training files without GA styling."
else
  echo "[DEBUG] Using trajectory source: $SOURCE_LABEL"
fi

python3 "$SCRIPT_DIR/live_replay_queue.py" \
  --replay-once \
  --simulate \
  --subject-id "$SUBJECT_ID" \
  --movement "$MOVEMENT" \
  --duration 10 \
  --fps "$SIM_FPS" \
  --init-delay 0 \
  --velocity 8 \
  --max-deg-per-sec 100 \
  "${QUIET_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
