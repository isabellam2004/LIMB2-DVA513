#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <subject_id> <move> [hybrid|training|template|ga|waypoints|training_filter]"
  echo "Default: hybrid = GA + all training files"
  echo "Example: $0 1 move3"
  echo "Debug one set only: $0 1 move3 med_set2"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBJECT_ID="$1"
MOVEMENT="$2"
SOURCE_OR_FILTER="${3:-hybrid}"

case "$SOURCE_OR_FILTER" in
  hybrid|training|template|ga|waypoints)
    EXTRA_ARGS=(--trajectory-source "$SOURCE_OR_FILTER")
    SOURCE_LABEL="$SOURCE_OR_FILTER"
    ;;
  *)
    EXTRA_ARGS=(--trajectory-source hybrid --training-file-filter "$SOURCE_OR_FILTER")
    SOURCE_LABEL="hybrid filtered by '$SOURCE_OR_FILTER'"
    ;;
esac

if [[ "$SOURCE_OR_FILTER" == "hybrid" ]]; then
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
  --fps 5 \
  --init-delay 0 \
  --velocity 8 \
  --max-deg-per-sec 100 \
  "${EXTRA_ARGS[@]}"
