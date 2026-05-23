#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <subject_id> <move1|move2|move3> [training_file_filter]"
  echo "Example: $0 3 move2 med_set2"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBJECT_ID="$1"
MOVEMENT="$2"
TRAINING_FILTER="${3:-}"

EXTRA_ARGS=(--trajectory-source hybrid)
if [[ -n "$TRAINING_FILTER" ]]; then
  EXTRA_ARGS=(--trajectory-source training --training-file-filter "$TRAINING_FILTER")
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
  --max-deg-per-sec 8 \
  "${EXTRA_ARGS[@]}"
