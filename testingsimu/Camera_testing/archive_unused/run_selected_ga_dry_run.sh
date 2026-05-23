#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$SCRIPT_DIR/run_selected_dmp_dry_run.sh" "$@" \
  --trajectory-generator smoothstep \
  --reset-at-end
