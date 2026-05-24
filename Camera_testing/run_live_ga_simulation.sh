#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="/Users/sarazrno/LIMB-HT25/LIMB Simulation"
SIM_APP="$SIM_DIR/simulation.py"

SIM_PYTHON="python3"
if [[ -x "$SIM_DIR/.mamba_limb_sim/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.mamba_limb_sim/bin/python"
elif [[ -x "$SIM_DIR/.venv_limb_sim311/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.venv_limb_sim311/bin/python"
elif [[ -x "$SIM_DIR/.venv_limb_sim/bin/python" ]]; then
  SIM_PYTHON="$SIM_DIR/.venv_limb_sim/bin/python"
fi

if [[ ! -f "$SIM_APP" ]]; then
  echo "[ERROR] Missing DVA513 simulation app: $SIM_APP" >&2
  exit 1
fi

if ! pgrep -f "simulation.py --no-sensors --udp-camera" >/dev/null 2>&1; then
  echo "[START] Starting LIMB-HT25 PyBullet simulation.py..."
  (cd "$SIM_DIR" && "$SIM_PYTHON" "$SIM_APP" --no-sensors --udp-camera --control-source pybullet) &
  sleep 3
else
  echo "[START] LIMB-HT25 simulation.py already running."
fi

# --- 1. NYTT DMP-STEG (Läs argument) ---
# Fångar upp t.ex "1" och "move2" från terminalen. Har fallbacks ifall de saknas.
PATIENT=${1:-1}
MOVE=${2:-move1}

# Skapar dynamiska sökvägar baserat på inmatningen
GA_PROFILE="$SCRIPT_DIR/json_files/ga_profiles/patient_${PATIENT}_profile.json"
TRAINING_FILE="$SCRIPT_DIR/json_files/patient_${PATIENT}_${MOVE}_fast_set2.json"
DMP_OUTPUT="$SCRIPT_DIR/json_files/patient_${PATIENT}_${MOVE}_dmp_recreation.json"

echo "[DMP] Skapar optimal rörelse från $TRAINING_FILE och skalar med GA-data..."
# Kör python-skriptet vi skapade tidigare
python3 "$SCRIPT_DIR/dmp_recreation.py" \
    --ga_profile "$GA_PROFILE" \
    --training_file "$TRAINING_FILE" \
    --output "$DMP_OUTPUT"

echo "[DMP] Klar! Ny fil sparad: $DMP_OUTPUT"
# ---------------------------------------

# --- 2. STARTA KÖN (Med den nya filen) ---
# Istället för att skicka "$@" (som var 1 move2 med_set2) skickar vi våra egna parametrar
# där vi byter ut sista ordet mot "dmp_recreation".
# Då letar live_replay_queue.py automatiskt efter "patient_1_move2_dmp_recreation.json".
echo "[START] Skickar DMP-profilen till simuleringen..."
python3 "$SCRIPT_DIR/live_replay_queue.py" \
  --simulate \
  --simulation-script "$SCRIPT_DIR/send_command_plan_to_dva513_sim.py" \
  "$PATIENT" "$MOVE" "dmp_recreation"
