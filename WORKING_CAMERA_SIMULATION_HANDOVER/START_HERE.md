# START HERE - LIMB2 Camera, GA Replay, and HT25 Simulation

This folder is the cleaned handover package for the current working LIMB2
camera + replay + simulation pipeline.

It contains our project files, trained subject data, GA profiles, MediaPipe task
models, replay code, latency tools, and the HT25 PyBullet simulation files that
we use for testing.

It does not include heavy external dependencies such as MediaPipe source,
Bazel, Homebrew packages, Python virtual environments, DepthAI builds, or
system libraries. Those must be installed separately on the machine that runs
the project.

## The Short Version

The system does this:

1. The C++ camera program sees the subject's arm/hand.
2. It identifies the subject and the movement.
3. It writes a small live-selection JSON file.
4. The Python queue waits until the selection is stable.
5. `replay_profile.py` builds a subject-specific robot trajectory from GA +
   training JSON.
6. The trajectory is saved as a command-plan JSON.
7. The command plan can be sent to HT25 PyBullet simulation, reviewed as
   dry-run output, or later adapted for real CAN.

## What We Take In

The pipeline uses these input types:

- Camera RGB frames: live video from the OAK/DepthAI camera.
- Depth frames: depth image used to estimate 3D arm/hand positions.
- MediaPipe pose model: `Camera_testing/pose_landmarker_full.task` or lite.
- MediaPipe hand model: `Camera_testing/hand_landmarker.task`.
- Training JSON files: `Camera_testing/json_files/subject_*_move*_*.json`.
- GA profiles: `Camera_testing/json_files/ga_profiles/subject_*_profile.json`.
- User menu choice: Training mode or Live Tracking mode.
- Optional live subject lock: `--subject-id N`, useful when auto-identification
  is uncertain.

## What We Produce

The system writes these runtime files:

- `Camera_testing/json_files/robot_bridge/latest_limb_selection.json`
  contains the latest stable camera-selected subject/movement.
- `Camera_testing/json_files/robot_command_tests/latest_live_queue_commands.json`
  contains the generated robot joint command plan.
- `Camera_testing/json_files/latency_logs/live_latency.csv`
  contains timing measurements for report latency analysis.
- Training mode writes new `subject_<id>_move...json` files into
  `Camera_testing/json_files`.

Runtime JSON/CSV files are ignored by `.gitignore` because they are generated
while testing.

## Main Files

- `Camera_testing/limb_vision_test.cpp`
  C++ camera program. Handles Training/Live menu, MediaPipe pose/hand tracking,
  subject recognition, movement recognition, training JSON export, and live
  bridge JSON output.

- `Camera_testing/run_camera_mac.sh`
  Helper script for building/running the C++ camera app inside a MediaPipe
  checkout. Requires external MediaPipe/Bazel/DepthAI setup.

- `Camera_testing/run_live_ga_queue.sh`
  Main live demo script. Starts the camera, watches the live bridge JSON, queues
  stable movement selections, generates replay trajectories, and sends them to
  HT25 simulation by default.

- `Camera_testing/live_replay_queue.py`
  Python bridge. It watches `latest_limb_selection.json`, prevents repeated
  spam, waits for stable selections, calls `replay_profile.py`, optionally opens
  simulation, and logs latency.

- `replay_profile.py`
  Trajectory generator. It loads the chosen subject's GA profile and training
  JSON files, then creates robot-joint trajectories for the selected movement.
  The current stable mode is `guided_training`: training files define the
  motion shape, and GA adjusts subject-specific amplitude/style.

- `Camera_testing/send_command_plan_to_ht25_sim.py`
  UDP sender. It reads the generated command-plan JSON and sends joint commands
  to the HT25 PyBullet simulation.

- `Camera_testing/run_subject_move_simulation.sh`
  Offline simulation helper. Use it when you want to test one subject and one
  movement without the camera.

- `Camera_testing/summarize_latency.py`
  Reads `live_latency.csv` and prints latency summaries for the report.

- `HT25_simulation/simulation.py`
  PyBullet simulation receiver. It listens for UDP commands and moves the robot
  arm visually.

- `HT25_simulation/arm/`
  URDF/STL robot arm assets used by the simulation.

- `HT25_simulation/arm_kinamatics.py`
  Helper logic used by the simulation.

- `Camera_testing/json_files/ga_profiles/`
  Subject GA profiles. These make movement replay subject-specific.

- `Camera_testing/json_files/subject_*.json`
  Training recordings. These are the actual captured movements and are the main
  source for movement timing/shape.

## Movement Meanings

The current movement mapping is:

- `move1`: arm/hand moves toward the biceps, with the hand naturally open.
- `move2`: wrist/forearm rotation movement.
- `move3`: finger closing / hand closing movement.

If new training files or GA files are generated with another definition, update
this section and keep the same meaning consistently in camera, GA, and replay.

## How To Run: Offline Simulation

Use this when you do not have the camera connected.

From the handover folder:

```bash
cd /path/to/WORKING_CAMERA_SIMULATION_HANDOVER
./Camera_testing/run_subject_move_simulation.sh 5 move3
```

Run a different subject or movement:

```bash
./Camera_testing/run_subject_move_simulation.sh 3 move1
./Camera_testing/run_subject_move_simulation.sh 2 move2
```

Use 20 fps by default. Override with:

```bash
FPS=30 ./Camera_testing/run_subject_move_simulation.sh 5 move3
```

Show detailed terminal output:

```bash
VERBOSE=1 ./Camera_testing/run_subject_move_simulation.sh 5 move3
```

## How To Run: Live Camera + Simulation

This requires the external camera build dependencies described below.

From inside a MediaPipe checkout where this repo is placed as
`<mediapipe-root>/LIMB2-DVA513`:

```bash
cd <mediapipe-root>/LIMB2-DVA513
./Camera_testing/run_live_ga_queue.sh
```

To lock the subject and only detect movement:

```bash
./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

To use auto subject recognition:

```bash
./Camera_testing/run_live_ga_queue.sh --subject-id 0
```

To show detailed queue/replay output:

```bash
VERBOSE=1 ./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

## How To Run: Camera Only

The camera program keeps its own menu:

```text
1. Training Phase
2. Live Tracking
```

Run it with:

```bash
cd <mediapipe-root>/LIMB2-DVA513
./Camera_testing/run_camera_mac.sh
```

Use Training mode to record new subject JSON files. Use Live mode to identify
subject/movement and write `latest_limb_selection.json`.

## External Dependencies Not Included

These are required on the computer that runs the full camera system, but should
not be committed to GitHub:

- MediaPipe source checkout.
- Bazel/Bazelisk.
- Xcode command line tools on macOS.
- OpenCV / MediaPipe dependencies.
- DepthAI/OAK runtime and `libdepthai-core.dylib`.
- Python packages for simulation, especially `pybullet` and `pygame`.
- Python virtual environments such as `.venv` or `.mamba`.

For simulation-only testing, the minimum is usually:

```bash
cd /path/to/WORKING_CAMERA_SIMULATION_HANDOVER/HT25_simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run:

```bash
cd /path/to/WORKING_CAMERA_SIMULATION_HANDOVER
./Camera_testing/run_subject_move_simulation.sh 5 move3
```

For the C++ camera, the repo must be placed inside a MediaPipe checkout:

```text
<mediapipe-root>/
  mediapipe/
  WORKSPACE
  LIMB2-DVA513/
```

If DepthAI is built somewhere else, set:

```bash
DEPTHAI_LIB_DIR=/path/to/depthai/build ./Camera_testing/run_camera_mac.sh
```

If the repo is not one folder below the MediaPipe root, set:

```bash
MEDIAPIPE_ROOT=/path/to/mediapipe ./Camera_testing/run_camera_mac.sh
```

## How GA Is Used

GA does not reconstruct every camera frame directly. Instead:

1. Training JSON files give the recorded movement shape and timing.
2. GA profile values give subject-specific amplitude/style guidance.
3. `replay_profile.py` validates GA against training data.
4. The final command plan is a guided trajectory, not a hardcoded animation.

This makes the replay more personal than a generic movement, while avoiding
blindly trusting GA values that are inconsistent with the recordings.

## Why Quiet Mode Exists

The live path is quiet by default because printing large tables can slow down
testing and clutter latency measurements. The system still writes all important
JSON and CSV files.

Use `VERBOSE=1` when debugging.

## Latency Workflow

Run live or simulation. Then summarize:

```bash
python3 Camera_testing/summarize_latency.py
```

Important columns:

- `camera_processing_ms`: time used by the C++ vision frame.
- `camera_to_queue_ms`: time from camera JSON write to Python seeing it.
- `queue_wait_to_replay_ms`: intentional stability delay.
- `replay_build_ms`: time to create command plan.
- `sim_send_ms`: time to send commands to PyBullet.
- `total_camera_to_sim_end_ms`: full camera-to-simulation-send time.

## Safe Real Robot Rule

The default path is dry-run/simulation. Do not send to physical CAN unless:

- the generated command JSON has been checked,
- the hardware team confirms CAN setup,
- joint limits are verified,
- and the explicit real-send safety flags are used.

The robot output should be treated as a separate final step after simulation is
trusted.

