# LIMB2 Working Camera + Simulation Handover

This folder contains the files that are currently used for the working camera,
GA-guided replay, latency logging, and HT25 PyBullet simulation bridge.

Start with:

```text
START_HERE.md
```

That file explains exactly what the system takes in, what each file does, what
gets generated, and how to run camera, simulation, replay, and latency tests.

This folder includes our project files and data. It intentionally does not
include heavy external dependencies like MediaPipe source, Bazel, DepthAI
builds, Homebrew packages, or Python virtual environments.

## Quick Start

Run one subject/movement in simulation:

```bash
cd /path/to/WORKING_CAMERA_SIMULATION_HANDOVER
./Camera_testing/run_subject_move_simulation.sh 5 move3
```

Run the live camera + queue + simulation path:

```bash
cd <mediapipe-root>/LIMB2-DVA513
./Camera_testing/run_live_ga_queue.sh
```

Lock live mode to one subject so it only detects movement:

```bash
cd <mediapipe-root>/LIMB2-DVA513
./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

The simulation/replay path now uses 20 fps by default. Override it with:

```bash
FPS=30 ./Camera_testing/run_subject_move_simulation.sh 5 move3
```

The live/replay scripts run in quiet mode by default so movement detection does
not spam the terminal or waste time printing long frame tables. For debugging,
turn the detailed output back on with:

```bash
VERBOSE=1 ./Camera_testing/run_live_ga_queue.sh --subject-id 3
VERBOSE=1 ./Camera_testing/run_subject_move_simulation.sh 5 move3
```

## Folder Contents

- `Camera_testing/limb_vision_test.cpp`: C++ camera program. It tracks the arm and hand, identifies subject/movement, records training JSON, and writes the live bridge JSON.
- `Camera_testing/live_replay_queue.py`: Python bridge. It watches the camera JSON, queues stable selections, calls replay, and optionally sends to simulation.
- `replay_profile.py`: Builds joint trajectories from GA profile + subject training files.
- `Camera_testing/send_command_plan_to_ht25_sim.py`: Sends the generated command plan to HT25 PyBullet over UDP.
- `HT25_simulation/simulation.py`: PyBullet simulation receiver.
- `Camera_testing/json_files/ga_profiles`: GA profiles for the subjects.
- `Camera_testing/json_files/subject_*.json`: training recordings used to reconstruct movement shape.
- `Camera_testing/summarize_latency.py`: small helper for latency CSV summaries.

## How The Pipeline Works

1. The C++ camera tracks pose and hand landmarks with MediaPipe.
2. In training mode, it writes subject movement JSON files.
3. In live mode, it chooses subject + movement and writes:

```text
Camera_testing/json_files/robot_bridge/latest_limb_selection.json
```

4. `live_replay_queue.py` waits until the same selection is stable.
5. `replay_profile.py` loads:

- the selected subject GA profile
- the selected subject's training JSON files
- the requested movement

6. It generates a command plan JSON:

```text
Camera_testing/json_files/robot_command_tests/latest_live_queue_commands.json
```

7. The command plan can be reviewed, sent to PyBullet simulation, or later sent to real CAN.

## How GA Is Used

The current stable mode is `guided_training`.

Training files are the main source of the movement order and shape. GA gives a
subject-specific amplitude/style adjustment. This keeps the movement close to
what the subject actually did while still making it person-specific.

Current GA blend:

- good GA fitness: 36 percent GA amplitude
- medium GA fitness: 32 percent GA amplitude
- fallback: 22 percent GA amplitude

So the replay is not generic, but it is also not a full 3D inverse-kinematics
reconstruction. It is a robot-joint approximation based on:

- shoulder flexion/abduction
- elbow flexion
- wrist/forearm rotation
- finger curl when finger motion is the main movement

## Latency Logging

The camera now writes timing fields into the live bridge JSON:

- `camera_written_epoch_ms`
- `camera_processing_ms`

The Python queue logs end-to-end timing to:

```text
Camera_testing/json_files/latency_logs/live_latency.csv
```

Summarize it with:

```bash
cd <mediapipe-root>/LIMB2-DVA513
python3 Camera_testing/summarize_latency.py
```

Useful columns:

- `camera_processing_ms`: C++ frame processing time for the selected frame.
- `camera_to_queue_ms`: time from camera JSON write to Python queue seeing it.
- `queue_wait_to_replay_ms`: stability queue delay before replay.
- `replay_build_ms`: time to generate the command plan.
- `sim_send_ms`: time to send the command plan to PyBullet.
- `total_camera_to_sim_end_ms`: full camera-selection to simulation-send path.

## Why C++ Camera Helps Compared With Python

The camera loop is the high-frequency part of the system. C++ is useful there
because it avoids Python interpreter overhead in the frame-processing path and
keeps MediaPipe/OpenCV processing closer to native performance.

Python is still useful for slower orchestration:

- watching JSON
- queuing stable movements
- replay generation
- dry-run and simulation tooling
- latency logging

This split is intentional: C++ handles real-time vision; Python handles
experiment control and safe replay.

## Real Robot Safety

The normal scripts are dry-run/simulation-first. Real CAN should only be used
with explicit safety flags and after reviewing the generated command JSON.

Do not send directly to the physical LIMB unless the hardware team confirms
the CAN setup and the command ranges.

## Build Note

If Bazel fails with an Apple/ObjC toolchain error, that is a local toolchain
setup issue, not necessarily a C++ source error. The camera target depends on
MediaPipe/TensorFlow packages that may require Apple toolchain configuration on
macOS.
