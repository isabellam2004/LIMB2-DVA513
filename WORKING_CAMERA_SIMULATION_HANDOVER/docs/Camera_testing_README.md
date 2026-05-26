# Camera Testing Notes

Use `../START_HERE.md` as the main guide. This file only summarizes the camera
folder.

## What The Camera Folder Contains

- `limb_vision_test.cpp`: C++ camera program for Training and Live Tracking.
- `BUILD`: Bazel target for compiling the camera program inside MediaPipe.
- `run_camera_mac.sh`: helper script for building/running the camera app.
- `run_live_ga_queue.sh`: starts the camera and queues live replay to HT25 simulation.
- `run_subject_move_simulation.sh`: tests one subject/movement without camera.
- `live_replay_queue.py`: watches camera JSON, queues stable selections, calls replay.
- `send_command_plan_to_ht25_sim.py`: sends generated commands to HT25 PyBullet.
- `summarize_latency.py`: summarizes latency CSV output.
- `pose_landmarker_full.task`, `pose_landmarker_lite.task`, `hand_landmarker.task`: MediaPipe task models used by the camera.
- `json_files/ga_profiles`: subject GA profiles.
- `json_files/subject_*.json`: subject training recordings.

## Current Main Commands

Offline simulation, no camera:

```bash
cd /path/to/WORKING_CAMERA_SIMULATION_HANDOVER
./Camera_testing/run_subject_move_simulation.sh 2 move3
```

Live camera + queue + HT25 simulation:

```bash
cd <mediapipe-root>/LIMB2-DVA513
./Camera_testing/run_live_ga_queue.sh
```

Live camera with locked subject:

```bash
./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

Camera only, with Training/Live menu:

```bash
./Camera_testing/run_camera_mac.sh
```

Detailed debug output:

```bash
VERBOSE=1 ./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

## External Build Requirement

The C++ camera app must be built inside a MediaPipe checkout:

```text
<mediapipe-root>/
  mediapipe/
  WORKSPACE
  LIMB2-DVA513/
```

Bazel, MediaPipe, DepthAI, and system libraries are external dependencies and
are not stored in this handover package.

