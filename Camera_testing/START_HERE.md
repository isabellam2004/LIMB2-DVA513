# Camera Testing - Start Here

This is the clean path for the current LIMB camera + GA replay setup.

## Run Camera Only

From the MediaPipe root:

```bash
cd /Users/sarazrno/mediapipe
bazel build --enable_bzlmod=false --enable_workspace=true --config=darwin_arm64 --define MEDIAPIPE_DISABLE_GPU=1 -c opt //LIMB2-DVA513/Camera_testing:limb_vision_test
./bazel-bin/LIMB2-DVA513/Camera_testing/limb_vision_test
```

## Run Live Camera + Queued Dry-Run Replay

From the LIMB2 project root:

```bash
cd /Users/sarazrno/mediapipe/LIMB2-DVA513
./Camera_testing/run_live_ga_queue.sh
```

For a demo where you already know the subject, lock the subject ID:

```bash
./Camera_testing/run_live_ga_queue.sh --subject-id 3
```

Use subject lock for the safest demo. Auto-identification is now conservative:
the camera must see enough hand data, the best subject must be clearly better
than every other subject, and the movement must also be stable before anything
is written to the replay queue. If the evidence is not clear, it keeps scanning
instead of guessing.

This is dry-run by default. It writes the exact robot command plan here:

```text
Camera_testing/json_files/robot_command_tests/latest_live_queue_commands.json
```

The live queue uses `--trajectory-source hybrid` and
`--trajectory-generator minjerk` by default. That means the selected subject's
GA profile personalizes joint range and peak timing, while that subject's
training files provide the real movement shape. Safe waypoints are only a
fallback if a training curve is missing. The interpolation model is a
minimum-jerk trajectory, which is a real motor-control model and is suitable to
describe in the report. The queue also uses a low command FPS by default so the
robot gets time to move between commands.

## After Re-Running GA

The GA profile only stores optimized summary values. To make replay follow the
real training movement sequence, rebuild the embedded trajectory templates:

```bash
python3 Camera_testing/build_ga_trajectory_templates.py Camera_testing/json_files/ga_profiles/patient_*_profile.json --in-place
```

## Check If GA Reconstructs Training Motion

```bash
python3 Camera_testing/analyze_ga_reconstruction.py Camera_testing/json_files/ga_profiles/patient_3_profile.json
```

If it prints `BAD SHAPE`, the GA summary curve does not match the real training
sequence for that joint. Replay still uses embedded training templates in
`hybrid` mode, but this tells you whether the GA itself is faithful.

## Active Files

- `limb_vision_test.cpp`: camera app, training mode, live recognition, bridge JSON export.
- `run_camera_mac.sh`: starts the compiled camera binary from the right folder.
- `run_live_ga_queue.sh`: starts camera live mode and queues selected movements for replay.
- `live_replay_queue.py`: bridge between camera selection JSON and replay.
- `../replay_profile.py`: converts patient GA profile + safe waypoint movement primitives into robot command angles.
- `build_ga_trajectory_templates.py`: embeds averaged training trajectories into GA profiles.
- `analyze_ga_reconstruction.py`: diagnostic for GA-vs-training motion quality.
- `json_files/`: patient training data, GA profiles, bridge JSON, and command test outputs.

## Archived Files

Old DMP/simulation/manual wrapper scripts are in:

```text
Camera_testing/archive_unused/
```

They are not deleted, just moved out of the main path.
