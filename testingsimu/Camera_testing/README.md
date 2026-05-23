## Current Clean Workflow

Use `START_HERE.md` first. This README still contains older setup notes and
some archived DMP/simulation commands that are not part of the current main
camera/live queue flow.

## Expected Folder Layout

This project is meant to live inside a local MediaPipe checkout:

```text
~/mediapipe/
  mediapipe/
  WORKSPACE
  LIMB2-DVA513/
    Camera_testing/
      limb_vision_test.cpp
      BUILD
      pose_landmarker_lite.task
      pose_landmarker_full.task
      hand_landmarker.task
      json_files/
```

The Bazel target depends on MediaPipe targets such as `//mediapipe/tasks/...`, so building from a standalone folder will not work. Clone it into the MediaPipe root.

## 1. Install System Tools

macOS setup:

```bash
xcode-select --install
brew install bazelisk cmake opencv git
```

DepthAI is also required. Each developer should install/build it locally; do not commit DepthAI itself to this repo.

One working approach is to build DepthAI Core from source and remember the build folder path:

```bash
git clone https://github.com/luxonis/depthai-core.git ~/depthai-core
cd ~/depthai-core
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If your DepthAI library ends up somewhere else, use that path in the build command below.

## 2. Clone MediaPipe And This Project

```bash
git clone https://github.com/google-ai-edge/mediapipe.git ~/mediapipe
cd ~/mediapipe
git checkout v0.10.35
git clone https://github.com/isabellam2004/LIMB2-DVA513.git
```

If you already have `~/mediapipe`, clone only this repo into that folder:

```bash
cd ~/mediapipe
git clone https://github.com/isabellam2004/LIMB2-DVA513.git
```

## 3. Build

Set the path to your local DepthAI build:

```bash
export DEPTHAI_LIB_DIR="$HOME/depthai-core/build"
```

Build from the MediaPipe root:

```bash
cd ~/mediapipe
bazel build \
  --enable_bzlmod=false \
  --enable_workspace=true \
  --config=darwin_arm64 \
  --define MEDIAPIPE_DISABLE_GPU=1 \
  -c opt \
  --linkopt=-L"$DEPTHAI_LIB_DIR" \
  --linkopt=-Wl,-rpath,"$DEPTHAI_LIB_DIR" \
  --linkopt=-Wl,-rpath,"$DEPTHAI_LIB_DIR/_deps/dynamic_calibration-src/lib" \
  --linkopt=-Wl,-rpath,"$DEPTHAI_LIB_DIR/vcpkg_installed/arm64-osx/lib" \
  //LIMB2-DVA513/Camera_testing:limb_vision_test
```

If Bazel cannot find `depthai/depthai.hpp`, add the include path:

```bash
--cxxopt=-I"$HOME/depthai-core/include"
```

Do not run `bazel clean` unless you really need to. It can make the next build take a long time.

## 4. Run

Run from the MediaPipe root so model and JSON paths resolve correctly:

```bash
cd ~/mediapipe
./bazel-bin/LIMB2-DVA513/Camera_testing/limb_vision_test
```

Menu options:

- `1` - Training mode. Records movement JSON files into `Camera_testing/json_files`.
- `2` - Live mode. Loads patient JSON files from `Camera_testing/json_files`, identifies the patient, and checks GA movement profiles.

Press `q` in the OpenCV window to exit.

## 5. DMP / IK Test Output

The camera app identifies the patient and movement. The GA profile replay is kept in a separate script so the robot command path can be tested safely before CAN is enabled.

In Live mode, the camera continuously writes its latest safe bridge decision here:

```text
Camera_testing/json_files/robot_bridge/latest_limb_selection.json
```

That file contains patient ID, movement name, GA profile path, score, and `safe_to_send_directly: false`.

Safe dry-run from the repo root:

```bash
cd ~/mediapipe/LIMB2-DVA513
./Camera_testing/run_dmp_dry_run.sh 1 move1
```

This reads:

```text
Camera_testing/json_files/ga_profiles/patient_1_profile.json
```

and writes a review file with every generated CAN angle:

```text
Camera_testing/json_files/robot_command_tests/patient_1_move1_dmp_commands.json
```

Try the other movements:

```bash
./Camera_testing/run_dmp_dry_run.sh 1 move2
./Camera_testing/run_dmp_dry_run.sh 1 move3
```

After the camera has detected a patient/movement in Live mode, replay the latest camera-selected movement as a dry-run:

```bash
./Camera_testing/run_selected_dmp_dry_run.sh
```

To send the exact same DMP command plan into the LIMB-HT25 PyBullet simulation instead of real CAN:

```bash
./Camera_testing/run_selected_dmp_simulation.sh
```

This does not modify the original LIMB-HT25 simulation files. It uses the added bridge file:

```text
/Users/sarazrno/LIMB-HT25/LIMB Simulation/simulation_from_limb2_commands.py
```

The simulation keeps the shoulder slightly abducted/outward at startup for safety, matching the real LIMB setup instead of forcing the arm back to zero.

Useful tuning knobs:

```bash
FPS=8 DURATION=12 ./Camera_testing/run_dmp_dry_run.sh 1 move1
./Camera_testing/run_dmp_dry_run.sh 1 move3 --trajectory-generator smoothstep
./Camera_testing/run_dmp_dry_run.sh 1 move3 --joints sh_flex,el_flex
```

Real CAN sending is intentionally locked behind an environment variable:

```bash
SEND_TO_LIMB=1 ./Camera_testing/run_dmp_real.sh 1 move1
```

Only run real CAN on the LIMB/Jetson setup where `can0` is configured. On macOS, use dry-run and the exported JSON command plan.

## JSON Data

Patient movement recordings are intentionally stored in:

```text
Camera_testing/json_files/
```

GA output profiles should be stored in:

```text
Camera_testing/json_files/ga_profiles/
```

The live application reads from these folders automatically.

If the JSON files contain real patient data, confirm that the group is allowed to share them in GitHub before pushing.

## Useful Git Commands

Check what will be uploaded:

```bash
git status --short
```

Add the intended project files:

```bash
git add .gitignore README.md Camera_testing
git status --short
```

Commit and push:

```bash
git commit -m "Add LIMB camera tracking application"
git push origin main
```

If the repository branch is named `master`, use:

```bash
git push origin master
```

## Troubleshooting

`Library not loaded: @rpath/libdepthai-core.dylib`

The DepthAI runtime library is not on the runtime path. Rebuild with the `--linkopt=-Wl,-rpath,...` lines above and make sure `DEPTHAI_LIB_DIR` points to the folder containing `libdepthai-core.dylib`.

`fatal error: 'mediapipe/...' file not found`

Build from inside `~/mediapipe`, not from inside `LIMB2-DVA513`.

`fatal error: 'depthai/depthai.hpp' file not found`

DepthAI headers are missing from the compiler include path. Install/build DepthAI and pass `--cxxopt=-I/path/to/depthai-core/include`.

Build takes many minutes

Avoid changing Bazel flags between builds and avoid `bazel clean --expunge`. After the first successful build, normal C++ edits should rebuild much faster.
