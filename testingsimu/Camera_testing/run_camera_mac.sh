#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIA_PIPE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEPTHAI_LIB_DIR="${DEPTHAI_LIB_DIR:-/Users/sarazrno/depthai_fast/build}"

if [[ ! -d "$MEDIA_PIPE_ROOT/mediapipe" || ! -f "$MEDIA_PIPE_ROOT/WORKSPACE" ]]; then
  echo "[ERROR] This script must run from a copy inside the MediaPipe root." >&2
  echo "Expected: /Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing" >&2
  exit 1
fi

if [[ ! -f "$DEPTHAI_LIB_DIR/libdepthai-core.dylib" ]]; then
  echo "[ERROR] Missing libdepthai-core.dylib in: $DEPTHAI_LIB_DIR" >&2
  echo "Set another path with: DEPTHAI_LIB_DIR=/path/to/depthai/build $0" >&2
  exit 1
fi

cd "$MEDIA_PIPE_ROOT"

if [[ "${FORCE_REBUILD:-0}" == "1" || ! -x "./bazel-bin/LIMB2-DVA513/Camera_testing/limb_vision_test" ]]; then
  echo "[BUILD] Building camera binary. Set FORCE_REBUILD=0 after this to skip rebuilds."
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
else
  echo "[RUN] Using existing camera binary. Set FORCE_REBUILD=1 to rebuild."
fi

./bazel-bin/LIMB2-DVA513/Camera_testing/limb_vision_test
