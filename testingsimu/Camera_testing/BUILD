cc_binary(
    name = "limb_vision_test",
    srcs = ["limb_vision_test.cpp"] + glob(["nop/**/*.h"]),
    linkstatic = True,
    copts = [
        "-ILIMB2-DVA513/Camera_testing",
        "-ICamera_testing",
        "-std=c++20",
        "-DDEPTHAI_HAVE_OPENCV_SUPPORT",
    ],
    includes = ["."],
    linkopts = [
        "-ldepthai-core",
        "-Wl,-exported_symbol,_main",
    ],
    deps = [
        "//mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker",
        "//mediapipe/tasks/cc/vision/pose_landmarker:pose_landmarker",
        "//mediapipe/framework/formats:image",
        "//mediapipe/framework/formats:image_frame",
        "//mediapipe/framework/port:opencv_highgui",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/framework/port:opencv_video",
    ],
)

alias(
    name = "limb_app",
    actual = ":limb_vision_test",
)
