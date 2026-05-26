#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef LIBNOP_INCLUDE_NOP_UTILITY_COMPILER_H_
#define LIBNOP_INCLUDE_NOP_UTILITY_COMPILER_H_
#define NOP_GCC_VERSION (__GNUC__ * 10000 + __GNUC_MINOR__ * 100 + __GNUC_PATCHLEVEL__)
#ifndef __has_cpp_attribute
#define __has_cpp_attribute(x) 0
#endif
#define NOP_GNU_USED [[gnu::used]]
#if __has_cpp_attribute(clang::fallthrough)
#define NOP_FALLTHROUGH [[clang::fallthrough]]
#elif NOP_GCC_VERSION >= 70000
#define NOP_FALLTHROUGH [[fallthrough]]
#else
#define NOP_FALLTHROUGH
#endif
#define NOP_TEMPLATE template
#endif

#include "nop/types/variant.h"
#include "depthai/depthai.hpp"
#include <opencv2/opencv.hpp>

#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/vision/core/running_mode.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h"
#include "mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker.h"

using namespace std;
using namespace std::chrono;
using namespace cv;
namespace fs = std::filesystem;

namespace mp = mediapipe;
namespace mp_core = mediapipe::tasks::core;
namespace mp_vision_core = mediapipe::tasks::vision::core;
namespace mp_hand = mediapipe::tasks::vision::hand_landmarker;
namespace mp_pose = mediapipe::tasks::vision::pose_landmarker;
namespace mp_containers = mediapipe::tasks::components::containers;

constexpr float TORSO_OFFSET_MM = 300.0f;
constexpr double TIME_PER_RECORDING = 8.0;
constexpr double RECORDING_PAUSE_SECONDS = 3.0;
constexpr int MIN_RECORDING_FRAMES_TO_SAVE = 5;
constexpr double MAX_RECORDING_EXTRA_SECONDS = 5.0;
constexpr double ARM_MATCH_TOLERANCE = 50.0;

constexpr float MAX_POINT_JUMP_MM = 350.0f;
constexpr float MIN_ARM_SEGMENT_MM = 80.0f;
constexpr float MAX_ARM_SEGMENT_MM = 700.0f;
constexpr float MAX_CONNECTED_Z_DIFF_MM = 600.0f;
constexpr float DEPTH_FOREGROUND_PERCENTILE = 0.25f;
constexpr int DEPTH_SAMPLE_RADIUS = 2;
constexpr double PERSON_MATCH_SCORE_THRESHOLD = 170.0;
constexpr double PERSON_MATCH_AMBIGUITY_MARGIN = 18.0;
constexpr double PERSON_MATCH_REQUIRED_MARGIN = 18.0;
constexpr int LIVE_IDENTIFICATION_MIN_FRAMES = 16;
constexpr int TRAINING_REPEATS_PER_SPEED = 2;
constexpr double GA_MOVEMENT_MATCH_THRESHOLD = 45.0;
constexpr double MOVEMENT_REFERENCE_MATCH_THRESHOLD = 245.0;
constexpr double MOVEMENT_REFERENCE_REQUIRED_MARGIN = 18.0;
constexpr double LIVE_PATIENT_MOVEMENT_MATCH_THRESHOLD = 255.0;
constexpr double LIVE_PATIENT_MOVEMENT_REQUIRED_MARGIN = 78.0;
constexpr double LIVE_PATIENT_SWITCH_MARGIN = 95.0;
constexpr int LIVE_PATIENT_LOCK_FRAMES = 10;
constexpr int LIVE_PATIENT_SWITCH_CONFIRM_FRAMES = 999999;
constexpr double LIVE_MOVEMENT_WINDOW_SECONDS = 2.8;
constexpr int LIVE_MOVEMENT_MIN_SAMPLES = 15;
constexpr int LIVE_MOVEMENT_SWITCH_CONFIRM_FRAMES = 4;
constexpr double LIVE_MOVEMENT_MIN_HOLD_SECONDS = 1.10;
constexpr double LIVE_MOVEMENT_LOST_HOLD_SECONDS = 1.00;
constexpr double TRACK_HOLD_SECONDS = 1.40;

constexpr bool TRACK_LEFT_ARM = true;
constexpr int POSE_LEFT_SHOULDER = 11;
constexpr int POSE_LEFT_ELBOW = 13;
constexpr int POSE_LEFT_WRIST = 15;
constexpr int POSE_RIGHT_SHOULDER = 12;
constexpr int POSE_RIGHT_ELBOW = 14;
constexpr int POSE_RIGHT_WRIST = 16;

constexpr float POSE_MIN_VISIBILITY = 0.22f;
constexpr float KALMAN_PROCESS_NOISE = 4e-2f;
constexpr float KALMAN_MEASUREMENT_NOISE = 2.5e-2f;
constexpr float KALMAN_MAX_SNAP_PIXELS = 75.0f;
constexpr bool ENABLE_HAND_TRACKING = true;
constexpr float MAX_HAND_WRIST_PIXEL_DISTANCE = 180.0f;
constexpr float MAX_HAND_SELECTION_PIXEL_DISTANCE = 240.0f;
constexpr float MAX_HAND_POSE_WRIST_3D_DIFF_MM = 260.0f;
constexpr float HAND_WRIST_2D_BLEND = 0.90f;
constexpr float HAND_WRIST_BLEND = 0.75f;
constexpr bool ENHANCE_AI_INPUT_FOR_DARK_CLOTHES = true;

struct Point3D {
    float x;
    float y;
    float z;
};

struct NamedPoint3D {
    string name;
    Point3D point;
};

struct BiometricFrame {
    double timestamp;
    int userId;
    string sessionType;
    double upperArmLength;
    double forearmLength;
    double elbowFlexionAngle;
    double shoulderFlexionAngle;
    double wristVelocity;
    double wristAcceleration;
    double wristJerk;
    vector<NamedPoint3D> armLandmarks3D;
    vector<Point3D> poseLandmarks3D;
    vector<Point3D> handLandmarks3D;
};

struct PatientProfile {
    int patientId;
    double averageUpperArmLength;
    double averageForearmLength;
    double averageArmRatio;
    double averageTotalArmLength;
    double averageShoulderWidth;
    double averageHandSpan;
    double averageHandTipDistance;
    double averageFingerChainLength;
    double averageElbowAngle;
    double averageAbsJerk;
    double averageWristVelocity;
    int sampleCount;
    int shoulderWidthSampleCount;
    int handSampleCount;
};

struct SessionConfig {
    string sessionType;
    string informationMessage;
    bool isValid;
};

struct GAJointRange {
    double startAngle = 0.0;
    double maxAngle = 0.0;
    double smoothness = 0.0;
    bool valid = false;
};

struct GAMovementProfile {
    int patientId = -1;
    string movementName;
    string sourcePath;
    double fitness = 0.0;
    GAJointRange shoulderFlexion;
    GAJointRange elbowFlexion;
};

struct MovementReferenceProfile {
    int patientId = -1;
    string movementName;
    double averageUpperArmLength = 0.0;
    double averageForearmLength = 0.0;
    double averageShoulderFlexion = 0.0;
    double minShoulderFlexion = 0.0;
    double maxShoulderFlexion = 0.0;
    double averageElbowFlexion = 0.0;
    double minElbowFlexion = 0.0;
    double maxElbowFlexion = 0.0;
    double averageWristVelocity = 0.0;
    double averageAbsJerk = 0.0;
    double averageHandSpan = 0.0;
    double minHandSpan = 0.0;
    double maxHandSpan = 0.0;
    double averageHandTipDistance = 0.0;
    double minHandTipDistance = 0.0;
    double maxHandTipDistance = 0.0;
    double averageFingerCurl = 0.0;
    double minFingerCurl = 0.0;
    double maxFingerCurl = 0.0;
    double averageWristTwist = 0.0;
    double minWristTwist = 0.0;
    double maxWristTwist = 0.0;
    double averageWristUpperArmDistance = 0.0;
    double minWristUpperArmDistance = 0.0;
    double maxWristUpperArmDistance = 0.0;
    int sampleCount = 0;
    int handSampleCount = 0;
};

struct LiveMovementSample {
    double timestamp = 0.0;
    double shoulderFlexion = 0.0;
    double elbowFlexion = 0.0;
    double wristVelocity = 0.0;
    double absJerk = 0.0;
    double handSpan = 0.0;
    double handTipDistance = 0.0;
    double fingerCurl = 0.0;
    double wristTwist = 0.0;
    double wristUpperArmDistance = 0.0;
};

struct LiveMovementFeatures {
    double firstElbowFlexion = 0.0;
    double latestShoulderFlexion = 0.0;
    double latestElbowFlexion = 0.0;
    double averageShoulderFlexion = 0.0;
    double minShoulderFlexion = 0.0;
    double maxShoulderFlexion = 0.0;
    double averageElbowFlexion = 0.0;
    double minElbowFlexion = 0.0;
    double maxElbowFlexion = 0.0;
    double averageWristVelocity = 0.0;
    double averageAbsJerk = 0.0;
    double averageHandSpan = 0.0;
    double minHandSpan = 0.0;
    double maxHandSpan = 0.0;
    double averageHandTipDistance = 0.0;
    double minHandTipDistance = 0.0;
    double maxHandTipDistance = 0.0;
    double averageFingerCurl = 0.0;
    double minFingerCurl = 0.0;
    double maxFingerCurl = 0.0;
    double averageWristTwist = 0.0;
    double minWristTwist = 0.0;
    double maxWristTwist = 0.0;
    double firstWristTwist = 0.0;
    double latestWristTwist = 0.0;
    double firstFingerCurl = 0.0;
    double latestFingerCurl = 0.0;
    double averageWristUpperArmDistance = 0.0;
    double minWristUpperArmDistance = 0.0;
    double maxWristUpperArmDistance = 0.0;
    double firstWristUpperArmDistance = 0.0;
    double latestWristUpperArmDistance = 0.0;
    int sampleCount = 0;
    int handSampleCount = 0;
};

struct LiveIdentityMovementMatch {
    int patientId = -1;
    string movementName;
    double score = std::numeric_limits<double>::max();
    double secondBestScore = std::numeric_limits<double>::max();
    double nextDifferentSubjectScore = std::numeric_limits<double>::max();
    double nextSameSubjectMovementScore = std::numeric_limits<double>::max();
    bool valid = false;
};

const vector<pair<int, int>> HAND_CONNECTIONS = {
    {0,1}, {1,2}, {2,3}, {3,4},
    {0,5}, {5,6}, {6,7}, {7,8},
    {5,9}, {9,10}, {10,11}, {11,12},
    {9,13}, {13,14}, {14,15}, {15,16},
    {13,17}, {0,17}, {17,18}, {18,19}, {19,20}
};

const vector<pair<int, int>> ARM_CONNECTIONS = {
    {TRACK_LEFT_ARM ? POSE_LEFT_SHOULDER : POSE_RIGHT_SHOULDER,
    TRACK_LEFT_ARM ? POSE_LEFT_ELBOW : POSE_RIGHT_ELBOW},
    {TRACK_LEFT_ARM ? POSE_LEFT_ELBOW : POSE_RIGHT_ELBOW,
    TRACK_LEFT_ARM ? POSE_LEFT_WRIST : POSE_RIGHT_WRIST}
};

static fs::path cameraTestingDir() {
    const vector<fs::path> candidates = {
        fs::path("LIMB2-DVA513") / "Camera_testing",
        fs::path("Camera_testing"),
        fs::path("Camera_test")
    };

    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::exists(candidate, ec) && fs::is_directory(candidate, ec)) {
            return candidate;
        }
    }

    return fs::path("LIMB2-DVA513") / "Camera_testing";
}

static fs::path jsonDataDir() {
    return cameraTestingDir() / "json_files";
}

static fs::path gaProfileDir() {
    return jsonDataDir() / "ga_profiles";
}

static fs::path robotBridgeDir() {
    return jsonDataDir() / "robot_bridge";
}

static void ensureJsonDataDirs() {
    std::error_code ec;
    fs::create_directories(jsonDataDir(), ec);
    fs::create_directories(gaProfileDir(), ec);
    fs::create_directories(robotBridgeDir(), ec);
    if (ec) {
        cerr << "[WARN] Could not create JSON folders: " << ec.message() << "\n";
    }
}

class KinematicAnalyzer {
public:
    static double calculateDistanceBetweenPoints(Point3D p1, Point3D p2) {
        return sqrt(pow(p2.x - p1.x, 2) + pow(p2.y - p1.y, 2) + pow(p2.z - p1.z, 2));
    }

    static double calculateAngleBetweenThreePoints(Point3D p1, Point3D p2, Point3D p3) {
        Point3D vA = {p1.x - p2.x, p1.y - p2.y, p1.z - p2.z};
        Point3D vB = {p3.x - p2.x, p3.y - p2.y, p3.z - p2.z};

        double dot = (vA.x * vB.x) + (vA.y * vB.y) + (vA.z * vB.z);
        double magA = sqrt(vA.x * vA.x + vA.y * vA.y + vA.z * vA.z);
        double magB = sqrt(vB.x * vB.x + vB.y * vB.y + vB.z * vB.z);

        if (magA == 0 || magB == 0) return 0.0;
        return acos(max(-1.0, min(1.0, dot / (magA * magB)))) * (180.0 / M_PI);
    }
};

class KalmanPoint2D {
public:
    Point2f update(const Point2f& measurement, double dt) {
        if (!initialized) {
            init(measurement);
            return measurement;
        }

        dt = std::clamp(dt, 1.0 / 120.0, 0.20);
        kf.transitionMatrix = (Mat_<float>(4, 4) <<
            1, 0, static_cast<float>(dt), 0,
            0, 1, 0, static_cast<float>(dt),
            0, 0, 1, 0,
            0, 0, 0, 1);

        Mat prediction = kf.predict();
        Point2f predicted(prediction.at<float>(0), prediction.at<float>(1));

        if (norm(predicted - measurement) > KALMAN_MAX_SNAP_PIXELS) {
            init(measurement);
            return measurement;
        }

        Mat meas(2, 1, CV_32F);
        meas.at<float>(0) = measurement.x;
        meas.at<float>(1) = measurement.y;
        Mat corrected = kf.correct(meas);
        lastOutput = Point2f(corrected.at<float>(0), corrected.at<float>(1));
        return lastOutput;
    }

    void reset() {
        initialized = false;
    }

    bool hasEstimate() const {
        return initialized;
    }

    Point2f getLastEstimate() const {
        return lastOutput;
    }

private:
    void init(const Point2f& p) {
        kf.init(4, 2, 0, CV_32F);
        kf.transitionMatrix = (Mat_<float>(4, 4) <<
            1, 0, 1, 0,
            0, 1, 0, 1,
            0, 0, 1, 0,
            0, 0, 0, 1);
        kf.measurementMatrix = Mat::zeros(2, 4, CV_32F);
        kf.measurementMatrix.at<float>(0, 0) = 1.0f;
        kf.measurementMatrix.at<float>(1, 1) = 1.0f;
        setIdentity(kf.processNoiseCov, Scalar::all(KALMAN_PROCESS_NOISE));
        setIdentity(kf.measurementNoiseCov, Scalar::all(KALMAN_MEASUREMENT_NOISE));
        setIdentity(kf.errorCovPost, Scalar::all(1.0f));
        kf.statePost.at<float>(0) = p.x;
        kf.statePost.at<float>(1) = p.y;
        kf.statePost.at<float>(2) = 0.0f;
        kf.statePost.at<float>(3) = 0.0f;
        lastOutput = p;
        initialized = true;
    }

    cv::KalmanFilter kf;
    Point2f lastOutput = Point2f(-1.0f, -1.0f);
    bool initialized = false;
};

static bool isValid3DPoint(const Point3D& point) {
    return point.z > 0.0f;
}

static bool isValidNormalizedPoint(float x, float y) {
    return x >= 0.0f && x <= 1.0f && y >= 0.0f && y <= 1.0f;
}

static Point2f normalizedToPixel(float x, float y, const cv::Size& size) {
    return Point2f(x * static_cast<float>(size.width - 1),
        y * static_cast<float>(size.height - 1));
}

static Point2f clampPixelPoint(const Point2f& point, const cv::Size& size) {
    return Point2f(
        std::clamp(point.x, 0.0f, static_cast<float>(size.width - 1)),
        std::clamp(point.y, 0.0f, static_cast<float>(size.height - 1))
    );
}

static bool landmarkVisible(const mp_containers::NormalizedLandmark& landmark) {
    if (!isValidNormalizedPoint(landmark.x, landmark.y)) return false;
    if (landmark.visibility.has_value() && landmark.visibility.value() < POSE_MIN_VISIBILITY) return false;
    if (landmark.presence.has_value() && landmark.presence.value() < POSE_MIN_VISIBILITY) return false;
    return true;
}

static bool isPlausibleArmGeometry(const Point3D& shoulder, const Point3D& elbow, const Point3D& wrist) {
    if (!isValid3DPoint(shoulder) || !isValid3DPoint(elbow) || !isValid3DPoint(wrist)) {
        return false;
    }

    double upperArm = KinematicAnalyzer::calculateDistanceBetweenPoints(shoulder, elbow);
    double forearm = KinematicAnalyzer::calculateDistanceBetweenPoints(elbow, wrist);
    double shoulderElbowZDiff = std::abs(shoulder.z - elbow.z);
    double elbowWristZDiff = std::abs(elbow.z - wrist.z);

    return upperArm >= MIN_ARM_SEGMENT_MM &&
        upperArm <= MAX_ARM_SEGMENT_MM &&
        forearm >= MIN_ARM_SEGMENT_MM &&
        forearm <= MAX_ARM_SEGMENT_MM &&
        shoulderElbowZDiff <= MAX_CONNECTED_Z_DIFF_MM &&
        elbowWristZDiff <= MAX_CONNECTED_Z_DIFF_MM;
}

static Point3D chooseStableWrist3D(const Point3D& handWrist,
    const Point3D& poseWrist,
    const Point3D& elbow) {
    if (!isValid3DPoint(handWrist)) return poseWrist;
    if (!isValid3DPoint(elbow)) return isValid3DPoint(poseWrist) ? poseWrist : handWrist;
    if (isValid3DPoint(poseWrist)) {
        double handPoseDistance = KinematicAnalyzer::calculateDistanceBetweenPoints(poseWrist, handWrist);
        if (handPoseDistance > MAX_HAND_POSE_WRIST_3D_DIFF_MM) {
            return poseWrist;
        }
    }

    double forearm = KinematicAnalyzer::calculateDistanceBetweenPoints(elbow, handWrist);
    double zDiff = std::abs(elbow.z - handWrist.z);
    bool handWristPlausible =
        forearm >= MIN_ARM_SEGMENT_MM &&
        forearm <= MAX_ARM_SEGMENT_MM &&
        zDiff <= MAX_CONNECTED_Z_DIFF_MM;

    if (handWristPlausible && isValid3DPoint(poseWrist)) {
        return {
            poseWrist.x + (handWrist.x - poseWrist.x) * HAND_WRIST_BLEND,
            poseWrist.y + (handWrist.y - poseWrist.y) * HAND_WRIST_BLEND,
            poseWrist.z + (handWrist.z - poseWrist.z) * HAND_WRIST_BLEND
        };
    }
    if (handWristPlausible) return handWrist;
    return isValid3DPoint(poseWrist) ? poseWrist : handWrist;
}

static void fuseWristToHand(vector<Point2f>& posePixels,
    vector<Point2f>& handPixels,
    int wristId,
    const cv::Size& frameSize,
    KalmanPoint2D& fusedWristKalman,
    double dt) {
    if (posePixels.size() <= static_cast<size_t>(wristId) || handPixels.size() != 21) {
        fusedWristKalman.reset();
        return;
    }
    if (posePixels[wristId].x < 0.0f || handPixels[0].x < 0.0f) {
        fusedWristKalman.reset();
        return;
    }

    double handPosePixelDistance = norm(handPixels[0] - posePixels[wristId]);
    if (handPosePixelDistance > MAX_HAND_WRIST_PIXEL_DISTANCE) {
        fusedWristKalman.reset();
        return;
    }

    Point2f targetWrist = posePixels[wristId] + (handPixels[0] - posePixels[wristId]) * HAND_WRIST_2D_BLEND;
    Point2f fusedWrist = clampPixelPoint(fusedWristKalman.update(targetWrist, dt), frameSize);
    Point2f handShift = fusedWrist - handPixels[0];

    for (auto& point : handPixels) {
        point = clampPixelPoint(point + handShift, frameSize);
    }
    posePixels[wristId] = fusedWrist;
    handPixels[0] = fusedWrist;
}

static Mat enhanceFrameForPoseDetection(const Mat& bgr) {
    if (!ENHANCE_AI_INPUT_FOR_DARK_CLOTHES || bgr.empty()) return bgr;

    Mat lab;
    cvtColor(bgr, lab, COLOR_BGR2Lab);

    vector<Mat> channels;
    split(lab, channels);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(channels[0], channels[0]);

    merge(channels, lab);

    Mat enhanced;
    cvtColor(lab, enhanced, COLOR_Lab2BGR);
    enhanced.convertTo(enhanced, -1, 1.10, 12.0);
    return enhanced;
}

static mp::Image cvMatBgrToMediaPipeImage(const Mat& bgr) {
    Mat rgb;
    cvtColor(bgr, rgb, COLOR_BGR2RGB);
    if (!rgb.isContinuous()) {
        rgb = rgb.clone();
    }

    auto imageFrame = make_shared<mp::ImageFrame>(
        mp::ImageFormat::SRGB,
        rgb.cols,
        rgb.rows,
        mp::ImageFrame::kDefaultAlignmentBoundary
    );
    imageFrame->CopyPixelData(
        mp::ImageFormat::SRGB,
        rgb.cols,
        rgb.rows,
        static_cast<int>(rgb.step),
        rgb.data,
        mp::ImageFrame::kDefaultAlignmentBoundary
    );
    return mp::Image(imageFrame);
}

Point3D get3DPointFromFramePixel(Point2f framePt,
    const cv::Size& frameSize,
    Mat& depthMat,
    const vector<vector<float>>& intrinsics) {
    if (frameSize.width <= 1 || frameSize.height <= 1 || depthMat.empty()) {
        return {0.0f, 0.0f, 0.0f};
    }
    if (intrinsics.size() < 2 || intrinsics[0].size() < 3 || intrinsics[1].size() < 3 ||
        intrinsics[0][0] == 0.0f || intrinsics[1][1] == 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    if (framePt.x < 0.0f || framePt.y < 0.0f ||
        framePt.x >= static_cast<float>(frameSize.width) ||
        framePt.y >= static_cast<float>(frameSize.height)) {
        return {0.0f, 0.0f, 0.0f};
    }

    int dw = depthMat.cols;
    int dh = depthMat.rows;
    int dx = std::clamp(static_cast<int>((framePt.x / static_cast<float>(frameSize.width - 1)) * dw), 0, dw - 1);
    int dy = std::clamp(static_cast<int>((framePt.y / static_cast<float>(frameSize.height - 1)) * dh), 0, dh - 1);

    vector<uint16_t> validDepths;
    constexpr int depthWindowSide = DEPTH_SAMPLE_RADIUS * 2 + 1;
    validDepths.reserve(depthWindowSide * depthWindowSide);

    for (int y = -DEPTH_SAMPLE_RADIUS; y <= DEPTH_SAMPLE_RADIUS; y++) {
        for (int x = -DEPTH_SAMPLE_RADIUS; x <= DEPTH_SAMPLE_RADIUS; x++) {
            int nx = std::clamp(dx + x, 0, dw - 1);
            int ny = std::clamp(dy + y, 0, dh - 1);
            uint16_t zVal = depthMat.at<uint16_t>(ny, nx);
            if (zVal > 0 && zVal < 5000) {
                validDepths.push_back(zVal);
            }
        }
    }

    if (validDepths.empty()) {
        return {0.0f, 0.0f, 0.0f};
    }

    size_t index = static_cast<size_t>((validDepths.size() - 1) * DEPTH_FOREGROUND_PERCENTILE);
    nth_element(validDepths.begin(), validDepths.begin() + index, validDepths.end());
    float zMm = static_cast<float>(validDepths[index]);
    float xMm = (dx - intrinsics[0][2]) * zMm / intrinsics[0][0];
    float yMm = (dy - intrinsics[1][2]) * zMm / intrinsics[1][1];
    return {xMm, yMm, zMm};
}

static vector<Point2f> extractPosePixels(const mp_pose::PoseLandmarkerResult& result,
    const cv::Size& frameSize,
    vector<KalmanPoint2D>& filters,
    double dt) {
    vector<Point2f> points;
    if (result.pose_landmarks.empty()) return points;

    const auto& landmarks = result.pose_landmarks[0].landmarks;
    points.resize(landmarks.size(), Point2f(-1.0f, -1.0f));
    if (filters.size() < landmarks.size()) filters.resize(landmarks.size());

    for (size_t i = 0; i < landmarks.size(); i++) {
        if (!landmarkVisible(landmarks[i])) {
            if (filters[i].hasEstimate()) {
                points[i] = clampPixelPoint(filters[i].getLastEstimate(), frameSize);
            }
            continue;
        }

        Point2f raw = normalizedToPixel(landmarks[i].x, landmarks[i].y, frameSize);
        points[i] = clampPixelPoint(filters[i].update(raw, dt), frameSize);
    }
    return points;
}

static int selectHandClosestToWrist(const mp_hand::HandLandmarkerResult& result,
    const Point2f& wristPx,
    const cv::Size& frameSize) {
    if (result.hand_landmarks.empty()) return -1;

    int best = -1;
    double bestDistance = numeric_limits<double>::max();
    for (size_t i = 0; i < result.hand_landmarks.size(); i++) {
        const auto& landmarks = result.hand_landmarks[i].landmarks;
        if (landmarks.empty() || !isValidNormalizedPoint(landmarks[0].x, landmarks[0].y)) continue;
        Point2f handWrist = normalizedToPixel(landmarks[0].x, landmarks[0].y, frameSize);
        double d = norm(handWrist - wristPx);
        if (d < bestDistance) {
            bestDistance = d;
            best = static_cast<int>(i);
        }
    }
    if (bestDistance > MAX_HAND_SELECTION_PIXEL_DISTANCE) return -1;
    return best;
}

static vector<Point2f> extractHandPixels(const mp_hand::HandLandmarkerResult& result,
    int handIndex,
    const cv::Size& frameSize,
    vector<KalmanPoint2D>& filters,
    double dt) {
    vector<Point2f> points;
    if (handIndex < 0 || handIndex >= static_cast<int>(result.hand_landmarks.size())) return points;

    const auto& landmarks = result.hand_landmarks[handIndex].landmarks;
    points.resize(landmarks.size(), Point2f(-1.0f, -1.0f));
    if (filters.size() < landmarks.size()) filters.resize(landmarks.size());

    for (size_t i = 0; i < landmarks.size(); i++) {
        if (!isValidNormalizedPoint(landmarks[i].x, landmarks[i].y)) {
            filters[i].reset();
            continue;
        }

        Point2f raw = normalizedToPixel(landmarks[i].x, landmarks[i].y, frameSize);
        points[i] = clampPixelPoint(filters[i].update(raw, dt), frameSize);
    }
    return points;
}

static vector<Point3D> pixelsTo3D(const vector<Point2f>& pixels,
    const cv::Size& frameSize,
    Mat& depthMat,
    const vector<vector<float>>& intrinsics) {
    vector<Point3D> points3D;
    points3D.reserve(pixels.size());
    for (const auto& p : pixels) {
        if (p.x < 0.0f || p.y < 0.0f) {
            points3D.push_back({0.0f, 0.0f, 0.0f});
        } else {
            points3D.push_back(get3DPointFromFramePixel(p, frameSize, depthMat, intrinsics));
        }
    }
    return points3D;
}

static void drawArm(Mat& frame, const vector<Point2f>& posePixels) {
    int shoulderId = TRACK_LEFT_ARM ? POSE_LEFT_SHOULDER : POSE_RIGHT_SHOULDER;
    int elbowId = TRACK_LEFT_ARM ? POSE_LEFT_ELBOW : POSE_RIGHT_ELBOW;
    int wristId = TRACK_LEFT_ARM ? POSE_LEFT_WRIST : POSE_RIGHT_WRIST;
    if (posePixels.size() <= static_cast<size_t>(wristId)) return;

    Point2f s = posePixels[shoulderId];
    Point2f e = posePixels[elbowId];
    Point2f w = posePixels[wristId];
    if (s.x < 0 || e.x < 0 || w.x < 0) return;

    line(frame, s, e, Scalar(0, 255, 255), 4, LINE_AA);
    line(frame, e, w, Scalar(0, 255, 255), 4, LINE_AA);
    circle(frame, s, 8, Scalar(0, 0, 255), -1, LINE_AA);
    circle(frame, e, 8, Scalar(0, 255, 0), -1, LINE_AA);
    circle(frame, w, 8, Scalar(255, 0, 0), -1, LINE_AA);
}

static void drawHand(Mat& frame, const vector<Point2f>& handPixels) {
    if (handPixels.size() != 21) return;
    for (auto conn : HAND_CONNECTIONS) {
        const Point2f& a = handPixels[conn.first];
        const Point2f& b = handPixels[conn.second];
        if (a.x >= 0 && b.x >= 0) {
            line(frame, a, b, Scalar(255, 100, 255), 2, LINE_AA);
        }
    }
    for (const auto& p : handPixels) {
        if (p.x >= 0 && p.y >= 0) {
            circle(frame, p, 4, Scalar(255, 0, 255), -1, LINE_AA);
        }
    }
}

static double parseJsonFieldFromText(const string& text, const string& key, double fallback = 0.0);

static void writePoint3DJSON(ofstream& jsonFile, const Point3D& point) {
    jsonFile << "{\"x\": " << point.x
        << ", \"y\": " << point.y
        << ", \"z\": " << point.z
        << ", \"valid\": " << (isValid3DPoint(point) ? "true" : "false") << "}";
}

static double calculateHandSpan(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 17) return 0.0;
    const Point3D& indexMcp = handLandmarks[5];
    const Point3D& pinkyMcp = handLandmarks[17];
    if (!isValid3DPoint(indexMcp) || !isValid3DPoint(pinkyMcp)) return 0.0;
    return KinematicAnalyzer::calculateDistanceBetweenPoints(indexMcp, pinkyMcp);
}

static double calculateHandTipDistance(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 20 || !isValid3DPoint(handLandmarks[0])) return 0.0;
    const int tipIds[] = {4, 8, 12, 16, 20};
    double total = 0.0;
    int count = 0;
    for (int tipId : tipIds) {
        if (isValid3DPoint(handLandmarks[tipId])) {
            total += KinematicAnalyzer::calculateDistanceBetweenPoints(handLandmarks[0], handLandmarks[tipId]);
            count++;
        }
    }
    return count > 0 ? total / count : 0.0;
}

static double calculateFingerChainLength(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 20) return 0.0;

    const array<array<int, 4>, 5> fingerChains = {{
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12},
        {13, 14, 15, 16},
        {17, 18, 19, 20}
    }};

    double totalLength = 0.0;
    int validFingers = 0;
    for (const auto& ids : fingerChains) {
        double fingerLength = 0.0;
        bool validFinger = true;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            const Point3D& a = handLandmarks[ids[i]];
            const Point3D& b = handLandmarks[ids[i + 1]];
            if (!isValid3DPoint(a) || !isValid3DPoint(b)) {
                validFinger = false;
                break;
            }
            fingerLength += KinematicAnalyzer::calculateDistanceBetweenPoints(a, b);
        }

        if (validFinger && fingerLength > 0.0) {
            totalLength += fingerLength;
            validFingers++;
        }
    }

    return validFingers > 0 ? totalLength / validFingers : 0.0;
}

static double calculateFingerCurl(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 20) return 0.0;

    const array<array<int, 4>, 5> fingerChains = {{
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12},
        {13, 14, 15, 16},
        {17, 18, 19, 20}
    }};

    double totalCurl = 0.0;
    int count = 0;
    for (const auto& ids : fingerChains) {
        bool validFinger = true;
        double chainLength = 0.0;
        for (size_t i = 0; i + 1 < ids.size(); i++) {
            const Point3D& a = handLandmarks[ids[i]];
            const Point3D& b = handLandmarks[ids[i + 1]];
            if (!isValid3DPoint(a) || !isValid3DPoint(b)) {
                validFinger = false;
                break;
            }
            chainLength += KinematicAnalyzer::calculateDistanceBetweenPoints(a, b);
        }
        if (!validFinger || chainLength <= 1e-3) continue;

        double directLength = KinematicAnalyzer::calculateDistanceBetweenPoints(
            handLandmarks[ids.front()],
            handLandmarks[ids.back()]
        );
        double extension = std::clamp(directLength / chainLength, 0.0, 1.0);
        totalCurl += std::clamp((1.0 - extension) * 180.0, 0.0, 90.0);
        count++;
    }

    return count > 0 ? totalCurl / count : 0.0;
}

static double calculateWristTwistProxy(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 17) return 0.0;
    const Point3D& indexMcp = handLandmarks[5];
    const Point3D& pinkyMcp = handLandmarks[17];
    if (!isValid3DPoint(indexMcp) || !isValid3DPoint(pinkyMcp)) return 0.0;

    double dx = pinkyMcp.x - indexMcp.x;
    double dy = pinkyMcp.y - indexMcp.y;
    if (std::abs(dx) < 1e-3 && std::abs(dy) < 1e-3) return 0.0;

    double angle = std::atan2(dy, dx) * 180.0 / M_PI;
    while (angle > 90.0) angle -= 180.0;
    while (angle < -90.0) angle += 180.0;
    return std::clamp(angle, -90.0, 90.0);
}

static double stableWristTwistValue(double savedValue, const vector<Point3D>& handLandmarks) {
    // Prefer the landmark-derived signed value so left/right palm rotation is
    // not flattened into only positive numbers from older JSON files.
    double derived = calculateWristTwistProxy(handLandmarks);
    if (std::abs(derived) > 1e-3) return derived;
    if (!std::isfinite(savedValue) || savedValue < -900.0) return 0.0;
    while (savedValue > 90.0) savedValue -= 180.0;
    while (savedValue < -90.0) savedValue += 180.0;
    return std::clamp(savedValue, -90.0, 90.0);
}

static double calculateWristFlexionProxy(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 9) return 0.0;
    const Point3D& wrist = handLandmarks[0];
    const Point3D& middleMcp = handLandmarks[9];
    if (!isValid3DPoint(wrist) || !isValid3DPoint(middleMcp)) return 0.0;

    double dx = middleMcp.x - wrist.x;
    double dy = middleMcp.y - wrist.y;
    double dz = middleMcp.z - wrist.z;
    double flat = std::sqrt(dx * dx + dz * dz);
    if (flat + std::abs(dy) < 1e-3) return 0.0;

    double angle = std::atan2(-dy, flat) * 180.0 / M_PI;
    return std::clamp(angle, -60.0, 60.0);
}

static double calculateWristDeviationProxy(const vector<Point3D>& handLandmarks) {
    if (handLandmarks.size() <= 17) return 0.0;
    const Point3D& wrist = handLandmarks[0];
    const Point3D& indexMcp = handLandmarks[5];
    const Point3D& pinkyMcp = handLandmarks[17];
    if (!isValid3DPoint(wrist) || !isValid3DPoint(indexMcp) || !isValid3DPoint(pinkyMcp)) return 0.0;

    double palmX = (indexMcp.x + pinkyMcp.x) * 0.5;
    double palmZ = (indexMcp.z + pinkyMcp.z) * 0.5;
    double dx = palmX - wrist.x;
    double dz = palmZ - wrist.z;
    if (std::abs(dx) + std::abs(dz) < 1e-3) return 0.0;

    double angle = std::atan2(dx, dz) * 180.0 / M_PI;
    return std::clamp(angle, -60.0, 60.0);
}

static double calculateWristUpperArmDistance(const Point3D& shoulder,
    const Point3D& elbow,
    const Point3D& wrist) {
    if (!isValid3DPoint(shoulder) || !isValid3DPoint(elbow) || !isValid3DPoint(wrist)) {
        return 0.0;
    }

    Point3D upperArmMidpoint{
        (shoulder.x + elbow.x) * 0.5f,
        (shoulder.y + elbow.y) * 0.5f,
        (shoulder.z + elbow.z) * 0.5f
    };
    return KinematicAnalyzer::calculateDistanceBetweenPoints(wrist, upperArmMidpoint);
}

static double calculateWristUpperArmDistance(const vector<NamedPoint3D>& armLandmarks) {
    if (armLandmarks.size() < 3) return 0.0;
    return calculateWristUpperArmDistance(
        armLandmarks[0].point,
        armLandmarks[1].point,
        armLandmarks[2].point
    );
}

static double calculateWristUpperArmDistance(const vector<Point3D>& armPoints) {
    if (armPoints.size() < 3) return 0.0;
    return calculateWristUpperArmDistance(armPoints[0], armPoints[1], armPoints[2]);
}

static vector<Point3D> parsePointArrayFromLine(const string& line, const string& key) {
    vector<Point3D> points;
    size_t keyPos = line.find("\"" + key + "\"");
    if (keyPos == string::npos) return points;
    size_t arrayStart = line.find("[", keyPos);
    size_t arrayEnd = line.find("]", arrayStart);
    if (arrayStart == string::npos || arrayEnd == string::npos || arrayEnd <= arrayStart) return points;

    size_t pos = arrayStart;
    while (pos < arrayEnd) {
        size_t objectStart = line.find("{", pos);
        if (objectStart == string::npos || objectStart >= arrayEnd) break;
        size_t objectEnd = line.find("}", objectStart);
        if (objectEnd == string::npos || objectEnd > arrayEnd) break;

        string objectText = line.substr(objectStart, objectEnd - objectStart + 1);
        Point3D point{
            static_cast<float>(parseJsonFieldFromText(objectText, "x", 0.0)),
            static_cast<float>(parseJsonFieldFromText(objectText, "y", 0.0)),
            static_cast<float>(parseJsonFieldFromText(objectText, "z", 0.0))
        };
        if (objectText.find("\"valid\": false") != string::npos) {
            point = {0.0f, 0.0f, 0.0f};
        }
        points.push_back(point);
        pos = objectEnd + 1;
    }
    return points;
}

static string jsonEscape(const string& value) {
    string escaped;
    escaped.reserve(value.size());
    for (char c : value) {
        if (c == '\\') {
            escaped += "\\\\";
        } else if (c == '"') {
            escaped += "\\\"";
        } else if (c == '\n') {
            escaped += "\\n";
        } else {
            escaped += c;
        }
    }
    return escaped;
}

static long long currentEpochMillis() {
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

static void writeLatestLimbSelectionJSON(int patientId,
    const string& movementName,
    const string& gaFile,
    double score,
    double timestamp,
    double cameraProcessingMs) {
    // This JSON file is the bridge between the C++ camera program and Python.
    // The Python queue reads it and decides which subject/movement to replay.
    ensureJsonDataDirs();
    fs::path filename = robotBridgeDir() / "latest_limb_selection.json";
    ofstream jsonFile(filename);
    if (!jsonFile.is_open()) {
        cerr << "[WARN] Could not write LIMB bridge JSON: " << filename << "\n";
        return;
    }

    jsonFile << "{\n"
        // New naming used in the report and current Python code.
        << "  \"subject_id\": " << patientId << ",\n"
        // Old naming kept so older scripts/data still work.
        << "  \"patient_id\": " << patientId << ",\n"
        << "  \"movement\": \"" << jsonEscape(movementName) << "\",\n"
        << "  \"ga_file\": \"" << jsonEscape(gaFile) << "\",\n"
        << "  \"ga_profile\": \"" << jsonEscape(gaFile) << "\",\n"
        << "  \"movement_name\": \"" << jsonEscape(movementName) << "\",\n"
        // CamelCase aliases are kept for compatibility.
        << "  \"subjectId\": " << patientId << ",\n"
        << "  \"patientId\": " << patientId << ",\n"
        << "  \"score\": " << score << ",\n"
        << "  \"identity_verified\": true,\n"
        << "  \"auto_id_fail_closed\": true,\n"
        << "  \"camera_written_epoch_ms\": " << currentEpochMillis() << ",\n"
        << "  \"camera_processing_ms\": " << cameraProcessingMs << ",\n"
        << "  \"timestamp_s\": " << timestamp << ",\n"
        << "  \"timestamp\": " << timestamp << ",\n"
        << "  \"safe_to_send_directly\": false,\n"
        << "  \"dry_run_command\": \"./LIMB2-DVA513/Camera_testing/run_live_ga_queue.sh --no-camera\",\n"
        << "  \"next_step\": \"Run the dry_run_command first and review robot_command_tests JSON before real CAN.\"\n"
        << "}\n";
}

static void writeLatestLiveStateJSON(int subjectId,
    double timestamp,
    double shoulderFlexion,
    double shoulderAbduction,
    double elbowFlexion,
    double wristVelocity,
    double fingerCurl,
    double wristTwist,
    double wristFlexion,
    double wristDeviation,
    double handSpan,
    double handTipDistance,
    bool handValid) {
    // Lightweight live bridge for direct simulation puppeting. This is separate
    // from latest_limb_selection.json, which is used for GA/movement replay.
    ensureJsonDataDirs();
    fs::path filename = robotBridgeDir() / "latest_live_state.json";
    ofstream jsonFile(filename);
    if (!jsonFile.is_open()) {
        cerr << "[WARN] Could not write live state JSON: " << filename << "\n";
        return;
    }

    jsonFile << "{\n"
        << "  \"subject_id\": " << subjectId << ",\n"
        << "  \"timestamp_s\": " << timestamp << ",\n"
        << "  \"shoulder_flexion\": " << shoulderFlexion << ",\n"
        << "  \"shoulder_abduction\": " << shoulderAbduction << ",\n"
        << "  \"elbow_flexion\": " << elbowFlexion << ",\n"
        << "  \"wrist_velocity\": " << wristVelocity << ",\n"
        << "  \"finger_curl\": " << fingerCurl << ",\n"
        << "  \"wrist_twist\": " << wristTwist << ",\n"
        << "  \"wrist_flexion\": " << wristFlexion << ",\n"
        << "  \"wrist_deviation\": " << wristDeviation << ",\n"
        << "  \"hand_span\": " << handSpan << ",\n"
        << "  \"hand_tip_distance\": " << handTipDistance << ",\n"
        << "  \"hand_valid\": " << (handValid ? "true" : "false") << "\n"
        << "}\n";
}

void saveRecordingToJSON(const vector<BiometricFrame>& data, int patientId, const string& suffix) {
    ensureJsonDataDirs();
    fs::path filename = jsonDataDir() / ("subject_" + to_string(patientId) + "_" + suffix + ".json");
    ofstream jsonFile(filename);
    if (!jsonFile.is_open()) {
        cerr << "[ERROR] Could not write JSON: " << filename << "\n";
        return;
    }

    jsonFile << "[\n";
    for (size_t i = 0; i < data.size(); i++) {
        double handSpan = calculateHandSpan(data[i].handLandmarks3D);
        double handTipDistance = calculateHandTipDistance(data[i].handLandmarks3D);
        double fingerChainLength = calculateFingerChainLength(data[i].handLandmarks3D);
        double fingerCurl = calculateFingerCurl(data[i].handLandmarks3D);
        double wristTwist = calculateWristTwistProxy(data[i].handLandmarks3D);
        double wristFlexion = calculateWristFlexionProxy(data[i].handLandmarks3D);
        double wristDeviation = calculateWristDeviationProxy(data[i].handLandmarks3D);
        double wristUpperArmDistance = calculateWristUpperArmDistance(data[i].armLandmarks3D);
        jsonFile << " {\n"
            << " \"time\": " << data[i].timestamp << ",\n"
            << " \"upper_arm_length\": " << data[i].upperArmLength << ",\n"
            << " \"forearm_length\": " << data[i].forearmLength << ",\n"
            << " \"elbow_flexion\": " << data[i].elbowFlexionAngle << ",\n"
            << " \"shoulder_flexion\": " << data[i].shoulderFlexionAngle << ",\n"
            << " \"wrist_velocity\": " << data[i].wristVelocity << ",\n"
            << " \"wrist_acceleration\": " << data[i].wristAcceleration << ",\n"
            << " \"wrist_jerk\": " << data[i].wristJerk << ",\n"
            << " \"hand_span\": " << handSpan << ",\n"
            << " \"hand_tip_distance\": " << handTipDistance << ",\n"
            << " \"finger_chain_length\": " << fingerChainLength << ",\n"
            << " \"finger_curl\": " << fingerCurl << ",\n"
            << " \"wrist_twist\": " << wristTwist << ",\n"
            << " \"wrist_flexion\": " << wristFlexion << ",\n"
            << " \"wrist_deviation\": " << wristDeviation << ",\n"
            << " \"wrist_upper_arm_distance\": " << wristUpperArmDistance << ",\n";

        jsonFile << " \"arm_landmarks_3d\": [";
        for (size_t j = 0; j < data[i].armLandmarks3D.size(); j++) {
            jsonFile << "{\"name\": \"" << data[i].armLandmarks3D[j].name << "\", \"x\": "
                << data[i].armLandmarks3D[j].point.x << ", \"y\": "
                << data[i].armLandmarks3D[j].point.y << ", \"z\": "
                << data[i].armLandmarks3D[j].point.z << ", \"valid\": "
                << (isValid3DPoint(data[i].armLandmarks3D[j].point) ? "true" : "false") << "}";
            if (j < data[i].armLandmarks3D.size() - 1) jsonFile << ", ";
        }
        jsonFile << "],\n";

        jsonFile << " \"pose_landmarks_3d\": [";
        for (size_t j = 0; j < data[i].poseLandmarks3D.size(); j++) {
            jsonFile << "{\"id\": " << j << ", \"x\": " << data[i].poseLandmarks3D[j].x
                << ", \"y\": " << data[i].poseLandmarks3D[j].y
                << ", \"z\": " << data[i].poseLandmarks3D[j].z
                << ", \"valid\": " << (isValid3DPoint(data[i].poseLandmarks3D[j]) ? "true" : "false") << "}";
            if (j < data[i].poseLandmarks3D.size() - 1) jsonFile << ", ";
        }
        jsonFile << "],\n";

        jsonFile << " \"hand_landmarks_3d\": [";
        for (size_t j = 0; j < data[i].handLandmarks3D.size(); j++) {
            writePoint3DJSON(jsonFile, data[i].handLandmarks3D[j]);
            if (j < data[i].handLandmarks3D.size() - 1) jsonFile << ", ";
        }
        jsonFile << "]\n }";
        jsonFile << (i < data.size() - 1 ? ",\n" : "\n");
    }
    jsonFile << "]\n";
    jsonFile.close();
    if (data.empty()) {
        cout << "[EXPORT] Saved EMPTY recording for troubleshooting: " << fs::absolute(filename) << "\n";
    } else {
        cout << "[EXPORT] Saved: " << fs::absolute(filename) << " (" << data.size() << " frames)\n";
    }
}

double parseJsonField(const string& line, const string& key) {
    size_t pos = line.find("\"" + key + "\":");
    if (pos == string::npos) return -1.0;
    size_t valStart = line.find(":", pos) + 1;
    while (valStart < line.size() && (line[valStart] == ' ' || line[valStart] == '\t')) valStart++;
    try {
        return stod(line.substr(valStart));
    } catch (...) {
        return -1.0;
    }
}

static string readWholeFile(const fs::path& path) {
    ifstream file(path);
    if (!file.is_open()) return "";
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

static double parseJsonFieldFromText(const string& text, const string& key, double fallback) {
    size_t pos = text.find("\"" + key + "\":");
    if (pos == string::npos) return fallback;

    size_t valStart = text.find(":", pos);
    if (valStart == string::npos) return fallback;
    valStart++;
    while (valStart < text.size() && std::isspace(static_cast<unsigned char>(text[valStart]))) valStart++;

    try {
        return stod(text.substr(valStart));
    } catch (...) {
        return fallback;
    }
}

static bool parsePoseLandmarkPointFromLine(const string& line, int landmarkId, Point3D& point) {
    string spacedToken = "\"id\": " + to_string(landmarkId);
    string compactToken = "\"id\":" + to_string(landmarkId);
    size_t idPos = line.find(spacedToken);
    if (idPos == string::npos) idPos = line.find(compactToken);
    if (idPos == string::npos) return false;

    size_t objectStart = line.rfind("{", idPos);
    size_t objectEnd = line.find("}", idPos);
    if (objectStart == string::npos || objectEnd == string::npos || objectEnd <= objectStart) return false;

    string objectText = line.substr(objectStart, objectEnd - objectStart + 1);
    if (objectText.find("\"valid\": false") != string::npos) return false;

    point.x = static_cast<float>(parseJsonFieldFromText(objectText, "x", 0.0));
    point.y = static_cast<float>(parseJsonFieldFromText(objectText, "y", 0.0));
    point.z = static_cast<float>(parseJsonFieldFromText(objectText, "z", 0.0));
    return isValid3DPoint(point);
}

static string extractJsonObjectForKey(const string& text, const string& key) {
    size_t keyPos = text.find("\"" + key + "\"");
    if (keyPos == string::npos) return "";

    size_t open = text.find("{", keyPos);
    if (open == string::npos) return "";

    int depth = 0;
    for (size_t i = open; i < text.size(); i++) {
        if (text[i] == '{') depth++;
        if (text[i] == '}') {
            depth--;
            if (depth == 0) {
                return text.substr(open, i - open + 1);
            }
        }
    }
    return "";
}

static vector<pair<string, string>> extractTopLevelJsonObjects(const string& objectText) {
    vector<pair<string, string>> objects;
    size_t i = objectText.find('{');
    if (i == string::npos) return objects;
    i++;

    while (i < objectText.size()) {
        while (i < objectText.size() && (std::isspace(static_cast<unsigned char>(objectText[i])) || objectText[i] == ',')) i++;
        if (i >= objectText.size() || objectText[i] == '}') break;
        if (objectText[i] != '"') {
            i++;
            continue;
        }

        size_t keyStart = ++i;
        while (i < objectText.size() && objectText[i] != '"') i++;
        if (i >= objectText.size()) break;
        string key = objectText.substr(keyStart, i - keyStart);
        i++;

        while (i < objectText.size() && (std::isspace(static_cast<unsigned char>(objectText[i])) || objectText[i] == ':')) i++;
        if (i >= objectText.size() || objectText[i] != '{') continue;

        size_t valueStart = i;
        int depth = 0;
        bool inString = false;
        bool escaped = false;
        for (; i < objectText.size(); i++) {
            char c = objectText[i];
            if (inString) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    inString = false;
                }
                continue;
            }

            if (c == '"') {
                inString = true;
            } else if (c == '{') {
                depth++;
            } else if (c == '}') {
                depth--;
                if (depth == 0) {
                    objects.push_back({key, objectText.substr(valueStart, i - valueStart + 1)});
                    i++;
                    break;
                }
            }
        }
    }

    return objects;
}

static GAJointRange parseGAJointRange(const string& profileText, const string& jointName) {
    string jointBlock = extractJsonObjectForKey(profileText, jointName);
    if (jointBlock.empty()) return {};

    GAJointRange range;
    range.startAngle = parseJsonFieldFromText(jointBlock, "start_angle");
    range.maxAngle = parseJsonFieldFromText(jointBlock, "max_angle");
    range.smoothness = parseJsonFieldFromText(jointBlock, "smoothness");
    range.valid = true;
    return range;
}

static int idFromSubjectOrPatientFilename(const string& fname) {
    size_t u1 = fname.find('_');
    size_t u2 = fname.find('_', u1 + 1);
    if (u1 == string::npos || u2 == string::npos) return -1;
    try {
        return stoi(fname.substr(u1 + 1, u2 - u1 - 1));
    } catch (...) {
        return -1;
    }
}

static bool isSubjectOrPatientJsonName(const string& fname) {
    return fname.rfind("subject_", 0) == 0 || fname.rfind("patient_", 0) == 0;
}

static string movementNameFromGAFilename(const fs::path& path, int patientId) {
    string stem = path.stem().string();
    const vector<string> prefixes = {
        "subject_" + to_string(patientId) + "_",
        "patient_" + to_string(patientId) + "_"
    };
    for (const auto& prefix : prefixes) {
        if (stem.rfind(prefix, 0) == 0) {
            stem = stem.substr(prefix.size());
            break;
        }
    }

    const vector<string> removable = {"_profile", "profile_", "ga_", "_ga"};
    for (const auto& token : removable) {
        size_t pos = stem.find(token);
        if (pos != string::npos) stem.erase(pos, token.size());
    }

    while (!stem.empty() && (stem.front() == '_' || stem.front() == '-')) stem.erase(stem.begin());
    while (!stem.empty() && (stem.back() == '_' || stem.back() == '-')) stem.pop_back();
    if (stem == "profile") return "general_profile";
    return stem.empty() ? "general_profile" : stem;
}

static vector<fs::path> findGAProfileJsonFiles() {
    vector<fs::path> files;
    const vector<fs::path> searchDirs = {
        jsonDataDir(),
        gaProfileDir()
    };

    for (const auto& dir : searchDirs) {
        std::error_code ec;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) continue;

        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec || !entry.is_regular_file()) continue;
            string fname = entry.path().filename().string();
            if (isSubjectOrPatientJsonName(fname) &&
                fname.find("profile") != string::npos &&
                entry.path().extension() == ".json") {
                files.push_back(entry.path());
            }
        }
    }
    return files;
}

static vector<GAMovementProfile> loadGAMovementProfiles() {
    vector<GAMovementProfile> profiles;

    for (const auto& path : findGAProfileJsonFiles()) {
        string fname = path.filename().string();
        int pId = idFromSubjectOrPatientFilename(fname);
        if (pId <= 0) continue;

        string text = readWholeFile(path);
        if (text.empty()) continue;

        pId = static_cast<int>(parseJsonFieldFromText(text, "subject_id",
            parseJsonFieldFromText(text, "patient_id", pId)));

        auto addProfile = [&](const string& movementName, const string& movementBlock) {
            string profileBlock = extractJsonObjectForKey(movementBlock, "profile");
            if (profileBlock.empty()) profileBlock = movementBlock;

            GAMovementProfile profile;
            profile.patientId = pId;
            profile.movementName = movementName;
            profile.sourcePath = fs::absolute(path).string() + "#" + movementName;
            profile.fitness = parseJsonFieldFromText(movementBlock, "ga_fitness");
            profile.shoulderFlexion = parseGAJointRange(profileBlock, "sh_flex");
            profile.elbowFlexion = parseGAJointRange(profileBlock, "el_flex");

            if (profile.shoulderFlexion.valid || profile.elbowFlexion.valid) {
                profiles.push_back(profile);
            }
        };

        string movementsBlock = extractJsonObjectForKey(text, "movements");
        if (!movementsBlock.empty()) {
            for (const auto& movement : extractTopLevelJsonObjects(movementsBlock)) {
                addProfile(movement.first, movement.second);
            }
        } else {
            addProfile(movementNameFromGAFilename(path, pId), text);
        }
    }

    cout << "[OK] Loaded " << profiles.size() << " GA movement profiles.\n";
    return profiles;
}

static double scoreAngleAgainstGARange(double liveAngle, const GAJointRange& range) {
    if (!range.valid) return 0.0;
    double lo = std::min(range.startAngle, range.maxAngle);
    double hi = std::max(range.startAngle, range.maxAngle);
    double span = std::max(1.0, hi - lo);
    double mid = (lo + hi) * 0.5;
    double centerScore = std::abs(liveAngle - mid) / span * 20.0;

    if (liveAngle < lo) return centerScore + (lo - liveAngle);
    if (liveAngle > hi) return centerScore + (liveAngle - hi);
    return centerScore;
}

static const GAMovementProfile* selectActiveGAProfile(const vector<GAMovementProfile>& profiles,
    int patientId,
    double shoulderFlexion,
    double elbowFlexion,
    double* bestScoreOut = nullptr) {
    const GAMovementProfile* best = nullptr;
    double bestScore = std::numeric_limits<double>::max();

    for (const auto& profile : profiles) {
        if (profile.patientId != patientId) continue;

        double score =
            scoreAngleAgainstGARange(shoulderFlexion, profile.shoulderFlexion) +
            scoreAngleAgainstGARange(elbowFlexion, profile.elbowFlexion);

        if (score < bestScore) {
            bestScore = score;
            best = &profile;
        }
    }

    if (bestScoreOut) *bestScoreOut = bestScore;
    if (best && bestScore <= GA_MOVEMENT_MATCH_THRESHOLD) return best;
    return nullptr;
}

static vector<fs::path> findPatientJsonFiles() {
    vector<fs::path> files;
    const vector<fs::path> searchDirs = {jsonDataDir()};

    for (const auto& dir : searchDirs) {
        std::error_code ec;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) continue;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file()) continue;
            string fname = entry.path().filename().string();
            if (fname.find("_partial") != string::npos) continue;
            if (isSubjectOrPatientJsonName(fname) && entry.path().extension() == ".json") {
                files.push_back(entry.path());
            }
        }
    }
    return files;
}

static string baseMovementNameFromFilename(const string& filename) {
    size_t movePos = filename.find("_move");
    if (movePos == string::npos) return "";
    size_t start = movePos + 1;
    size_t end = filename.find('_', start);
    if (end == string::npos) end = filename.find('.', start);
    if (end == string::npos || end <= start) return "";
    return filename.substr(start, end - start);
}

static vector<MovementReferenceProfile> loadMovementReferenceProfiles() {
    map<pair<int, string>, MovementReferenceProfile> mergedProfiles;

    for (const auto& path : findPatientJsonFiles()) {
        string fname = path.filename().string();
        string movementName = baseMovementNameFromFilename(fname);
        if (movementName.empty()) continue;

        int pId = idFromSubjectOrPatientFilename(fname);
        if (pId <= 0) continue;

        ifstream jsonFile(path);
        if (!jsonFile.is_open()) continue;

        MovementReferenceProfile fileProfile;
        fileProfile.patientId = pId;
        fileProfile.movementName = movementName;
        fileProfile.minShoulderFlexion = std::numeric_limits<double>::max();
        fileProfile.minElbowFlexion = std::numeric_limits<double>::max();
        fileProfile.minHandSpan = std::numeric_limits<double>::max();
        fileProfile.minHandTipDistance = std::numeric_limits<double>::max();
        fileProfile.minFingerCurl = std::numeric_limits<double>::max();
        fileProfile.minWristTwist = std::numeric_limits<double>::max();
        fileProfile.minWristUpperArmDistance = std::numeric_limits<double>::max();
        fileProfile.maxShoulderFlexion = -std::numeric_limits<double>::max();
        fileProfile.maxElbowFlexion = -std::numeric_limits<double>::max();
        fileProfile.maxHandSpan = -std::numeric_limits<double>::max();
        fileProfile.maxHandTipDistance = -std::numeric_limits<double>::max();
        fileProfile.maxFingerCurl = -std::numeric_limits<double>::max();
        fileProfile.maxWristTwist = -std::numeric_limits<double>::max();
        fileProfile.maxWristUpperArmDistance = -std::numeric_limits<double>::max();

        double tUal = 0.0, tFl = 0.0, tShoulder = 0.0, tElbow = 0.0, tVel = 0.0, tAbsJerk = 0.0;
        double tHandSpan = 0.0, tHandTipDistance = 0.0, tFingerCurl = 0.0, tWristTwist = 0.0, tWristUpperArmDistance = 0.0;
        int frames = 0, velocitySamples = 0, jerkSamples = 0, handSamples = 0;

        string line;
        while (getline(jsonFile, line)) {
            double val;
            bool hasFrameMetric = false;
            if ((val = parseJsonField(line, "upper_arm_length")) > 0) {
                tUal += val;
                hasFrameMetric = true;
            }
            if ((val = parseJsonField(line, "forearm_length")) > 0) tFl += val;
            if ((val = parseJsonField(line, "shoulder_flexion")) > 0) {
                tShoulder += val;
                fileProfile.minShoulderFlexion = std::min(fileProfile.minShoulderFlexion, val);
                fileProfile.maxShoulderFlexion = std::max(fileProfile.maxShoulderFlexion, val);
            }
            if ((val = parseJsonField(line, "elbow_flexion")) > 0) {
                tElbow += val;
                fileProfile.minElbowFlexion = std::min(fileProfile.minElbowFlexion, val);
                fileProfile.maxElbowFlexion = std::max(fileProfile.maxElbowFlexion, val);
            }
            if ((val = parseJsonField(line, "wrist_velocity")) >= 0) {
                tVel += val;
                velocitySamples++;
            }
            double handSpan = parseJsonField(line, "hand_span");
            double handTipDistance = parseJsonField(line, "hand_tip_distance");
            double fingerCurl = parseJsonField(line, "finger_curl");
            double wristTwist = parseJsonField(line, "wrist_twist");
            double wristUpperArmDistance = parseJsonField(line, "wrist_upper_arm_distance");
            vector<Point3D> handPoints = parsePointArrayFromLine(line, "hand_landmarks_3d");
            if (handSpan <= 0.0) handSpan = calculateHandSpan(handPoints);
            if (handTipDistance <= 0.0) handTipDistance = calculateHandTipDistance(handPoints);
            double derivedFingerCurl = calculateFingerCurl(handPoints);
            if (derivedFingerCurl > 0.0) fingerCurl = derivedFingerCurl;
            wristTwist = stableWristTwistValue(wristTwist, handPoints);
            if (wristUpperArmDistance <= 0.0) {
                vector<Point3D> armPoints = parsePointArrayFromLine(line, "arm_landmarks_3d");
                wristUpperArmDistance = calculateWristUpperArmDistance(armPoints);
            }
            if (handSpan > 0.0 && handTipDistance > 0.0) {
                tHandSpan += handSpan;
                tHandTipDistance += handTipDistance;
                tFingerCurl += std::max(0.0, fingerCurl);
                tWristTwist += wristTwist;
                tWristUpperArmDistance += std::max(0.0, wristUpperArmDistance);
                fileProfile.minHandSpan = std::min(fileProfile.minHandSpan, handSpan);
                fileProfile.maxHandSpan = std::max(fileProfile.maxHandSpan, handSpan);
                fileProfile.minHandTipDistance = std::min(fileProfile.minHandTipDistance, handTipDistance);
                fileProfile.maxHandTipDistance = std::max(fileProfile.maxHandTipDistance, handTipDistance);
                fileProfile.minFingerCurl = std::min(fileProfile.minFingerCurl, std::max(0.0, fingerCurl));
                fileProfile.maxFingerCurl = std::max(fileProfile.maxFingerCurl, std::max(0.0, fingerCurl));
                fileProfile.minWristTwist = std::min(fileProfile.minWristTwist, wristTwist);
                fileProfile.maxWristTwist = std::max(fileProfile.maxWristTwist, wristTwist);
                fileProfile.minWristUpperArmDistance = std::min(fileProfile.minWristUpperArmDistance, std::max(0.0, wristUpperArmDistance));
                fileProfile.maxWristUpperArmDistance = std::max(fileProfile.maxWristUpperArmDistance, std::max(0.0, wristUpperArmDistance));
                handSamples++;
            }
            size_t jPos = line.find("\"wrist_jerk\":");
            if (jPos != string::npos) {
                try {
                    tAbsJerk += abs(stod(line.substr(line.find(":", jPos) + 1)));
                    jerkSamples++;
                } catch (...) {}
            }
            if (hasFrameMetric) frames++;
        }

        if (frames == 0) continue;

        fileProfile.sampleCount = frames;
        fileProfile.averageUpperArmLength = tUal / frames;
        fileProfile.averageForearmLength = tFl / frames;
        fileProfile.averageShoulderFlexion = tShoulder / frames;
        fileProfile.averageElbowFlexion = tElbow / frames;
        fileProfile.averageWristVelocity = velocitySamples > 0 ? tVel / velocitySamples : 0.0;
        fileProfile.averageAbsJerk = jerkSamples > 0 ? tAbsJerk / jerkSamples : 0.0;
        fileProfile.averageHandSpan = handSamples > 0 ? tHandSpan / handSamples : 0.0;
        fileProfile.averageHandTipDistance = handSamples > 0 ? tHandTipDistance / handSamples : 0.0;
        fileProfile.averageFingerCurl = handSamples > 0 ? tFingerCurl / handSamples : 0.0;
        fileProfile.averageWristTwist = handSamples > 0 ? tWristTwist / handSamples : 0.0;
        fileProfile.averageWristUpperArmDistance = handSamples > 0 ? tWristUpperArmDistance / handSamples : 0.0;
        fileProfile.handSampleCount = handSamples;
        if (fileProfile.minShoulderFlexion == std::numeric_limits<double>::max()) fileProfile.minShoulderFlexion = fileProfile.averageShoulderFlexion;
        if (fileProfile.minElbowFlexion == std::numeric_limits<double>::max()) fileProfile.minElbowFlexion = fileProfile.averageElbowFlexion;
        if (fileProfile.minHandSpan == std::numeric_limits<double>::max()) fileProfile.minHandSpan = fileProfile.averageHandSpan;
        if (fileProfile.minHandTipDistance == std::numeric_limits<double>::max()) fileProfile.minHandTipDistance = fileProfile.averageHandTipDistance;
        if (fileProfile.minFingerCurl == std::numeric_limits<double>::max()) fileProfile.minFingerCurl = fileProfile.averageFingerCurl;
        if (fileProfile.minWristTwist == std::numeric_limits<double>::max()) fileProfile.minWristTwist = fileProfile.averageWristTwist;
        if (fileProfile.minWristUpperArmDistance == std::numeric_limits<double>::max()) fileProfile.minWristUpperArmDistance = fileProfile.averageWristUpperArmDistance;
        if (fileProfile.maxShoulderFlexion == -std::numeric_limits<double>::max()) fileProfile.maxShoulderFlexion = fileProfile.averageShoulderFlexion;
        if (fileProfile.maxElbowFlexion == -std::numeric_limits<double>::max()) fileProfile.maxElbowFlexion = fileProfile.averageElbowFlexion;
        if (fileProfile.maxHandSpan == -std::numeric_limits<double>::max()) fileProfile.maxHandSpan = fileProfile.averageHandSpan;
        if (fileProfile.maxHandTipDistance == -std::numeric_limits<double>::max()) fileProfile.maxHandTipDistance = fileProfile.averageHandTipDistance;
        if (fileProfile.maxFingerCurl == -std::numeric_limits<double>::max()) fileProfile.maxFingerCurl = fileProfile.averageFingerCurl;
        if (fileProfile.maxWristTwist == -std::numeric_limits<double>::max()) fileProfile.maxWristTwist = fileProfile.averageWristTwist;
        if (fileProfile.maxWristUpperArmDistance == -std::numeric_limits<double>::max()) fileProfile.maxWristUpperArmDistance = fileProfile.averageWristUpperArmDistance;

        auto key = make_pair(pId, movementName);
        auto it = mergedProfiles.find(key);
        if (it == mergedProfiles.end()) {
            mergedProfiles[key] = fileProfile;
            continue;
        }

        MovementReferenceProfile& merged = it->second;
        int totalSamples = merged.sampleCount + fileProfile.sampleCount;
        merged.averageUpperArmLength =
            (merged.averageUpperArmLength * merged.sampleCount + fileProfile.averageUpperArmLength * fileProfile.sampleCount) / totalSamples;
        merged.averageForearmLength =
            (merged.averageForearmLength * merged.sampleCount + fileProfile.averageForearmLength * fileProfile.sampleCount) / totalSamples;
        merged.averageShoulderFlexion =
            (merged.averageShoulderFlexion * merged.sampleCount + fileProfile.averageShoulderFlexion * fileProfile.sampleCount) / totalSamples;
        merged.averageElbowFlexion =
            (merged.averageElbowFlexion * merged.sampleCount + fileProfile.averageElbowFlexion * fileProfile.sampleCount) / totalSamples;
        merged.averageWristVelocity =
            (merged.averageWristVelocity * merged.sampleCount + fileProfile.averageWristVelocity * fileProfile.sampleCount) / totalSamples;
        merged.averageAbsJerk =
            (merged.averageAbsJerk * merged.sampleCount + fileProfile.averageAbsJerk * fileProfile.sampleCount) / totalSamples;
        int totalHandSamples = merged.handSampleCount + fileProfile.handSampleCount;
        if (totalHandSamples > 0) {
            merged.averageHandSpan =
                (merged.averageHandSpan * merged.handSampleCount + fileProfile.averageHandSpan * fileProfile.handSampleCount) / totalHandSamples;
            merged.averageHandTipDistance =
                (merged.averageHandTipDistance * merged.handSampleCount + fileProfile.averageHandTipDistance * fileProfile.handSampleCount) / totalHandSamples;
            merged.averageFingerCurl =
                (merged.averageFingerCurl * merged.handSampleCount + fileProfile.averageFingerCurl * fileProfile.handSampleCount) / totalHandSamples;
            merged.averageWristTwist =
                (merged.averageWristTwist * merged.handSampleCount + fileProfile.averageWristTwist * fileProfile.handSampleCount) / totalHandSamples;
            merged.averageWristUpperArmDistance =
                (merged.averageWristUpperArmDistance * merged.handSampleCount + fileProfile.averageWristUpperArmDistance * fileProfile.handSampleCount) / totalHandSamples;
            merged.minHandSpan = merged.handSampleCount > 0 ? std::min(merged.minHandSpan, fileProfile.minHandSpan) : fileProfile.minHandSpan;
            merged.maxHandSpan = merged.handSampleCount > 0 ? std::max(merged.maxHandSpan, fileProfile.maxHandSpan) : fileProfile.maxHandSpan;
            merged.minHandTipDistance = merged.handSampleCount > 0 ? std::min(merged.minHandTipDistance, fileProfile.minHandTipDistance) : fileProfile.minHandTipDistance;
            merged.maxHandTipDistance = merged.handSampleCount > 0 ? std::max(merged.maxHandTipDistance, fileProfile.maxHandTipDistance) : fileProfile.maxHandTipDistance;
            merged.minFingerCurl = merged.handSampleCount > 0 ? std::min(merged.minFingerCurl, fileProfile.minFingerCurl) : fileProfile.minFingerCurl;
            merged.maxFingerCurl = merged.handSampleCount > 0 ? std::max(merged.maxFingerCurl, fileProfile.maxFingerCurl) : fileProfile.maxFingerCurl;
            merged.minWristTwist = merged.handSampleCount > 0 ? std::min(merged.minWristTwist, fileProfile.minWristTwist) : fileProfile.minWristTwist;
            merged.maxWristTwist = merged.handSampleCount > 0 ? std::max(merged.maxWristTwist, fileProfile.maxWristTwist) : fileProfile.maxWristTwist;
            merged.minWristUpperArmDistance = merged.handSampleCount > 0 ? std::min(merged.minWristUpperArmDistance, fileProfile.minWristUpperArmDistance) : fileProfile.minWristUpperArmDistance;
            merged.maxWristUpperArmDistance = merged.handSampleCount > 0 ? std::max(merged.maxWristUpperArmDistance, fileProfile.maxWristUpperArmDistance) : fileProfile.maxWristUpperArmDistance;
            merged.handSampleCount = totalHandSamples;
        }
        merged.minShoulderFlexion = std::min(merged.minShoulderFlexion, fileProfile.minShoulderFlexion);
        merged.maxShoulderFlexion = std::max(merged.maxShoulderFlexion, fileProfile.maxShoulderFlexion);
        merged.minElbowFlexion = std::min(merged.minElbowFlexion, fileProfile.minElbowFlexion);
        merged.maxElbowFlexion = std::max(merged.maxElbowFlexion, fileProfile.maxElbowFlexion);
        merged.sampleCount = totalSamples;
    }

    vector<MovementReferenceProfile> profiles;
    profiles.reserve(mergedProfiles.size());
    for (const auto& item : mergedProfiles) {
        profiles.push_back(item.second);
    }
    cout << "[OK] Loaded " << profiles.size() << " movement reference profiles from training JSON.\n";
    return profiles;
}

vector<PatientProfile> loadAllPatientProfiles() {
    vector<PatientProfile> profiles;
    for (const auto& path : findPatientJsonFiles()) {
        string fname = path.filename().string();
        int pId = idFromSubjectOrPatientFilename(fname);
        if (pId <= 0) continue;

        ifstream jsonFile(path);
        if (!jsonFile.is_open()) continue;

        double tUal = 0, tFl = 0, tElbow = 0, tAbsJerk = 0, tVel = 0, tShoulderWidth = 0;
        double tHandSpan = 0.0, tHandTipDistance = 0.0, tFingerChainLength = 0.0;
        int frames = 0;
        int jerkSamples = 0;
        int velocitySamples = 0;
        int shoulderWidthSamples = 0;
        int handSamples = 0;
        string line;
        while (getline(jsonFile, line)) {
            double val;
            if ((val = parseJsonField(line, "upper_arm_length")) > 0) { tUal += val; frames++; }
            if ((val = parseJsonField(line, "forearm_length")) > 0) tFl += val;
            if ((val = parseJsonField(line, "elbow_flexion")) > 0) tElbow += val;
            if ((val = parseJsonField(line, "wrist_velocity")) >= 0) {
                tVel += val;
                velocitySamples++;
            }
            size_t jPos = line.find("\"wrist_jerk\":");
            if (jPos != string::npos) {
                try {
                    tAbsJerk += abs(stod(line.substr(line.find(":", jPos) + 1)));
                    jerkSamples++;
                } catch (...) {}
            }
            if (line.find("\"pose_landmarks_3d\"") != string::npos) {
                Point3D leftShoulder, rightShoulder;
                if (parsePoseLandmarkPointFromLine(line, POSE_LEFT_SHOULDER, leftShoulder) &&
                    parsePoseLandmarkPointFromLine(line, POSE_RIGHT_SHOULDER, rightShoulder)) {
                    double shoulderWidth = KinematicAnalyzer::calculateDistanceBetweenPoints(leftShoulder, rightShoulder);
                    if (shoulderWidth >= 120.0 && shoulderWidth <= 700.0) {
                        tShoulderWidth += shoulderWidth;
                        shoulderWidthSamples++;
                    }
                }
            }
            double handSpan = parseJsonField(line, "hand_span");
            double handTipDistance = parseJsonField(line, "hand_tip_distance");
            double fingerChainLength = parseJsonField(line, "finger_chain_length");
            if (handSpan <= 0.0 || handTipDistance <= 0.0 || fingerChainLength <= 0.0) {
                vector<Point3D> handPoints = parsePointArrayFromLine(line, "hand_landmarks_3d");
                if (handSpan <= 0.0) handSpan = calculateHandSpan(handPoints);
                if (handTipDistance <= 0.0) handTipDistance = calculateHandTipDistance(handPoints);
                if (fingerChainLength <= 0.0) fingerChainLength = calculateFingerChainLength(handPoints);
            }
            if (handSpan > 0.0 && handTipDistance > 0.0) {
                tHandSpan += handSpan;
                tHandTipDistance += handTipDistance;
                tFingerChainLength += std::max(0.0, fingerChainLength);
                handSamples++;
            }
        }
        if (frames == 0) continue;

        double avgUpperArm = tUal / frames;
        double avgForearm = tFl / frames;
        PatientProfile fileProfile{
            pId,
            avgUpperArm,
            avgForearm,
            avgForearm > 0.0 ? avgUpperArm / avgForearm : 0.0,
            avgUpperArm + avgForearm,
            shoulderWidthSamples > 0 ? tShoulderWidth / shoulderWidthSamples : 0.0,
            handSamples > 0 ? tHandSpan / handSamples : 0.0,
            handSamples > 0 ? tHandTipDistance / handSamples : 0.0,
            handSamples > 0 ? tFingerChainLength / handSamples : 0.0,
            tElbow / frames,
            jerkSamples > 0 ? tAbsJerk / jerkSamples : 0.0,
            velocitySamples > 0 ? tVel / velocitySamples : 0.0,
            frames,
            shoulderWidthSamples,
            handSamples
        };

        bool found = false;
        for (auto& p : profiles) {
            if (p.patientId == pId) {
                int totalSamples = p.sampleCount + fileProfile.sampleCount;
                p.averageUpperArmLength =
                    (p.averageUpperArmLength * p.sampleCount + fileProfile.averageUpperArmLength * fileProfile.sampleCount) / totalSamples;
                p.averageForearmLength =
                    (p.averageForearmLength * p.sampleCount + fileProfile.averageForearmLength * fileProfile.sampleCount) / totalSamples;
                p.averageArmRatio =
                    (p.averageArmRatio * p.sampleCount + fileProfile.averageArmRatio * fileProfile.sampleCount) / totalSamples;
                p.averageTotalArmLength =
                    (p.averageTotalArmLength * p.sampleCount + fileProfile.averageTotalArmLength * fileProfile.sampleCount) / totalSamples;
                int totalShoulderWidthSamples = p.shoulderWidthSampleCount + fileProfile.shoulderWidthSampleCount;
                if (totalShoulderWidthSamples > 0) {
                    p.averageShoulderWidth =
                        (p.averageShoulderWidth * p.shoulderWidthSampleCount + fileProfile.averageShoulderWidth * fileProfile.shoulderWidthSampleCount) / totalShoulderWidthSamples;
                    p.shoulderWidthSampleCount = totalShoulderWidthSamples;
                }
                int totalHandSamples = p.handSampleCount + fileProfile.handSampleCount;
                if (totalHandSamples > 0) {
                    p.averageHandSpan =
                        (p.averageHandSpan * p.handSampleCount + fileProfile.averageHandSpan * fileProfile.handSampleCount) / totalHandSamples;
                    p.averageHandTipDistance =
                        (p.averageHandTipDistance * p.handSampleCount + fileProfile.averageHandTipDistance * fileProfile.handSampleCount) / totalHandSamples;
                    p.averageFingerChainLength =
                        (p.averageFingerChainLength * p.handSampleCount + fileProfile.averageFingerChainLength * fileProfile.handSampleCount) / totalHandSamples;
                    p.handSampleCount = totalHandSamples;
                }
                p.averageElbowAngle =
                    (p.averageElbowAngle * p.sampleCount + fileProfile.averageElbowAngle * fileProfile.sampleCount) / totalSamples;
                p.averageAbsJerk =
                    (p.averageAbsJerk * p.sampleCount + fileProfile.averageAbsJerk * fileProfile.sampleCount) / totalSamples;
                p.averageWristVelocity =
                    (p.averageWristVelocity * p.sampleCount + fileProfile.averageWristVelocity * fileProfile.sampleCount) / totalSamples;
                p.sampleCount = totalSamples;
                found = true;
                break;
            }
        }
        if (!found) profiles.push_back(fileProfile);
    }
    cout << "[OK] Loaded " << profiles.size() << " subject profiles from JSON.\n";
    return profiles;
}

int identifyPatientFromBiometrics(double uArm,
    double fArm,
    double shoulderWidth,
    double handSpan,
    double handTipDistance,
    double fingerChainLength,
    double elbowAngle,
    double wristVelocity,
    double absJerk,
    const vector<PatientProfile>& profiles,
    double* bestScoreOut = nullptr) {
    struct CandidateScore {
        int patientId = -1;
        double lengthScore = 0.0;
        double tieBreakerScore = 0.0;
    };

    vector<CandidateScore> candidates;
    double bestIdentityScore = std::numeric_limits<double>::max();

    for (const auto& p : profiles) {
        double armLengthScore =
            abs(uArm - p.averageUpperArmLength) +
            abs(fArm - p.averageForearmLength);
        double liveRatio = fArm > 0.0 ? uArm / fArm : 0.0;
        double ratioScore = 80.0 * abs(liveRatio - p.averageArmRatio);
        double totalArmScore = 0.35 * abs((uArm + fArm) - p.averageTotalArmLength);
        double shoulderScore = 0.0;
        if (shoulderWidth > 0.0 && p.averageShoulderWidth > 0.0 && p.shoulderWidthSampleCount >= 10) {
            shoulderScore = 0.35 * abs(shoulderWidth - p.averageShoulderWidth);
        }
        double handIdentityScore = 0.0;
        if (handSpan > 0.0 && handTipDistance > 0.0 &&
            p.averageHandSpan > 0.0 && p.averageHandTipDistance > 0.0 &&
            p.handSampleCount >= 10) {
            handIdentityScore =
                0.55 * abs(handSpan - p.averageHandSpan) +
                0.45 * abs(handTipDistance - p.averageHandTipDistance);
            if (fingerChainLength > 0.0 && p.averageFingerChainLength > 0.0) {
                handIdentityScore += 0.90 * abs(fingerChainLength - p.averageFingerChainLength);
            }
        }

        double identityScore = armLengthScore + ratioScore + totalArmScore + shoulderScore + handIdentityScore;
        double elbowTieScore = 0.20 * abs(elbowAngle - p.averageElbowAngle);
        double velocityTieScore = p.averageWristVelocity > 0.0
            ? 0.02 * abs(wristVelocity - p.averageWristVelocity)
            : 0.0;
        double jerkTieScore = p.averageAbsJerk > 0.0
            ? 0.001 * abs(absJerk - p.averageAbsJerk)
            : 0.0;
        double tieBreakerScore = identityScore + elbowTieScore + velocityTieScore + jerkTieScore;

        candidates.push_back({p.patientId, identityScore, tieBreakerScore});
        bestIdentityScore = std::min(bestIdentityScore, identityScore);
    }

    if (candidates.empty() || bestIdentityScore > PERSON_MATCH_SCORE_THRESHOLD) {
        if (bestScoreOut) *bestScoreOut = candidates.empty() ? -1.0 : bestIdentityScore;
        return -1;
    }

    CandidateScore best;
    bool hasBest = false;
    bool ambiguous = false;
    for (const auto& candidate : candidates) {
        bool closeToBest = candidate.lengthScore <= bestIdentityScore + PERSON_MATCH_AMBIGUITY_MARGIN;
        if (!closeToBest) continue;

        if (!hasBest) {
            best = candidate;
            hasBest = true;
            continue;
        }

        ambiguous = true;
        if (candidate.tieBreakerScore < best.tieBreakerScore) {
            best = candidate;
        }
    }

    if (!hasBest) {
        if (bestScoreOut) *bestScoreOut = bestIdentityScore;
        return -1;
    }

    double secondBestScore = std::numeric_limits<double>::max();
    for (const auto& candidate : candidates) {
        if (candidate.patientId == best.patientId) continue;
        secondBestScore = std::min(secondBestScore, candidate.lengthScore);
    }

    if (std::isfinite(secondBestScore) &&
        secondBestScore - best.lengthScore < PERSON_MATCH_REQUIRED_MARGIN) {
        double secondBestTieScore = std::numeric_limits<double>::max();
        for (const auto& candidate : candidates) {
            if (candidate.patientId == best.patientId) continue;
            secondBestTieScore = std::min(secondBestTieScore, candidate.tieBreakerScore);
        }

        if (!std::isfinite(secondBestTieScore) ||
            secondBestTieScore - best.tieBreakerScore < PERSON_MATCH_REQUIRED_MARGIN) {
            if (bestScoreOut) *bestScoreOut = best.tieBreakerScore;
            return -1;
        }
    }

    if (bestScoreOut) {
        *bestScoreOut = ambiguous ? best.tieBreakerScore : best.lengthScore;
    }
    return best.patientId;
}

static int identifyPatientFromMovementReferences(double uArm,
    double fArm,
    double elbowAngle,
    double wristVelocity,
    double absJerk,
    const vector<MovementReferenceProfile>& movementProfiles,
    double* bestScoreOut = nullptr) {
    int bestId = -1;
    double bestScore = PERSON_MATCH_SCORE_THRESHOLD;

    for (const auto& profile : movementProfiles) {
        double lengthScore =
            abs(uArm - profile.averageUpperArmLength) +
            abs(fArm - profile.averageForearmLength);

        double styleScore =
            lengthScore +
            0.12 * abs(elbowAngle - profile.averageElbowFlexion) +
            0.015 * abs(wristVelocity - profile.averageWristVelocity) +
            4.0 * abs(log1p(absJerk) - log1p(profile.averageAbsJerk));

        if (styleScore < bestScore) {
            bestScore = styleScore;
            bestId = profile.patientId;
        }
    }

    if (bestScoreOut) *bestScoreOut = movementProfiles.empty() ? -1.0 : bestScore;
    return bestId;
}

static void updateLiveMovementWindow(deque<LiveMovementSample>& window,
    double timestamp,
    double shoulderFlexion,
    double elbowFlexion,
    double wristVelocity,
    double absJerk,
    double handSpan,
    double handTipDistance,
    double fingerCurl,
    double wristTwist,
    double wristUpperArmDistance) {
    window.push_back({timestamp, shoulderFlexion, elbowFlexion, wristVelocity, absJerk, handSpan, handTipDistance, fingerCurl, wristTwist, wristUpperArmDistance});
    while (!window.empty() && timestamp - window.front().timestamp > LIVE_MOVEMENT_WINDOW_SECONDS) {
        window.pop_front();
    }
}

static LiveMovementFeatures summarizeLiveMovementWindow(const deque<LiveMovementSample>& window) {
    LiveMovementFeatures features;
    if (window.empty()) return features;

    features.sampleCount = static_cast<int>(window.size());
    features.firstElbowFlexion = window.front().elbowFlexion;
    features.latestShoulderFlexion = window.back().shoulderFlexion;
    features.latestElbowFlexion = window.back().elbowFlexion;
    features.firstFingerCurl = window.front().fingerCurl;
    features.latestFingerCurl = window.back().fingerCurl;
    features.firstWristTwist = window.front().wristTwist;
    features.latestWristTwist = window.back().wristTwist;
    features.firstWristUpperArmDistance = window.front().wristUpperArmDistance;
    features.latestWristUpperArmDistance = window.back().wristUpperArmDistance;
    features.minShoulderFlexion = std::numeric_limits<double>::max();
    features.minElbowFlexion = std::numeric_limits<double>::max();
    features.maxShoulderFlexion = -std::numeric_limits<double>::max();
    features.maxElbowFlexion = -std::numeric_limits<double>::max();
    features.minHandSpan = std::numeric_limits<double>::max();
    features.minHandTipDistance = std::numeric_limits<double>::max();
    features.minFingerCurl = std::numeric_limits<double>::max();
    features.minWristTwist = std::numeric_limits<double>::max();
    features.minWristUpperArmDistance = std::numeric_limits<double>::max();
    features.maxHandSpan = -std::numeric_limits<double>::max();
    features.maxHandTipDistance = -std::numeric_limits<double>::max();
    features.maxFingerCurl = -std::numeric_limits<double>::max();
    features.maxWristTwist = -std::numeric_limits<double>::max();
    features.maxWristUpperArmDistance = -std::numeric_limits<double>::max();

    for (const auto& sample : window) {
        features.averageShoulderFlexion += sample.shoulderFlexion;
        features.averageElbowFlexion += sample.elbowFlexion;
        features.averageWristVelocity += sample.wristVelocity;
        features.averageAbsJerk += sample.absJerk;
        features.minShoulderFlexion = std::min(features.minShoulderFlexion, sample.shoulderFlexion);
        features.maxShoulderFlexion = std::max(features.maxShoulderFlexion, sample.shoulderFlexion);
        features.minElbowFlexion = std::min(features.minElbowFlexion, sample.elbowFlexion);
        features.maxElbowFlexion = std::max(features.maxElbowFlexion, sample.elbowFlexion);
        if (sample.handSpan > 0.0 && sample.handTipDistance > 0.0) {
            features.averageHandSpan += sample.handSpan;
            features.averageHandTipDistance += sample.handTipDistance;
            features.averageFingerCurl += std::max(0.0, sample.fingerCurl);
            features.averageWristTwist += sample.wristTwist;
            features.averageWristUpperArmDistance += std::max(0.0, sample.wristUpperArmDistance);
            features.minHandSpan = std::min(features.minHandSpan, sample.handSpan);
            features.maxHandSpan = std::max(features.maxHandSpan, sample.handSpan);
            features.minHandTipDistance = std::min(features.minHandTipDistance, sample.handTipDistance);
            features.maxHandTipDistance = std::max(features.maxHandTipDistance, sample.handTipDistance);
            features.minFingerCurl = std::min(features.minFingerCurl, std::max(0.0, sample.fingerCurl));
            features.maxFingerCurl = std::max(features.maxFingerCurl, std::max(0.0, sample.fingerCurl));
            features.minWristTwist = std::min(features.minWristTwist, sample.wristTwist);
            features.maxWristTwist = std::max(features.maxWristTwist, sample.wristTwist);
            features.minWristUpperArmDistance = std::min(features.minWristUpperArmDistance, std::max(0.0, sample.wristUpperArmDistance));
            features.maxWristUpperArmDistance = std::max(features.maxWristUpperArmDistance, std::max(0.0, sample.wristUpperArmDistance));
            features.handSampleCount++;
        }
    }

    features.averageShoulderFlexion /= features.sampleCount;
    features.averageElbowFlexion /= features.sampleCount;
    features.averageWristVelocity /= features.sampleCount;
    features.averageAbsJerk /= features.sampleCount;
    if (features.handSampleCount > 0) {
        features.averageHandSpan /= features.handSampleCount;
        features.averageHandTipDistance /= features.handSampleCount;
        features.averageFingerCurl /= features.handSampleCount;
        features.averageWristTwist /= features.handSampleCount;
        features.averageWristUpperArmDistance /= features.handSampleCount;
    } else {
        features.minHandSpan = 0.0;
        features.maxHandSpan = 0.0;
        features.minHandTipDistance = 0.0;
        features.maxHandTipDistance = 0.0;
        features.minFingerCurl = 0.0;
        features.maxFingerCurl = 0.0;
        features.minWristTwist = 0.0;
        features.maxWristTwist = 0.0;
        features.minWristUpperArmDistance = 0.0;
        features.maxWristUpperArmDistance = 0.0;
    }
    return features;
}

static double scoreLiveMovementAgainstReference(const LiveMovementFeatures& live,
    const MovementReferenceProfile& reference) {
    if (live.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES) return std::numeric_limits<double>::max();

    double liveShoulderRange = live.maxShoulderFlexion - live.minShoulderFlexion;
    double refShoulderRange = reference.maxShoulderFlexion - reference.minShoulderFlexion;
    double liveElbowRange = live.maxElbowFlexion - live.minElbowFlexion;
    double refElbowRange = reference.maxElbowFlexion - reference.minElbowFlexion;
    double liveFingerCurlRange = live.maxFingerCurl - live.minFingerCurl;
    double refFingerCurlRange = reference.maxFingerCurl - reference.minFingerCurl;
    double liveWristTwistRange = live.maxWristTwist - live.minWristTwist;
    double refWristTwistRange = reference.maxWristTwist - reference.minWristTwist;
    bool handGestureVisible = live.handSampleCount >= 3 && reference.handSampleCount > 0;
    double liveWristUpperArmRange = live.maxWristUpperArmDistance - live.minWristUpperArmDistance;
    double wristMovedTowardUpperArm = live.firstWristUpperArmDistance - live.latestWristUpperArmDistance;
    double fingerCurlDelta = live.latestFingerCurl - live.firstFingerCurl;
    double wristTwistDelta = std::abs(live.latestWristTwist - live.firstWristTwist);
    bool armTravelStrong =
        wristMovedTowardUpperArm >= 45.0 ||
        liveWristUpperArmRange >= 80.0 ||
        liveElbowRange >= 45.0;
    bool armMostlyStill =
        std::abs(wristMovedTowardUpperArm) < 45.0 &&
        liveWristUpperArmRange < 85.0 &&
        liveElbowRange < 38.0;
    bool fingerMotion = handGestureVisible && liveFingerCurlRange >= 10.0;
    bool strongFingerMotion = handGestureVisible && (liveFingerCurlRange >= 35.0 || fingerCurlDelta >= 24.0);
    bool wristMotion = handGestureVisible && liveWristTwistRange >= 14.0;
    bool strongWristMotion = handGestureVisible && (liveWristTwistRange >= 70.0 || wristTwistDelta >= 55.0);
    double shoulderRangePenalty = 0.0;
    if (live.latestShoulderFlexion < reference.minShoulderFlexion) {
        shoulderRangePenalty = reference.minShoulderFlexion - live.latestShoulderFlexion;
    } else if (live.latestShoulderFlexion > reference.maxShoulderFlexion) {
        shoulderRangePenalty = live.latestShoulderFlexion - reference.maxShoulderFlexion;
    }

    double score =
        2.4 * abs(live.averageShoulderFlexion - reference.averageShoulderFlexion) +
        1.0 * abs(live.maxShoulderFlexion - reference.maxShoulderFlexion) +
        0.55 * abs(liveShoulderRange - refShoulderRange) +
        1.0 * shoulderRangePenalty +
        0.55 * abs(live.averageElbowFlexion - reference.averageElbowFlexion) +
        0.28 * abs(liveElbowRange - refElbowRange) +
        0.006 * abs(live.averageWristVelocity - reference.averageWristVelocity) +
        1.0 * abs(log1p(live.averageAbsJerk) - log1p(reference.averageAbsJerk));

    if (handGestureVisible) {
        score +=
            1.15 * abs(live.averageFingerCurl - reference.averageFingerCurl) +
            0.65 * abs(liveFingerCurlRange - refFingerCurlRange) +
            0.30 * abs(live.averageWristTwist - reference.averageWristTwist) +
            0.22 * abs(liveWristTwistRange - refWristTwistRange) +
            0.08 * abs(live.averageHandTipDistance - reference.averageHandTipDistance) +
            0.06 * abs(live.averageWristUpperArmDistance - reference.averageWristUpperArmDistance);

        if (reference.movementName == "move2") {
            // Move 2 is the finger-closing exercise. It can include a little
            // arm movement, but the deciding signal is finger curl.
            score +=
                2.20 * abs(live.averageFingerCurl - reference.averageFingerCurl) +
                1.80 * abs(liveFingerCurlRange - refFingerCurlRange) +
                0.45 * abs(live.averageWristTwist - reference.averageWristTwist);
            if (strongFingerMotion) score -= 125.0;
            else if (fingerMotion) score -= 60.0;
            if (strongWristMotion && !fingerMotion) score += 50.0;
        } else if (reference.movementName == "move3") {
            // Move 3 is wrist/forearm rotation. It should win only when wrist
            // twist is the dominant change, not when the fingers are closing.
            score +=
                2.10 * abs(live.averageWristTwist - reference.averageWristTwist) +
                1.55 * abs(liveWristTwistRange - refWristTwistRange) +
                0.35 * abs(live.averageFingerCurl - reference.averageFingerCurl);
            if (strongWristMotion && armMostlyStill) score -= 115.0;
            else if (wristMotion) score -= 55.0;
            if (strongFingerMotion && liveFingerCurlRange > refFingerCurlRange + 8.0) score += 45.0;
            if (armTravelStrong && !strongWristMotion) score += 70.0;
        } else if (reference.movementName == "move1") {
            // Move 1 is hand travelling toward the biceps, so arm/hand travel
            // matters more than finger curl alone.
            score +=
                0.32 * abs(live.averageWristUpperArmDistance - reference.averageWristUpperArmDistance) +
                0.24 * abs(live.averageHandTipDistance - reference.averageHandTipDistance);
            if (armTravelStrong) score -= 70.0;
            if (strongFingerMotion && !armTravelStrong) score += 105.0;
        }
    }

    return score;
}

static string classifyMovementByExerciseDefinition(const LiveMovementFeatures& live) {
    if (live.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES || live.handSampleCount < 6) return "";

    double wristUpperArmRange = live.maxWristUpperArmDistance - live.minWristUpperArmDistance;
    double fingerCurlRange = live.maxFingerCurl - live.minFingerCurl;
    double wristTwistRange = live.maxWristTwist - live.minWristTwist;
    double wristMovedTowardUpperArm = live.firstWristUpperArmDistance - live.latestWristUpperArmDistance;
    double elbowBentMore = live.firstElbowFlexion - live.latestElbowFlexion;
    double fingerCurlDelta = live.latestFingerCurl - live.firstFingerCurl;
    double wristTwistDelta = std::abs(live.latestWristTwist - live.firstWristTwist);

    double armEvidence = 0.0;
    armEvidence += std::max(0.0, wristMovedTowardUpperArm) / 55.0;
    armEvidence += wristUpperArmRange / 110.0;
    armEvidence += std::max(0.0, elbowBentMore) / 28.0;

    double fingerEvidence = std::max(fingerCurlRange / 38.0, fingerCurlDelta / 28.0);
    double wristEvidence = std::max(wristTwistRange / 75.0, wristTwistDelta / 58.0);

    bool fingersClosed = fingerEvidence >= 1.0 && fingerEvidence > wristEvidence * 1.35;
    bool wristRotated = wristEvidence >= 1.0 && wristEvidence > fingerEvidence * 1.15;
    bool handMovedToBiceps = armEvidence >= 1.35 && armEvidence >= fingerEvidence * 0.75;

    if (fingersClosed) return "move2";
    if (wristRotated && !handMovedToBiceps) return "move3";
    if (handMovedToBiceps) return "move1";
    if (wristRotated) return "move3";
    return "";
}

static const MovementReferenceProfile* selectActiveMovementReference(
    const vector<MovementReferenceProfile>& movementProfiles,
    int patientId,
    const LiveMovementFeatures& live,
    double* bestScoreOut = nullptr) {
    if (live.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES) {
        if (bestScoreOut) *bestScoreOut = std::numeric_limits<double>::max();
        return nullptr;
    }

    string semanticMovement = classifyMovementByExerciseDefinition(live);
    if (!semanticMovement.empty()) {
        for (const auto& profile : movementProfiles) {
            if (profile.patientId == patientId && profile.movementName == semanticMovement) {
                if (bestScoreOut) *bestScoreOut = 0.0;
                return &profile;
            }
        }
    }

    const MovementReferenceProfile* best = nullptr;
    double bestScore = std::numeric_limits<double>::max();
    double secondBestScore = std::numeric_limits<double>::max();

    for (const auto& profile : movementProfiles) {
        if (profile.patientId != patientId) continue;
        double score = scoreLiveMovementAgainstReference(live, profile);
        if (score < bestScore) {
            secondBestScore = bestScore;
            bestScore = score;
            best = &profile;
        } else if (score < secondBestScore) {
            secondBestScore = score;
        }
    }

    if (bestScoreOut) *bestScoreOut = bestScore;
    bool movementIsAmbiguous =
        std::isfinite(secondBestScore) &&
        secondBestScore - bestScore < MOVEMENT_REFERENCE_REQUIRED_MARGIN;
    if (best && bestScore <= MOVEMENT_REFERENCE_MATCH_THRESHOLD && !movementIsAmbiguous) return best;
    return nullptr;
}

static double scoreLivePatientForMovementReferences(double uArm,
    double fArm,
    const LiveMovementFeatures& live,
    const MovementReferenceProfile& reference) {
    if (live.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES) return std::numeric_limits<double>::max();

    double lengthScore =
        abs(uArm - reference.averageUpperArmLength) +
        abs(fArm - reference.averageForearmLength);
    double movementScore = scoreLiveMovementAgainstReference(live, reference);
    return lengthScore + 0.55 * movementScore;
}

static double bestLivePatientScoreForId(double uArm,
    double fArm,
    const LiveMovementFeatures& live,
    const vector<MovementReferenceProfile>& movementProfiles,
    int patientId) {
    double bestScore = std::numeric_limits<double>::max();
    for (const auto& profile : movementProfiles) {
        if (profile.patientId != patientId) continue;
        bestScore = std::min(bestScore, scoreLivePatientForMovementReferences(uArm, fArm, live, profile));
    }
    return bestScore;
}

static int identifyPatientFromLiveMovementReferences(double uArm,
    double fArm,
    const LiveMovementFeatures& live,
    const vector<MovementReferenceProfile>& movementProfiles,
    double* bestScoreOut = nullptr) {
    int bestId = -1;
    double bestScore = LIVE_PATIENT_MOVEMENT_MATCH_THRESHOLD;

    for (const auto& profile : movementProfiles) {
        double score = scoreLivePatientForMovementReferences(uArm, fArm, live, profile);
        if (score < bestScore) {
            bestScore = score;
            bestId = profile.patientId;
        }
    }

    if (bestScoreOut) *bestScoreOut = movementProfiles.empty() ? -1.0 : bestScore;
    return bestId;
}

static const PatientProfile* findPatientProfile(const vector<PatientProfile>& profiles, int patientId) {
    for (const auto& profile : profiles) {
        if (profile.patientId == patientId) return &profile;
    }
    return nullptr;
}

static double scoreLiveBodyAgainstPatient(double uArm,
    double fArm,
    double shoulderWidth,
    double handSpan,
    double handTipDistance,
    double fingerChainLength,
    const PatientProfile& profile) {
    double armLengthScore =
        abs(uArm - profile.averageUpperArmLength) +
        abs(fArm - profile.averageForearmLength);
    double liveRatio = fArm > 0.0 ? uArm / fArm : 0.0;
    double ratioScore = 65.0 * abs(liveRatio - profile.averageArmRatio);
    double totalArmScore = 0.25 * abs((uArm + fArm) - profile.averageTotalArmLength);

    double shoulderScore = 0.0;
    if (shoulderWidth > 0.0 && profile.averageShoulderWidth > 0.0 && profile.shoulderWidthSampleCount >= 10) {
        shoulderScore = 0.25 * abs(shoulderWidth - profile.averageShoulderWidth);
    }

    double handIdentityScore = 0.0;
    if (handSpan > 0.0 && handTipDistance > 0.0 &&
        profile.averageHandSpan > 0.0 && profile.averageHandTipDistance > 0.0 &&
        profile.handSampleCount >= 10) {
        handIdentityScore =
            0.55 * abs(handSpan - profile.averageHandSpan) +
            0.45 * abs(handTipDistance - profile.averageHandTipDistance);
        if (fingerChainLength > 0.0 && profile.averageFingerChainLength > 0.0) {
            handIdentityScore += 0.90 * abs(fingerChainLength - profile.averageFingerChainLength);
        }
    }

    return armLengthScore + ratioScore + totalArmScore + shoulderScore + handIdentityScore;
}

static LiveIdentityMovementMatch identifyPatientAndMovementFromTraining(double uArm,
    double fArm,
    double shoulderWidth,
    double handSpan,
    double handTipDistance,
    double fingerChainLength,
    const LiveMovementFeatures& live,
    const vector<PatientProfile>& patientProfiles,
    const vector<MovementReferenceProfile>& movementProfiles) {
    LiveIdentityMovementMatch best;
    if (live.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES || movementProfiles.empty()) return best;

    struct ScoredTrainingMatch {
        int patientId = -1;
        string movementName;
        double score = std::numeric_limits<double>::max();
    };
    vector<ScoredTrainingMatch> scoredMatches;

    for (const auto& movementProfile : movementProfiles) {
        const PatientProfile* patientProfile = findPatientProfile(patientProfiles, movementProfile.patientId);
        if (!patientProfile) continue;

        double movementScore = scoreLiveMovementAgainstReference(live, movementProfile);
        if (!std::isfinite(movementScore)) continue;

        double bodyScore = scoreLiveBodyAgainstPatient(
            uArm,
            fArm,
            shoulderWidth,
            handSpan,
            handTipDistance,
            fingerChainLength,
            *patientProfile
        );
        double combinedScore = bodyScore + 0.65 * movementScore;
        scoredMatches.push_back({movementProfile.patientId, movementProfile.movementName, combinedScore});

        if (combinedScore < best.score) {
            best.secondBestScore = best.score;
            best.score = combinedScore;
            best.patientId = movementProfile.patientId;
            best.movementName = movementProfile.movementName;
        } else if (combinedScore < best.secondBestScore) {
            best.secondBestScore = combinedScore;
        }
    }

    if (best.patientId == -1 || best.score > LIVE_PATIENT_MOVEMENT_MATCH_THRESHOLD) {
        return best;
    }

    // Safety rule: identity must be clearly separated from every other subject.
    // Another movement for the same subject may be close, but another subject may not.
    for (const auto& candidate : scoredMatches) {
        if (candidate.patientId == best.patientId && candidate.movementName == best.movementName) continue;

        if (candidate.patientId == best.patientId) {
            best.nextSameSubjectMovementScore =
                std::min(best.nextSameSubjectMovementScore, candidate.score);
        } else {
            best.nextDifferentSubjectScore =
                std::min(best.nextDifferentSubjectScore, candidate.score);
        }
    }

    bool subjectIsAmbiguous =
        std::isfinite(best.nextDifferentSubjectScore) &&
        best.nextDifferentSubjectScore - best.score < LIVE_PATIENT_MOVEMENT_REQUIRED_MARGIN;
    // Auto-identification must fail closed for identity, but movement ambiguity
    // should not block identifying the subject. Movement is refined again after
    // the subject has been locked.
    best.valid = !subjectIsAmbiguous;
    return best;
}

static const GAMovementProfile* findGAProfileForMovement(const vector<GAMovementProfile>& profiles,
    int patientId,
    const string& movementName) {
    for (const auto& profile : profiles) {
        if (profile.patientId == patientId && profile.movementName == movementName) {
            return &profile;
        }
    }
    return nullptr;
}

SessionConfig configureSession(int menuChoice, int patientId) {
    // Menu setup for the two modes:
    // 1 = record subject training data, 2 = live recognition/replay.
    if (menuChoice == 1) {
        if (patientId <= 0) return {"", "Invalid subject ID.", false};
        return {"Training", "Starting CALIBRATION for Subject " + to_string(patientId) + " (Records 18 JSONs)", true};
    }
    if (menuChoice == 2) {
        if (patientId > 0) {
            return {"Live_Tracking", "Starting LIVE TRACKING (Subject locked to " + to_string(patientId) + ")", true};
        }
        return {"Live_Tracking", "Starting LIVE TRACKING (Auto-identifies subject)", true};
    }
    return {"", "Invalid choice.", false};
}

static vector<string> makeTrainingRecordingNames() {
    vector<string> names;
    const vector<string> movements = {"move1", "move2", "move3"};
    const vector<string> speeds = {"slow", "med", "fast"};

    for (const auto& movement : movements) {
        for (const auto& speed : speeds) {
            for (int setId = 1; setId <= TRAINING_REPEATS_PER_SPEED; setId++) {
                names.push_back(movement + "_" + speed + "_set" + to_string(setId));
            }
        }
    }

    return names;
}

static double recordingDurationForName(const string& recordingName) {
    if (recordingName.find("_fast") != string::npos) return 4.0;
    if (recordingName.find("_med") != string::npos) return 6.0;
    return TIME_PER_RECORDING;
}

static string firstExistingPath(const vector<string>& paths) {
    for (const auto& path : paths) {
        if (fs::exists(path)) return path;
    }
    return paths.empty() ? string{} : paths.front();
}

int main(int argc, char** argv) {
    string poseModelPath = argc > 1 ? argv[1] : firstExistingPath({
        "pose_landmarker_full.task",
        "LIMB2-DVA513/Camera_testing/pose_landmarker_full.task",
        "Camera_testing/pose_landmarker_full.task",
        "Camera_test/pose_landmarker_full.task",
        "pose_landmarker_lite.task",
        "LIMB2-DVA513/Camera_testing/pose_landmarker_lite.task",
        "Camera_testing/pose_landmarker_lite.task",
        "Camera_test/pose_landmarker_lite.task"
    });
    string handModelPath = argc > 2 ? argv[2] : firstExistingPath({
        "hand_landmarker.task",
        "LIMB2-DVA513/Camera_testing/hand_landmarker.task",
        "Camera_testing/hand_landmarker.task",
        "Camera_test/hand_landmarker.task"
    });

    if (!fs::exists(poseModelPath)) {
        cerr << "[ERROR] Missing pose model: " << poseModelPath << "\n";
        return 1;
    }
    if (ENABLE_HAND_TRACKING && !fs::exists(handModelPath)) {
        cerr << "[ERROR] Missing hand model: " << handModelPath << "\n";
        return 1;
    }

    int menuChoice = 0, patientId = -1;
    cout << " PROJECT LIMB: VISION SYSTEM STARTUP\n"
        << "  1. Training Phase (Record 18 JSON movements)\n"
        << "  2. Live Tracking  (Auto-identify subject)\n"
        << "Select mode: ";
    cin >> menuChoice;

    if (menuChoice == 1) {
        // Training mode needs a subject ID because the saved JSON files
        // are used later for subject recognition and GA profiles.
        cout << "Enter new Subject ID: ";
        cin >> patientId;
    } else if (menuChoice == 2) {
        // For demos we can lock the subject ID. 0 means the camera will try
        // to identify the subject automatically.
        cout << "Enter Subject ID to lock Live mode (0 = auto-identify): ";
        cin >> patientId;
        if (patientId == 0) patientId = -1;
    }

    SessionConfig session = configureSession(menuChoice, patientId);
    if (!session.isValid) return 1;
    ensureJsonDataDirs();
    cout << "[INFO] " << session.informationMessage << "\n";
    cout << "[INFO] JSON folder: " << fs::absolute(jsonDataDir()) << "\n";

    auto poseOptions = make_unique<mp_pose::PoseLandmarkerOptions>();
    poseOptions->base_options.model_asset_path = poseModelPath;
    poseOptions->running_mode = mp_vision_core::RunningMode::VIDEO;
    poseOptions->num_poses = 1;
    poseOptions->min_pose_detection_confidence = 0.42f;
    poseOptions->min_pose_presence_confidence = 0.42f;
    poseOptions->min_tracking_confidence = 0.42f;

    auto poseOr = mp_pose::PoseLandmarker::Create(std::move(poseOptions));
    if (!poseOr.ok()) {
        cerr << "[ERROR] PoseLandmarker create failed: " << poseOr.status() << "\n";
        return 1;
    }
    unique_ptr<mp_pose::PoseLandmarker> poseLandmarker = std::move(poseOr.value());

    unique_ptr<mp_hand::HandLandmarker> handLandmarker;
    if (ENABLE_HAND_TRACKING) {
        auto handOptions = make_unique<mp_hand::HandLandmarkerOptions>();
        handOptions->base_options.model_asset_path = handModelPath;
        handOptions->running_mode = mp_vision_core::RunningMode::VIDEO;
        handOptions->num_hands = 2;
        handOptions->min_hand_detection_confidence = 0.50f;
        handOptions->min_hand_presence_confidence = 0.50f;
        handOptions->min_tracking_confidence = 0.50f;

        auto handOr = mp_hand::HandLandmarker::Create(std::move(handOptions));
        if (!handOr.ok()) {
            cerr << "[ERROR] HandLandmarker create failed: " << handOr.status() << "\n";
            return 1;
        }
        handLandmarker = std::move(handOr.value());
    }

    vector<PatientProfile> loadedProfiles;
    vector<GAMovementProfile> gaMovementProfiles;
    vector<MovementReferenceProfile> movementReferenceProfiles;
    if (session.sessionType == "Live_Tracking") {
        loadedProfiles = loadAllPatientProfiles();
        gaMovementProfiles = loadGAMovementProfiles();
        movementReferenceProfiles = loadMovementReferenceProfiles();
    }

    vector<BiometricFrame> recordedFrames;
    int currentRecordingStep = 0;
    bool recordingTimerStarted = false;
    bool recordingPauseActive = true;
    double recordingStepStartTime = 0.0;
    const vector<string> recordingNames = makeTrainingRecordingNames();
    const int totalRecordingSteps = static_cast<int>(recordingNames.size());

    Point3D prevWrist = {0, 0, 0};
    double prevTime = 0, prevVel = 0, prevAccel = 0;
    bool isFirstFrame = true;
    int liveIdentificationFrames = 0;
    double liveUpperArmSum = 0.0;
    double liveForearmSum = 0.0;
    double liveShoulderWidthSum = 0.0;
    int liveShoulderWidthSamples = 0;
    double liveHandSpanSum = 0.0;
    double liveHandTipDistanceSum = 0.0;
    double liveFingerChainLengthSum = 0.0;
    int liveHandSamples = 0;
    double liveElbowSum = 0.0;
    double liveVelocitySum = 0.0;
    double liveAbsJerkSum = 0.0;
    double liveBestScore = -1.0;
    int livePatientCandidateId = -1;
    string livePatientCandidateMovement = "";
    int livePatientCandidateFrames = 0;
    int livePatientSwitchCandidateId = -1;
    int livePatientSwitchCandidateFrames = 0;
    string activeGAMovement = "waiting";
    string activeGAFile = "";
    double activeGAScore = 0.0;
    string stableLiveMovement = "";
    string stableLiveGAFile = "";
    double stableLiveGAScore = 0.0;
    double lastStableLiveMovementTime = -1000.0;
    string pendingLiveMovement = "";
    int pendingLiveMovementFrames = 0;
    int lastBridgePatientId = -1;
    string lastBridgeMovement = "";
    double lastBridgeWriteTime = -1000.0;
    double lastLiveStateWriteTime = -1000.0;
    deque<LiveMovementSample> liveMovementWindow;
    auto resetLiveIdentificationWindow = [&]() {
        liveIdentificationFrames = 0;
        liveUpperArmSum = 0.0;
        liveForearmSum = 0.0;
        liveShoulderWidthSum = 0.0;
        liveShoulderWidthSamples = 0;
        liveHandSpanSum = 0.0;
        liveHandTipDistanceSum = 0.0;
        liveFingerChainLengthSum = 0.0;
        liveHandSamples = 0;
        liveElbowSum = 0.0;
        liveVelocitySum = 0.0;
        liveAbsJerkSum = 0.0;
        livePatientCandidateId = -1;
        livePatientCandidateMovement = "";
        livePatientCandidateFrames = 0;
    };

    vector<KalmanPoint2D> poseKalman(33);
    vector<KalmanPoint2D> handKalman(21);
    KalmanPoint2D fusedWristKalman;
    vector<Point2f> lastGoodPosePixels;
    vector<Point2f> lastGoodHandPixels;
    double lastGoodTrackingTime = -1000.0;

    auto device = make_shared<dai::Device>();
    dai::Pipeline pipeline{device};

    auto cameraNode = pipeline.create<dai::node::Camera>();
    // FIXAD: Gamla syntaxen för socket (baserat på dina fel)
    cameraNode->build(dai::CameraBoardSocket::CAM_A);

    auto monoLeft = pipeline.create<dai::node::Camera>();
    monoLeft->build(dai::CameraBoardSocket::CAM_B);
    auto monoRight = pipeline.create<dai::node::Camera>();
    monoRight->build(dai::CameraBoardSocket::CAM_C);

    auto stereo = pipeline.create<dai::node::StereoDepth>();
    // FIXAD: FAST_ACCURACY istället för HIGH_ACCURACY
    stereo->setDefaultProfilePreset(dai::node::StereoDepth::PresetMode::FAST_ACCURACY);
    stereo->setDepthAlign(dai::CameraBoardSocket::CAM_A);
    stereo->setOutputSize(640, 400);

    monoLeft->requestOutput({640, 400})->link(stereo->left);
    monoRight->requestOutput({640, 400})->link(stereo->right);

    auto rgbOut = cameraNode->requestOutput({640, 400}, dai::ImgFrame::Type::BGR888i);
    auto qRgb = rgbOut->createOutputQueue(1, false);
    auto qDepth = stereo->depth.createOutputQueue(1, false);

    pipeline.start();

    auto calibData = device->readCalibration();
    auto startTime = steady_clock::now();
    double lastFrameTimeSecs = 0.0;
    int64_t lastTimestampMs = -1;

    Mat frame, depthMat;

    while (true) {
        auto frameProcessingStart = steady_clock::now();
        bool personVisible = false;
        bool armLockActive = false;
        auto inRgb = qRgb->tryGet<dai::ImgFrame>();
        auto inDepth = qDepth->tryGet<dai::ImgFrame>();

        if (inRgb) frame = inRgb->getCvFrame();
        if (inDepth) depthMat = inDepth->getFrame(true);
        
        if (frame.empty() || depthMat.empty()) {
            if (waitKey(1) == 'q') break;
            continue;
        }

        double curTimeSecs = duration_cast<milliseconds>(steady_clock::now() - startTime).count() / 1000.0;
        double dt = lastFrameTimeSecs > 0 ? curTimeSecs - lastFrameTimeSecs : 1.0 / 30.0;
        lastFrameTimeSecs = curTimeSecs;
        int64_t timestampMs = static_cast<int64_t>(curTimeSecs * 1000.0);
        if (timestampMs <= lastTimestampMs) timestampMs = lastTimestampMs + 1;
        lastTimestampMs = timestampMs;

        if (!recordingTimerStarted) {
            recordingTimerStarted = true;
            recordingStepStartTime = curTimeSecs;
            recordingPauseActive = session.sessionType == "Training";
        }

        if (session.sessionType == "Training" &&
            currentRecordingStep < totalRecordingSteps &&
            recordingPauseActive &&
            curTimeSecs - recordingStepStartTime >= RECORDING_PAUSE_SECONDS) {
            recordedFrames.clear();
            recordingPauseActive = false;
            recordingStepStartTime = curTimeSecs;
            prevTime = 0.0;
            prevVel = 0.0;
            prevAccel = 0.0;
            isFirstFrame = true;
        }

        Mat aiFrame = enhanceFrameForPoseDetection(frame);
        mp::Image mpImage = cvMatBgrToMediaPipeImage(aiFrame);
        auto poseResultOr = poseLandmarker->DetectForVideo(mpImage, timestampMs);

        if (poseResultOr.ok()) {
            const auto& poseResult = poseResultOr.value();
            vector<Point2f> posePixels = extractPosePixels(poseResult, frame.size(), poseKalman, dt);
            int shoulderId = TRACK_LEFT_ARM ? POSE_LEFT_SHOULDER : POSE_RIGHT_SHOULDER;
            int elbowId = TRACK_LEFT_ARM ? POSE_LEFT_ELBOW : POSE_RIGHT_ELBOW;
            int wristId = TRACK_LEFT_ARM ? POSE_LEFT_WRIST : POSE_RIGHT_WRIST;

            bool armPoseValid = posePixels.size() > static_cast<size_t>(wristId) &&
                posePixels[shoulderId].x >= 0 &&
                posePixels[elbowId].x >= 0 &&
                posePixels[wristId].x >= 0;

            if (!armPoseValid &&
                lastGoodPosePixels.size() > static_cast<size_t>(wristId) &&
                curTimeSecs - lastGoodTrackingTime <= TRACK_HOLD_SECONDS) {
                posePixels = lastGoodPosePixels;
                armPoseValid = true;
                armLockActive = true;
            }

            if (armPoseValid) {
                vector<Point2f> handPixels;
                Point2f poseWristBeforeHand = posePixels[wristId];
                if (ENABLE_HAND_TRACKING && handLandmarker) {
                    auto handResultOr = handLandmarker->DetectForVideo(mpImage, timestampMs);
                    if (handResultOr.ok()) {
                        const auto& handResult = handResultOr.value();
                        int handIndex = selectHandClosestToWrist(handResult, posePixels[wristId], frame.size());
                        handPixels = extractHandPixels(handResult, handIndex, frame.size(), handKalman, dt);
                    }
                }
                fuseWristToHand(posePixels, handPixels, wristId, frame.size(), fusedWristKalman, dt);

                personVisible = true;
                drawArm(frame, posePixels);
                drawHand(frame, handPixels);
                lastGoodPosePixels = posePixels;
                lastGoodHandPixels = handPixels;
                lastGoodTrackingTime = curTimeSecs;

                auto intrinsics = calibData.getCameraIntrinsics(dai::CameraBoardSocket::CAM_A, depthMat.cols, depthMat.rows);
                vector<Point3D> poseLandmarks3D = pixelsTo3D(posePixels, frame.size(), depthMat, intrinsics);
                vector<Point3D> handLandmarks3D = pixelsTo3D(handPixels, frame.size(), depthMat, intrinsics);
                double curShoulderWidth = 0.0;
                if (poseLandmarks3D.size() > static_cast<size_t>(POSE_RIGHT_SHOULDER) &&
                    isValid3DPoint(poseLandmarks3D[POSE_LEFT_SHOULDER]) &&
                    isValid3DPoint(poseLandmarks3D[POSE_RIGHT_SHOULDER])) {
                    curShoulderWidth = KinematicAnalyzer::calculateDistanceBetweenPoints(
                        poseLandmarks3D[POSE_LEFT_SHOULDER],
                        poseLandmarks3D[POSE_RIGHT_SHOULDER]
                    );
                    if (curShoulderWidth < 120.0 || curShoulderWidth > 700.0) {
                        curShoulderWidth = 0.0;
                    }
                }

                Point3D pShoulder = poseLandmarks3D[shoulderId];
                Point3D pElbow = poseLandmarks3D[elbowId];
                Point3D rawPoseWrist3D = get3DPointFromFramePixel(posePixels[wristId], frame.size(), depthMat, intrinsics);
                Point3D handWrist3D = {0.0f, 0.0f, 0.0f};
                if (handLandmarks3D.size() == 21 && handPixels.size() == 21 && handPixels[0].x >= 0.0f) {
                    double handPosePixelDistance = norm(handPixels[0] - poseWristBeforeHand);
                    if (handPosePixelDistance <= MAX_HAND_WRIST_PIXEL_DISTANCE) {
                        handWrist3D = handLandmarks3D[0];
                    }
                }
                Point3D pWrist = chooseStableWrist3D(handWrist3D, rawPoseWrist3D, pElbow);

                if (poseLandmarks3D.size() > static_cast<size_t>(wristId)) {
                    poseLandmarks3D[wristId] = pWrist;
                }
                if (handLandmarks3D.size() == 21) {
                    handLandmarks3D[0] = pWrist;
                }
                double curHandSpan = calculateHandSpan(handLandmarks3D);
                double curHandTipDistance = calculateHandTipDistance(handLandmarks3D);
                double curFingerChainLength = calculateFingerChainLength(handLandmarks3D);
                double curFingerCurl = calculateFingerCurl(handLandmarks3D);
                double curWristTwist = calculateWristTwistProxy(handLandmarks3D);
                double curWristFlexion = calculateWristFlexionProxy(handLandmarks3D);
                double curWristDeviation = calculateWristDeviationProxy(handLandmarks3D);
                double curWristUpperArmDistance = calculateWristUpperArmDistance(pShoulder, pElbow, pWrist);

                if (isPlausibleArmGeometry(pShoulder, pElbow, pWrist)) {
                    vector<NamedPoint3D> armLandmarks3D = {
                        {TRACK_LEFT_ARM ? "left_shoulder" : "right_shoulder", pShoulder},
                        {TRACK_LEFT_ARM ? "left_elbow" : "right_elbow", pElbow},
                        {TRACK_LEFT_ARM ? "left_wrist" : "right_wrist", pWrist}
                    };

                    double curUarm = KinematicAnalyzer::calculateDistanceBetweenPoints(pShoulder, pElbow);
                    double curFarm = KinematicAnalyzer::calculateDistanceBetweenPoints(pElbow, pWrist);
                    double elbowFlexion = KinematicAnalyzer::calculateAngleBetweenThreePoints(pShoulder, pElbow, pWrist);
                    Point3D vTorso = {pShoulder.x, pShoulder.y + TORSO_OFFSET_MM, pShoulder.z};
                    double shoulderFlexion = KinematicAnalyzer::calculateAngleBetweenThreePoints(vTorso, pShoulder, pElbow);
                    Point2f shoulderPxForLive = posePixels[shoulderId];
                    Point2f elbowPxForLive = posePixels[elbowId];
                    double upperArmPixels = norm(elbowPxForLive - shoulderPxForLive);
                    double shoulderAbduction = 0.0;
                    if (upperArmPixels > 1.0) {
                        double sideComponent = (elbowPxForLive.x - shoulderPxForLive.x) / upperArmPixels;
                        shoulderAbduction = std::asin(std::clamp(sideComponent, -1.0, 1.0)) * 180.0 / M_PI;
                    }

                    double curVel = 0, curAccel = 0, curJerk = 0;
                    if (!isFirstFrame) {
                        double kDt = curTimeSecs - prevTime;
                        if (kDt > 0) {
                            double distMoved = KinematicAnalyzer::calculateDistanceBetweenPoints(prevWrist, pWrist);
                            curVel = distMoved / kDt;
                            curAccel = (curVel - prevVel) / kDt;
                            curJerk = (curAccel - prevAccel) / kDt;
                        }
                    }

                    if (session.sessionType == "Training" && currentRecordingStep < totalRecordingSteps && !recordingPauseActive) {
                        recordedFrames.push_back({curTimeSecs, patientId, session.sessionType, curUarm, curFarm, elbowFlexion, shoulderFlexion, curVel, curAccel, curJerk, armLandmarks3D, poseLandmarks3D, handLandmarks3D});
                    }

                    if (session.sessionType == "Live_Tracking") {
                        updateLiveMovementWindow(liveMovementWindow, curTimeSecs, shoulderFlexion, elbowFlexion, curVel, abs(curJerk), curHandSpan, curHandTipDistance, curFingerCurl, curWristTwist, curWristUpperArmDistance);
                        if (curTimeSecs - lastLiveStateWriteTime >= 0.05) {
                            writeLatestLiveStateJSON(
                                patientId,
                                curTimeSecs,
                                shoulderFlexion,
                                shoulderAbduction,
                                elbowFlexion,
                                curVel,
                                curFingerCurl,
                                curWristTwist,
                                curWristFlexion,
                                curWristDeviation,
                                curHandSpan,
                                curHandTipDistance,
                                handLandmarks3D.size() == 21 && curHandSpan > 0.0
                            );
                            lastLiveStateWriteTime = curTimeSecs;
                        }
                    }

                    if (session.sessionType == "Live_Tracking" && patientId == -1) {
                        liveIdentificationFrames++;
                        liveUpperArmSum += curUarm;
                        liveForearmSum += curFarm;
                        if (curShoulderWidth > 0.0) {
                            liveShoulderWidthSum += curShoulderWidth;
                            liveShoulderWidthSamples++;
                        }
                        if (curHandSpan > 0.0 && curHandTipDistance > 0.0) {
                            liveHandSpanSum += curHandSpan;
                            liveHandTipDistanceSum += curHandTipDistance;
                            liveFingerChainLengthSum += std::max(0.0, curFingerChainLength);
                            liveHandSamples++;
                        }
                        liveElbowSum += elbowFlexion;
                        liveVelocitySum += curVel;
                        liveAbsJerkSum += abs(curJerk);

                        if (liveIdentificationFrames >= LIVE_IDENTIFICATION_MIN_FRAMES) {
                            double avgUpperArm = liveUpperArmSum / liveIdentificationFrames;
                            double avgForearm = liveForearmSum / liveIdentificationFrames;
                            double avgShoulderWidth = liveShoulderWidthSamples > 0 ? liveShoulderWidthSum / liveShoulderWidthSamples : 0.0;
                            double avgHandSpan = liveHandSamples > 0 ? liveHandSpanSum / liveHandSamples : 0.0;
                            double avgHandTipDistance = liveHandSamples > 0 ? liveHandTipDistanceSum / liveHandSamples : 0.0;
                            double avgFingerChainLength = liveHandSamples > 0 ? liveFingerChainLengthSum / liveHandSamples : 0.0;
                            LiveMovementFeatures liveMovement = summarizeLiveMovementWindow(liveMovementWindow);

                            LiveIdentityMovementMatch trainingMatch = identifyPatientAndMovementFromTraining(
                                avgUpperArm,
                                avgForearm,
                                avgShoulderWidth,
                                avgHandSpan,
                                avgHandTipDistance,
                                avgFingerChainLength,
                                liveMovement,
                                loadedProfiles,
                                movementReferenceProfiles
                            );

                            int matchedPatientId = trainingMatch.valid ? trainingMatch.patientId : -1;
                            string matchedMovement = trainingMatch.valid ? trainingMatch.movementName : "";
                            liveBestScore = std::isfinite(trainingMatch.score) ? trainingMatch.score : -1.0;

                            if (matchedPatientId == -1) {
                                matchedPatientId = identifyPatientFromBiometrics(
                                    avgUpperArm,
                                    avgForearm,
                                    avgShoulderWidth,
                                    avgHandSpan,
                                    avgHandTipDistance,
                                    avgFingerChainLength,
                                    liveElbowSum / liveIdentificationFrames,
                                    liveVelocitySum / liveIdentificationFrames,
                                    liveAbsJerkSum / liveIdentificationFrames,
                                    loadedProfiles,
                                    &liveBestScore
                                );
                                matchedMovement = "";
                            }

                            if (matchedPatientId != -1) {
                                if (matchedPatientId == livePatientCandidateId) {
                                    livePatientCandidateFrames++;
                                    if (!matchedMovement.empty()) {
                                        livePatientCandidateMovement = matchedMovement;
                                    }
                                } else {
                                    livePatientCandidateId = matchedPatientId;
                                    livePatientCandidateMovement = matchedMovement;
                                    livePatientCandidateFrames = 1;
                                }

                                if (livePatientCandidateFrames >= LIVE_PATIENT_LOCK_FRAMES) {
                                    patientId = matchedPatientId;
                                    if (!matchedMovement.empty()) {
                                        activeGAMovement = matchedMovement;
                                        activeGAScore = liveBestScore;
                                        const GAMovementProfile* gaMatch = findGAProfileForMovement(
                                            gaMovementProfiles,
                                            patientId,
                                            activeGAMovement
                                        );
                                        activeGAFile = gaMatch ? gaMatch->sourcePath : "";
                                    }
                                }
                            } else if (liveIdentificationFrames > LIVE_IDENTIFICATION_MIN_FRAMES * 3) {
                                resetLiveIdentificationWindow();
                            }

                            if (patientId == -1 && liveIdentificationFrames > LIVE_IDENTIFICATION_MIN_FRAMES * 5) {
                                resetLiveIdentificationWindow();
                            }
                        }
                    }

                    if (session.sessionType == "Live_Tracking" && patientId != -1) {
                        livePatientSwitchCandidateId = -1;
                        livePatientSwitchCandidateFrames = 0;
                    }

                    if (session.sessionType == "Live_Tracking" && patientId != -1) {
                        LiveMovementFeatures liveMovement = summarizeLiveMovementWindow(liveMovementWindow);
                        double movementReferenceScore = std::numeric_limits<double>::max();
                        const MovementReferenceProfile* movementMatch = selectActiveMovementReference(
                            movementReferenceProfiles,
                            patientId,
                            liveMovement,
                            &movementReferenceScore
                        );

                        if (movementMatch) {
                            activeGAMovement = movementMatch->movementName;
                            activeGAScore = movementReferenceScore;
                            const GAMovementProfile* gaMatch = findGAProfileForMovement(
                                gaMovementProfiles,
                                patientId,
                                activeGAMovement
                            );
                            activeGAFile = gaMatch ? gaMatch->sourcePath : "";
                        } else if (movementReferenceProfiles.empty()) {
                            const GAMovementProfile* gaMatch = selectActiveGAProfile(
                                gaMovementProfiles,
                                patientId,
                                shoulderFlexion,
                                elbowFlexion,
                                &activeGAScore
                            );

                            if (gaMatch) {
                                activeGAMovement = gaMatch->movementName;
                                activeGAFile = gaMatch->sourcePath;
                            } else {
                                activeGAMovement = liveMovement.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES ? "collecting movement..." : "no move match";
                                activeGAFile = "";
                            }
                        } else {
                            activeGAMovement = liveMovement.sampleCount < LIVE_MOVEMENT_MIN_SAMPLES ? "collecting movement..." : "no move match";
                            activeGAFile = "";
                            activeGAScore = movementReferenceScore;
                        }

                        string detectedLiveMovement = activeGAMovement;
                        string detectedLiveGAFile = activeGAFile;
                        double detectedLiveGAScore = activeGAScore;
                        bool detectedHasMovement = detectedLiveMovement == "move1" || detectedLiveMovement == "move2" || detectedLiveMovement == "move3";

                        if (detectedHasMovement) {
                            if (stableLiveMovement.empty()) {
                                stableLiveMovement = detectedLiveMovement;
                                stableLiveGAFile = detectedLiveGAFile;
                                stableLiveGAScore = detectedLiveGAScore;
                                lastStableLiveMovementTime = curTimeSecs;
                                pendingLiveMovement = "";
                                pendingLiveMovementFrames = 0;
                            } else if (detectedLiveMovement == stableLiveMovement) {
                                stableLiveGAFile = detectedLiveGAFile;
                                stableLiveGAScore = detectedLiveGAScore;
                                lastStableLiveMovementTime = curTimeSecs;
                                pendingLiveMovement = "";
                                pendingLiveMovementFrames = 0;
                            } else if (curTimeSecs - lastStableLiveMovementTime >= LIVE_MOVEMENT_MIN_HOLD_SECONDS) {
                                if (detectedLiveMovement == pendingLiveMovement) {
                                    pendingLiveMovementFrames++;
                                } else {
                                    pendingLiveMovement = detectedLiveMovement;
                                    pendingLiveMovementFrames = 1;
                                }

                                if (pendingLiveMovementFrames >= LIVE_MOVEMENT_SWITCH_CONFIRM_FRAMES) {
                                    stableLiveMovement = detectedLiveMovement;
                                    stableLiveGAFile = detectedLiveGAFile;
                                    stableLiveGAScore = detectedLiveGAScore;
                                    lastStableLiveMovementTime = curTimeSecs;
                                    pendingLiveMovement = "";
                                    pendingLiveMovementFrames = 0;
                                }
                            }
                        } else if (!stableLiveMovement.empty() && curTimeSecs - lastStableLiveMovementTime > LIVE_MOVEMENT_LOST_HOLD_SECONDS) {
                            stableLiveMovement = "";
                            stableLiveGAFile = "";
                            stableLiveGAScore = 0.0;
                            pendingLiveMovement = "";
                            pendingLiveMovementFrames = 0;
                        }

                        if (!stableLiveMovement.empty()) {
                            activeGAMovement = stableLiveMovement;
                            activeGAFile = stableLiveGAFile;
                            activeGAScore = stableLiveGAScore;
                        }

                        bool hasMatchedMovement = activeGAMovement == "move1" || activeGAMovement == "move2" || activeGAMovement == "move3";
                        bool bridgeNeedsUpdate =
                            patientId != lastBridgePatientId ||
                            activeGAMovement != lastBridgeMovement ||
                            curTimeSecs - lastBridgeWriteTime >= 1.20;
                        if (hasMatchedMovement && bridgeNeedsUpdate) {
                            double cameraProcessingMs = duration_cast<microseconds>(
                                steady_clock::now() - frameProcessingStart
                            ).count() / 1000.0;
                            writeLatestLimbSelectionJSON(
                                patientId,
                                activeGAMovement,
                                activeGAFile,
                                activeGAScore,
                                curTimeSecs,
                                cameraProcessingMs
                            );
                            lastBridgePatientId = patientId;
                            lastBridgeMovement = activeGAMovement;
                            lastBridgeWriteTime = curTimeSecs;
                        }
                    }

                    if (session.sessionType == "Training" && currentRecordingStep < totalRecordingSteps && recordingPauseActive) {
                        prevWrist = pWrist;
                        prevTime = curTimeSecs;
                        prevVel = 0.0;
                        prevAccel = 0.0;
                        isFirstFrame = true;
                    } else {
                        prevWrist = pWrist;
                        prevTime = curTimeSecs;
                        prevVel = curVel;
                        prevAccel = curAccel;
                        isFirstFrame = false;
                    }
                }
            }
        }

        if (session.sessionType == "Training" &&
            currentRecordingStep < totalRecordingSteps &&
            !recordingPauseActive) {
            double activeRecordingDuration = recordingDurationForName(recordingNames[currentRecordingStep]);
            if (curTimeSecs - recordingStepStartTime > activeRecordingDuration) {
                bool hasEnoughFrames = recordedFrames.size() >= static_cast<size_t>(MIN_RECORDING_FRAMES_TO_SAVE);
                bool canWaitForMoreFrames =
                    !hasEnoughFrames &&
                    curTimeSecs - recordingStepStartTime <= activeRecordingDuration + MAX_RECORDING_EXTRA_SECONDS;

                if (canWaitForMoreFrames) {
                    putText(frame, "WAITING FOR VALID ARM FRAMES...",
                        cv::Point(20, 250), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 220, 80), 2);
                } else {
                    saveRecordingToJSON(recordedFrames, patientId, recordingNames[currentRecordingStep]);
                    recordedFrames.clear();
                    currentRecordingStep++;
                    recordingStepStartTime = curTimeSecs;
                    recordingPauseActive = currentRecordingStep < totalRecordingSteps;
                    prevTime = 0.0;
                    prevVel = 0.0;
                    prevAccel = 0.0;
                    isFirstFrame = true;
                }
            }
        }

        bool holdingLastTrack = false;
        if (!personVisible && curTimeSecs - lastGoodTrackingTime <= TRACK_HOLD_SECONDS) {
            drawArm(frame, lastGoodPosePixels);
            drawHand(frame, lastGoodHandPixels);
            personVisible = true;
            holdingLastTrack = true;
        }

        putText(frame, "SYSTEM MODE: " + session.sessionType, cv::Point(20, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);

        if (session.sessionType == "Training") {
            putText(frame, "SUBJECT ID: " + to_string(patientId), cv::Point(20, 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 255, 255), 2);

            if (currentRecordingStep < totalRecordingSteps) {
                double timeElapsed = curTimeSecs - recordingStepStartTime;
                double activeRecordingDuration = recordingDurationForName(recordingNames[currentRecordingStep]);
                if (recordingPauseActive) {
                    int secondsLeft = std::max(0, static_cast<int>(std::ceil(RECORDING_PAUSE_SECONDS - timeElapsed)));
                    string taskStr = "GET READY: TASK " + to_string(currentRecordingStep + 1) + "/" + to_string(totalRecordingSteps) + ": " + recordingNames[currentRecordingStep] +
                        " starts in " + to_string(secondsLeft) + "s";
                    putText(frame, taskStr, cv::Point(20, 150), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 220, 80), 2);
                    putText(frame, "Recording paused - move into start position",
                        cv::Point(20, 180), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 220, 80), 2);
                } else {
                    string taskStr = "RECORDING TASK " + to_string(currentRecordingStep + 1) + "/" + to_string(totalRecordingSteps) + ": " + recordingNames[currentRecordingStep] +
                        "  [" + to_string(static_cast<int>(timeElapsed)) + "/" + to_string(static_cast<int>(activeRecordingDuration)) + "s]";
                    putText(frame, taskStr, cv::Point(20, 150), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 165, 255), 2);
                    putText(frame, "FRAMES SAVED IN BUFFER: " + to_string(recordedFrames.size()),
                        cv::Point(20, 180), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(180, 255, 180), 2);
                }
            } else {
                putText(frame, "ALL " + to_string(totalRecordingSteps) + " RECORDINGS COMPLETE - Press 'Q'", cv::Point(20, 150), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);
            }
        } else {
            if (patientId == -1) {
                putText(frame, "STATUS: SCANNING BIOMETRICS...", cv::Point(20, 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
                putText(frame, "ID samples: " + to_string(liveIdentificationFrames) + "/" + to_string(LIVE_IDENTIFICATION_MIN_FRAMES),
                    cv::Point(20, 110), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(180, 255, 180), 2);
                putText(frame, "Profiles loaded: " + to_string(loadedProfiles.size()),
                    cv::Point(20, 145), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(180, 255, 180), 2);
                if (livePatientCandidateId != -1) {
                    string candidateText = "Candidate: Subject " + to_string(livePatientCandidateId);
                    if (!livePatientCandidateMovement.empty()) candidateText += " / " + livePatientCandidateMovement;
                    candidateText += " (" + to_string(livePatientCandidateFrames) + "/" + to_string(LIVE_PATIENT_LOCK_FRAMES) + ")";
                    putText(frame, candidateText,
                        cv::Point(20, 180), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(180, 255, 180), 2);
                }
            } else {
                putText(frame, "STATUS: MATCHED - Subject " + to_string(patientId), cv::Point(20, 70), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);
                putText(frame, "GA profile: " + activeGAMovement,
                    cv::Point(20, 110), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(120, 220, 255), 2);
                if (!activeGAFile.empty()) {
                    putText(frame, "Use: " + fs::path(activeGAFile).filename().string(),
                        cv::Point(20, 145), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(120, 220, 255), 2);
                }
            }
        }

        if (armLockActive) {
            putText(frame, "ARM LOCK: following last stable arm",
                cv::Point(20, 220), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 220, 80), 2);
        } else if (holdingLastTrack) {
            putText(frame, "TRACK HOLD: arm temporarily occluded",
                cv::Point(20, 220), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 220, 80), 2);
        } else if (!personVisible && poseResultOr.ok()) {
            putText(frame, "! NO PERSON DETECTED", cv::Point(20, 220), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);
        }

        imshow("Project LIMB - Rehabilitation Vision System", frame);
        if (waitKey(1) == 'q') break;
    }

    if (session.sessionType == "Training" && !recordingPauseActive && !recordedFrames.empty() && currentRecordingStep < totalRecordingSteps) {
        saveRecordingToJSON(recordedFrames, patientId, recordingNames[currentRecordingStep] + "_partial");
    }

    poseLandmarker->Close();
    if (handLandmarker) handLandmarker->Close();
    return 0;
}
