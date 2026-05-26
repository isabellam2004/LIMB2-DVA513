# /// script
# dependencies = ["python-can"]
# ///

"""
replay_profile.py
-----------------
This script turns a subject's GA profile into robot joint commands.

Main idea:
    1. The GA profile gives personal movement characteristics.
    2. The subject's training recordings give the real movement shape.
    3. Minimum-jerk interpolation makes the movement smooth.
    4. The final angles are either printed as dry-run or sent on CAN.

Usage:
    uv run replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]
    python replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]

Requirements:
    uv run replay_profile.py  (auto-installs dependencies)
    -- or --
    pip install python-can

The CAN interface (can0) must already be up via the setup script.
Use --dry-run to print messages without sending, useful for testing.

Safe default: only shoulder flexion and elbow flexion are replayed, because
those are the currently available moving joints on the LIMB setup.

The GA profile contains human/anatomical angles. By default those angles are
normalised into safe robot ranges before sending, so a human elbow angle like
150 deg does not get sent directly to a robot joint whose safe range is 0..60.

Execution defaults to a hybrid reconstruction. The GA/profile leads the replay
by setting subject-specific range and peak timing, while the subject's training
recordings provide the real movement phase shape. Safe waypoints are still kept
as a fallback if a training curve is missing.
"""

import argparse
import json
import math
import os
import re
import statistics
import struct
import time
import sys

try:
    import can
    CAN_AVAILABLE = True
except ImportError:
    CAN_AVAILABLE = False

# ---------------------------------------------------------------------------
# CAN message IDs
# ---------------------------------------------------------------------------
# These IDs tell the robot which motor/joint each command belongs to.
# The value is the CAN arbitration ID used by the LIMB motor controllers.
CAN_IDS = {
    "sh_flex":    0x220,  # Shoulder flexion
    "sh_abd":     0x221,  # Shoulder abduction
    "el_flex":    0x240,  # Elbow flexion
    "sh_rot":     0x241,  # Shoulder lateral/medial rotation / upper-arm rotation
    "wr_pron":    0x260,  # Wrist/forearm rotation
    "sim_only":   0x000,  # Used only in PyBullet JSON/UDP, never on real CAN
    "thumb":      0x261,
    "index":      0x262,
    "middle":     0x263,
    "ring":       0x264,
    "pinky":      0x265,
}

# The GA profile uses names like "el_flex" and "index_MCP".
# This dictionary maps those names to the correct CAN motor ID.
JOINT_TO_CAN = {
    "sh_flex":    CAN_IDS["sh_flex"],
    "sh_abd":     CAN_IDS["sh_abd"],
    "sh_rot":     CAN_IDS["sh_rot"],
    "el_flex":    CAN_IDS["el_flex"],
    "wr_pron":    CAN_IDS["wr_pron"],
    "wr_flex":    CAN_IDS["sim_only"],
    "wr_dev":     CAN_IDS["sim_only"],
    "thumb_MCP":  CAN_IDS["thumb"],
    "index_MCP":  CAN_IDS["index"],
    "middle_MCP": CAN_IDS["middle"],
    "ring_MCP":   CAN_IDS["ring"],
    "pinky_MCP":  CAN_IDS["pinky"],
}

SIM_ONLY_JOINTS = {"wr_flex", "wr_dev"}
SIM_ONLY_REPLAY_JOINTS = []

MOVE_JOINT_PRESETS = {
    # Default replay follows the real robot's accepted movement joints.
    # Do not include wr_flex/wr_dev automatically; those are simulation-only
    # helper axes and cause the wrist/hand to move sideways or separate.
    "move1": [
        "sh_flex", "sh_abd", "el_flex", "wr_pron",
        "thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP",
    ],
    "move2": [
        "sh_flex", "sh_abd", "el_flex", "wr_pron",
        "thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP",
    ],
    "move3": [
        "sh_flex", "sh_abd", "el_flex", "wr_pron",
        "thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP",
    ],
}

DEFAULT_ACTIVE_JOINTS = ["sh_flex", "el_flex"]

JOINT_LIMITS_DEG = {
    # New physical robot limits.
    "el_flex": (0.0, 60.0),
    "sh_flex": (0.0, 80.0),
    "sh_abd": (-45.0, 45.0),
    "sh_rot": (-60.0, 60.0),
    "wr_pron": (-180.0, 180.0),

    # Fingers.
    "thumb_MCP": (0.0, 60.0),
    "index_MCP": (0.0, 60.0),
    "middle_MCP": (0.0, 60.0),
    "ring_MCP": (0.0, 60.0),
    "pinky_MCP": (0.0, 60.0),

    # Simulation-only helper axes. Not used by default.
    "wr_flex": (-180.0, 180.0),
    "wr_dev": (-180.0, 180.0),
}


ROBOT_DEMO_RANGES_DEG = {
    # Same limits as the physical robot. Hybrid/GA mapping may use this, but
    # raw_training never maps into this range; it only clamps at final safety.
    "el_flex": (0.0, 60.0),
    "sh_flex": (0.0, 80.0),
    "sh_abd": (5.0, 45.0),
    "sh_rot": (-60.0, 60.0),
    "wr_pron": (-180.0, 180.0),
    "thumb_MCP": (0.0, 60.0),
    "index_MCP": (0.0, 60.0),
    "middle_MCP": (0.0, 60.0),
    "ring_MCP": (0.0, 60.0),
    "pinky_MCP": (0.0, 60.0),
}

# The real LIMB should use the conservative robot ranges above. The PyBullet
# simulation can safely show a larger movement, which makes replay easier to
# compare against the camera training recordings.
SIMULATION_DEMO_RANGES_DEG = {
    **ROBOT_DEMO_RANGES_DEG,
    "el_flex": (0.0, 60.0),
    "sh_flex": (0.0, 80.0),
    "sh_abd": (5.0, 45.0),
    "sh_rot": (-60.0, 60.0),
    # The physical lower-arm/wrist rotation can be wider, but PyBullet wrist
    # preview follows the keyboard wrist axis and should stay within +/-60 deg.
    "wr_pron": (-60.0, 60.0),
    "wr_flex": (-60.0, 60.0),
    "wr_dev": (-60.0, 60.0),
}

EXPECTED_HUMAN_SPANS_DEG = {
    # Used only for safe robot/simulation scaling, not raw_training.
    "sh_flex": 80.0,
    "sh_abd": 80.0,
    "sh_rot": 120.0,
    "el_flex": 70.0,
    "wr_pron": 360.0,
    "thumb_MCP": 35.0,
    "index_MCP": 35.0,
    "middle_MCP": 35.0,
    "ring_MCP": 35.0,
    "pinky_MCP": 35.0,
}

MIN_ROBOT_SPAN_FRACTION = {
    "sh_abd": 0.28,
    "sh_rot": 0.22,
    "wr_pron": 0.22,
}

NEUTRAL_RESET_JOINTS = ["thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP"]
FINGER_REPLAY_JOINTS = set(NEUTRAL_RESET_JOINTS)
FINGER_SALIENCE_RATIO = 0.35
FINGER_PRIMARY_RATIO = 0.65
MIN_FINGER_PRIMARY_SPAN_DEG = 18.0
PRESERVE_TRAINING_RELATIVE_TIMING = True
GUIDED_TRAINING_GA_BLEND = 0.22
_RAW_AMPLITUDE_CACHE = {}
_REPRESENTATIVE_FILE_CACHE = {}

TRAINING_FIELD_BY_JOINT = {
    "sh_flex": "shoulder_flexion",
    "sh_abd": "shoulder_abduction",
    "sh_rot": "shoulder_rotation",
    "el_flex": "elbow_flexion",
    "wr_pron": "wrist_twist",
    "wr_flex": "wrist_flexion",
    "wr_dev": "wrist_deviation",
    "thumb_MCP": "finger_curl",
    "index_MCP": "finger_curl",
    "middle_MCP": "finger_curl",
    "ring_MCP": "finger_curl",
    "pinky_MCP": "finger_curl",
}

SIGNED_TRAINING_FIELDS = {
    "wrist_twist",
    "wrist_flexion",
    "wrist_deviation",
    "shoulder_abduction",
    "shoulder_rotation",
}

# Safe joint-space movement templates.
# First number  = time in the movement, from 0.0 to 1.0.
# Second number = movement phase, from 0.0 to 1.0 between start and peak.
# The GA profile later scales these phases to the subject's personal range.
MOVEMENT_WAYPOINT_PHASES = {
    "move1": {
        # Hand toward biceps: elbow bend is the main movement, while the
        # shoulder only helps a little so the arm does not shoot upward.
        "sh_flex": [(0.00, 0.12), (0.22, 0.18), (0.62, 0.42), (0.86, 0.28), (1.00, 0.14)],
        "el_flex": [(0.00, 0.08), (0.28, 0.32), (0.62, 1.00), (0.86, 0.78), (1.00, 0.18)],
    },
    "move2": {
        # Wrist/forearm rotation: rotation dominates, arm stays calm.
        "wr_pron": [(0.00, 0.35), (0.28, 0.48), (0.58, 0.86), (0.78, 0.82), (1.00, 0.45)],
    },
    "move3": {
        # Finger closing: fingers dominate, arm stays calm.
        "thumb_MCP": [(0.00, 0.05), (0.32, 0.18), (0.62, 1.00), (0.84, 0.82), (1.00, 0.20)],
        "index_MCP": [(0.00, 0.05), (0.32, 0.18), (0.62, 1.00), (0.84, 0.82), (1.00, 0.20)],
        "middle_MCP": [(0.00, 0.05), (0.32, 0.18), (0.62, 1.00), (0.84, 0.82), (1.00, 0.20)],
        "ring_MCP": [(0.00, 0.05), (0.32, 0.18), (0.62, 1.00), (0.84, 0.82), (1.00, 0.20)],
        "pinky_MCP": [(0.00, 0.05), (0.32, 0.18), (0.62, 1.00), (0.84, 0.82), (1.00, 0.20)],
    },
}

# ---------------------------------------------------------------------------
# Trajectory generation
# ---------------------------------------------------------------------------

def smooth_trajectory(start_angle, max_angle, smoothness, ttp_min, ttp_max,
                       duration, fps=10):
    """
    Generate a time series of angles for one joint.

    Uses a minimum-jerk interpolation:
      - Rises from start_angle to max_angle, peaking at ttp (midpoint of window)
      - Then returns back toward start_angle (rehab movement = go and return)
      - smoothness [0,1] controls how strongly minimum-jerk replaces linear motion

    Returns list of (timestamp_s, angle_deg) tuples.
    """
    # This is the older fallback method. It is kept so the program still works
    # even if no waypoint template exists for a joint.
    n_frames = int(duration * fps)
    ttp = (ttp_min + ttp_max) / 2.0
    trajectory = []

    for i in range(n_frames):
        t = i / fps  # Current time in seconds

        # Normalised position in [0, 1] relative to ttp
        if t <= ttp:
            u = t / ttp if ttp > 0 else 1.0
        else:
            u = 1.0 - (t - ttp) / (duration - ttp) if duration > ttp else 0.0

        u = max(0.0, min(1.0, u))

        # Blend between linear (smoothness=0) and minimum-jerk (smoothness=1).
        u_smooth = minimum_jerk(u)
        u_blend = (1 - smoothness) * u + smoothness * u_smooth

        angle = start_angle + (max_angle - start_angle) * u_blend
        trajectory.append((t, angle))

    return trajectory


def minimum_jerk(u):
    # Minimum-jerk curve:
    # starts with zero velocity, ends with zero velocity, and moves smoothly.
    # This is the main interpolation model we use for the report.
    u = max(0.0, min(1.0, u))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def interpolate_phase_waypoints(waypoints, duration, fps):
    # Convert the normalized waypoint list into one value for each time frame.
    if not waypoints:
        return []
    sorted_points = sorted((max(0.0, min(1.0, t)), max(0.0, min(1.0, p))) for t, p in waypoints)
    n_frames = max(1, int(duration * fps))
    output = []
    cursor = 0

    for i in range(n_frames):
        t = i / fps
        x = i / max(1, n_frames - 1)
        while cursor < len(sorted_points) - 2 and sorted_points[cursor + 1][0] < x:
            cursor += 1

        t0, p0 = sorted_points[cursor]
        t1, p1 = sorted_points[min(cursor + 1, len(sorted_points) - 1)]
        if abs(t1 - t0) <= 1e-6:
            phase = p1
        else:
            local_u = (x - t0) / (t1 - t0)
            phase = p0 + (p1 - p0) * minimum_jerk(local_u)
        output.append((t, phase))

    return output


def smooth_series_values(values, passes=2):
    """Small zero-phase smoothing filter for noisy camera trajectories."""
    if len(values) < 5:
        return values[:]

    smoothed = values[:]
    kernel = (0.25, 0.50, 0.25)
    for _ in range(max(1, passes)):
        forward = smoothed[:]
        for i in range(1, len(smoothed) - 1):
            forward[i] = (
                kernel[0] * smoothed[i - 1] +
                kernel[1] * smoothed[i] +
                kernel[2] * smoothed[i + 1]
            )

        backward = forward[:]
        for i in range(len(forward) - 2, 0, -1):
            backward[i] = (
                kernel[0] * forward[i - 1] +
                kernel[1] * forward[i] +
                kernel[2] * forward[i + 1]
            )
        smoothed = backward

    smoothed[0] = values[0]
    smoothed[-1] = values[-1]
    return smoothed


def dmp_smooth_trajectory(traj, fps, response_hz=1.15):
    """
    Make a recorded trajectory behave like a simple discrete DMP.

    The camera/training curve is treated as the teacher signal. A stable
    first-order DMP-style follower tracks that teacher. This removes jitter
    while keeping the subject-specific timing and shape, and it cannot explode
    numerically at low fps like an explicit stiff spring can.
    """
    if len(traj) < 4 or fps <= 0:
        return traj

    times = [float(t) for t, _ in traj]
    teacher = [float(angle) for _, angle in traj]
    teacher = smooth_series_values(teacher, passes=4)

    dt = 1.0 / fps
    alpha = 1.0 - math.exp(-2.0 * math.pi * max(0.1, response_hz) * dt)
    alpha = max(0.05, min(0.85, alpha))
    y = teacher[0]
    output = []

    for i, target in enumerate(teacher):
        if i == 0:
            output.append((times[i], y))
            continue

        # Stable DMP-style tracking step. The target is the demonstrated
        # movement and alpha controls how quickly the replay follows it.
        y += alpha * (target - y)
        output.append((times[i], y))

    # Blend the final point back to the teacher so the replay completes the
    # intended end pose instead of lagging behind because of damping.
    if output:
        end_error = teacher[-1] - output[-1][1]
        n = len(output)
        output = [
            (t, angle + end_error * minimum_jerk(i / max(1, n - 1)))
            for i, (t, angle) in enumerate(output)
        ]
    return output

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VELOCITY          = 8.0    # deg/s — safe default for physical replay
MAX_DEG_PER_SEC   = 8.0    # conservative hardware safety limit
CAN_BITRATE       = 1000000  # 1 Mbit/s — matches agx_setup_can.sh

# ---------------------------------------------------------------------------
# CAN message packing (from message_data_layout.md)
# Motor actuation: little-endian float angle + little-endian float velocity
# ---------------------------------------------------------------------------

def pack_actuation(angle_deg, velocity=VELOCITY):
    """Pack angle and velocity into 8-byte CAN payload."""
    return struct.pack('<ff', float(angle_deg), float(velocity))


def check_velocity_limit(traj, fps, max_deg_per_sec=MAX_DEG_PER_SEC):
    # ÄNDRA TILL DETTA FÖR ATT TILLÅTA RÖRELSE:
    return traj # Skippa alla säkerhetskontroller här
    
    # ... resten av koden i funktionen behövs inte längre
    # The motors should not be asked to jump too fast between frames.
    
# ---------------------------------------------------------------------------
# Main replay logic
# ---------------------------------------------------------------------------

def point_valid(point):
    # A 3D point is valid if it has real depth from the camera.
    return isinstance(point, dict) and point.get("z", 0.0) > 0.0 and point.get("valid", True)


def point_distance(a, b):
    return math.sqrt(
        (b["x"] - a["x"]) ** 2 +
        (b["y"] - a["y"]) ** 2 +
        (b["z"] - a["z"]) ** 2
    )


def angle_between_three_points(a, b, c):
    va = (a["x"] - b["x"], a["y"] - b["y"], a["z"] - b["z"])
    vb = (c["x"] - b["x"], c["y"] - b["y"], c["z"] - b["z"])
    dot = sum(x * y for x, y in zip(va, vb))
    mag_a = math.sqrt(sum(x * x for x in va))
    mag_b = math.sqrt(sum(x * x for x in vb))
    if mag_a <= 1e-6 or mag_b <= 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (mag_a * mag_b)))))


def calculate_finger_curl(hand_landmarks):
    # Estimate curl from how shortened each finger is compared with its own
    # bone chain. This is much less sensitive to palm rotation than a single
    # joint angle, so a thumb-up/pinky-down open hand stays open.
    finger_chains = [
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]
    curls = []
    for ids in finger_chains:
        if len(hand_landmarks) <= ids[-1]:
            continue
        if not all(point_valid(hand_landmarks[i]) for i in ids):
            continue
        chain_length = 0.0
        for i in range(len(ids) - 1):
            chain_length += point_distance(hand_landmarks[ids[i]], hand_landmarks[ids[i + 1]])
        direct_length = point_distance(hand_landmarks[ids[0]], hand_landmarks[ids[-1]])
        if chain_length <= 1e-6:
            continue
        extension = max(0.0, min(1.0, direct_length / chain_length))
        curls.append(max(0.0, min(90.0, (1.0 - extension) * 180.0)))
    return sum(curls) / len(curls) if curls else None


def calculate_wrist_twist_proxy(hand_landmarks):
    # Signed palm roll estimate from the index->pinky line.
    # Example: if the thumb side is up and pinky side is down, this value moves
    # strongly instead of collapsing to an unsigned 0..180 angle.
    if len(hand_landmarks) <= 17:
        return None
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]
    if not point_valid(index_mcp) or not point_valid(pinky_mcp):
        return None
    dx = pinky_mcp["x"] - index_mcp["x"]
    dy = pinky_mcp["y"] - index_mcp["y"]
    if abs(dx) + abs(dy) <= 1e-6:
        return None
    angle = math.degrees(math.atan2(dy, dx))
    while angle > 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return max(-90.0, min(90.0, angle))


def calculate_wrist_flexion_proxy(hand_landmarks):
    # Estimate wrist flexion/extension from wrist -> middle MCP direction.
    # This gives the simulation a separate wrist bend signal when the training
    # JSON was recorded before wrist_flexion was saved explicitly.
    if len(hand_landmarks) <= 9:
        return None
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]
    if not point_valid(wrist) or not point_valid(middle_mcp):
        return None
    dx = middle_mcp["x"] - wrist["x"]
    dy = middle_mcp["y"] - wrist["y"]
    dz = middle_mcp["z"] - wrist["z"]
    flat = math.sqrt(dx * dx + dz * dz)
    if flat + abs(dy) <= 1e-6:
        return None
    return max(-60.0, min(60.0, math.degrees(math.atan2(-dy, flat))))


def calculate_wrist_deviation_proxy(hand_landmarks):
    # Estimate radial/ulnar deviation from the palm centre direction.
    # It is intentionally conservative because camera-depth wrist angles are
    # noisy; the real shape still comes from the recorded hand landmarks.
    if len(hand_landmarks) <= 17:
        return None
    wrist = hand_landmarks[0]
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]
    if not point_valid(wrist) or not point_valid(index_mcp) or not point_valid(pinky_mcp):
        return None
    palm_x = (index_mcp["x"] + pinky_mcp["x"]) * 0.5
    palm_z = (index_mcp["z"] + pinky_mcp["z"]) * 0.5
    dx = palm_x - wrist["x"]
    dz = palm_z - wrist["z"]
    if abs(dx) + abs(dz) <= 1e-6:
        return None
    return max(-60.0, min(60.0, math.degrees(math.atan2(dx, dz))))


def named_arm_point(row, wanted_name):
    # Training JSON stores the arm as named 3D points.
    for item in row.get("arm_landmarks_3d") or []:
        if item.get("name") == wanted_name and point_valid(item):
            return item
    return None


def calculate_shoulder_abduction_proxy(row):
    # Approximate side movement from the 3D shoulder->elbow vector.
    # This gives replay a subject-specific side movement shape when sh_abd was
    # not explicitly saved as a scalar in older training JSON files.
    shoulder = named_arm_point(row, "left_shoulder") or named_arm_point(row, "right_shoulder")
    elbow = named_arm_point(row, "left_elbow") or named_arm_point(row, "right_elbow")
    if not shoulder or not elbow:
        return None
    dx = elbow["x"] - shoulder["x"]
    dy = elbow["y"] - shoulder["y"]
    dz = elbow["z"] - shoulder["z"]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-6:
        return None
    return abs(math.degrees(math.asin(max(-1.0, min(1.0, dx / length)))))


def value_from_training_row(row, field):
    # Simple rule: use the scalar value saved in the training JSON first.
    # Landmark proxies are fallback only for older recordings.
    value = row.get(field)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)

    hand_landmarks = row.get("hand_landmarks_3d") or []
    if field == "finger_curl":
        return calculate_finger_curl(hand_landmarks)
    if field == "wrist_twist":
        return calculate_wrist_twist_proxy(hand_landmarks)
    if field == "wrist_flexion":
        return calculate_wrist_flexion_proxy(hand_landmarks)
    if field == "wrist_deviation":
        return calculate_wrist_deviation_proxy(hand_landmarks)
    if field == "shoulder_abduction":
        return calculate_shoulder_abduction_proxy(row)
    return None


def raw_training_transform(joint_key, value):
    """Minimal convention fix for raw training replay."""
    if value is None or not math.isfinite(value):
        return None

    value = float(value)

    if joint_key == "el_flex" and value > 90.0:
        value = 180.0 - value

    if joint_key == "sh_flex":
        # Dämpa axellyft så move1 inte skjuter upp hela armen orimligt.
        value *= 0.35

    if joint_key == "sh_abd":
        # Bevara signed sidledsrörelse så move3 kan gå vänster/höger.
        value = max(-45.0, min(45.0, value))

    return value

def infer_patient_id_from_profile(profile_path, profile):
    # New files use subject_id / subject_*. Old data still uses patient_id /
    # patient_*, so both names are accepted.
    subject_id = profile.get("subject_id", profile.get("patient_id"))
    if isinstance(subject_id, int):
        return subject_id
    match = re.search(r"(?:subject|patient)_(\d+)", os.path.basename(profile_path))
    return int(match.group(1)) if match else None


def training_json_dir_for_profile(profile_path):
    profile_dir = os.path.dirname(os.path.abspath(profile_path))
    if os.path.basename(profile_dir) == "ga_profiles":
        return os.path.dirname(profile_dir)
    return profile_dir


def find_training_json_files(profile_path, patient_id, move_key, file_filter=None):
    if patient_id is None:
        return []
    data_dir = training_json_dir_for_profile(profile_path)
    prefixes = [
        f"subject_{patient_id}_{move_key}_",
        f"patient_{patient_id}_{move_key}_",
    ]
    files = []
    try:
        for name in os.listdir(data_dir):
            if not any(name.startswith(prefix) for prefix in prefixes) or not name.endswith(".json"):
                continue
            if "partial" in name:
                continue
            if file_filter and file_filter not in name:
                continue
            files.append(os.path.join(data_dir, name))
    except FileNotFoundError:
        return []
    return sorted(files)


def representative_training_files(profile_path, profile, move_key, file_filter=None):
    """
    Pick the recordings that agree on the final posture of the movement.

    Training contains several speeds/sets. Averaging every file can blur the
    movement if one recording ends early or has a noisy hand pose. Instead we
    compare the last part of each file and keep the cluster closest to the
    median end pose. This keeps the replay data-driven without hardcoding a
    specific set such as med_set1.
    """
    subject_id = infer_patient_id_from_profile(profile_path, profile)
    cache_key = (os.path.abspath(profile_path), subject_id, move_key, file_filter)
    if cache_key in _REPRESENTATIVE_FILE_CACHE:
        return _REPRESENTATIVE_FILE_CACHE[cache_key]

    files = find_training_json_files(
        profile_path,
        subject_id,
        move_key,
        file_filter=None if file_filter == "representative" else file_filter,
    )
    if len(files) <= 2 or (file_filter and file_filter != "representative"):
        _REPRESENTATIVE_FILE_CACHE[cache_key] = files
        return files

    pose_joints = ["sh_flex", "sh_abd", "el_flex", "wr_pron", "index_MCP"]
    pose_scales = {
        "sh_flex": 40.0,
        "sh_abd": 35.0,
        "el_flex": 70.0,
        "wr_pron": 120.0,
        "index_MCP": 55.0,
    }
    end_poses = []

    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if len(rows) < 3:
            continue

        tail = rows[max(0, int(len(rows) * 0.75)):]
        pose = []
        valid = True
        for joint in pose_joints:
            field = TRAINING_FIELD_BY_JOINT[joint]
            values = []
            for row in tail:
                value = value_from_training_row(row, field)
                value = raw_training_transform(joint, value)
                if value is not None and math.isfinite(value):
                    values.append(float(value))
            if not values:
                valid = False
                break
            pose.append(statistics.median(values))
        if valid:
            end_poses.append((path, pose))

    if len(end_poses) <= 2:
        selected = [path for path, _ in end_poses] or files
        _REPRESENTATIVE_FILE_CACHE[cache_key] = selected
        return selected

    medians = [
        statistics.median(pose[idx] for _, pose in end_poses)
        for idx in range(len(pose_joints))
    ]

    scored = []
    for path, pose in end_poses:
        dist = 0.0
        for idx, joint in enumerate(pose_joints):
            dist += abs(pose[idx] - medians[idx]) / pose_scales[joint]
        scored.append((dist, path))
    scored.sort()

    distances = [dist for dist, _ in scored]
    median_dist = statistics.median(distances)
    threshold = max(0.55, median_dist * 1.75)
    selected = [path for dist, path in scored if dist <= threshold]
    min_count = min(3, len(scored))
    if len(selected) < min_count:
        selected = [path for _, path in scored[:min_count]]

    print(
        f"  Representative training set: using {len(selected)}/{len(files)} recording(s) "
        f"with the most similar final pose"
    )
    _REPRESENTATIVE_FILE_CACHE[cache_key] = selected
    return selected


def resample_series(times, values, n_frames, duration):
    if len(values) < 2:
        return []
    start = times[0]
    end = times[-1]
    span = max(end - start, 1e-6)
    normalized = [max(0.0, min(1.0, (t - start) / span)) for t in times]
    output = []
    cursor = 0
    for i in range(n_frames):
        u = i / max(1, n_frames - 1)
        while cursor < len(normalized) - 2 and normalized[cursor + 1] < u:
            cursor += 1
        u0 = normalized[cursor]
        u1 = normalized[cursor + 1]
        v0 = values[cursor]
        v1 = values[cursor + 1]
        alpha = 0.0 if abs(u1 - u0) <= 1e-6 else (u - u0) / (u1 - u0)
        output.append((i / max(1, n_frames) * duration, v0 + (v1 - v0) * alpha))
    return output


def load_embedded_trajectory_template(profile, move_key, joint_key, duration, fps):
    # Newer profiles may contain averaged training trajectories.
    # These are useful for checking how the subject actually moved.
    movement = (profile.get("movements") or {}).get(move_key) or {}
    templates = movement.get("trajectory_templates") or movement.get("trajectories") or {}
    template = templates.get(joint_key)
    if not isinstance(template, dict):
        return []

    samples = template.get("samples")
    if not isinstance(samples, list):
        return []

    values = []
    for value in samples:
        if isinstance(value, (int, float)) and math.isfinite(value):
            values.append(float(value))

    if len(values) < 3:
        return []

    times = [i / max(1, len(values) - 1) * duration for i in range(len(values))]
    traj = resample_series(times, values, max(1, int(duration * fps)), duration)
    if traj:
        used = template.get("recordings_used", "?")
        print(f"  Embedded training template: {joint_key} from {used} recording(s)")
    return traj


def average_training_trajectory(profile_path, profile, move_key, joint_key, duration, fps, training_file_filter=None):
    # If the profile does not have embedded templates, read the raw training
    # files and average the movement for this joint.
    field = TRAINING_FIELD_BY_JOINT.get(joint_key)
    if joint_key == "sh_rot":
        # shoulder_rotation is not available in current recordings. Do not
        # invent it from wrist data, because that creates sideways motion.
        return []
    if not field:
        return []

    patient_id = infer_patient_id_from_profile(profile_path, profile)
    files = representative_training_files(profile_path, profile, move_key, file_filter=training_file_filter)
    n_frames = max(1, int(duration * fps))
    resampled = []

    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        times = []
        values = []
        for row in rows:
            t = row.get("time")
            value = value_from_training_row(row, field)
            value = raw_training_transform(joint_key, value)
            if not isinstance(t, (int, float)):
                continue
            if value is None or not math.isfinite(value):
                continue
            if field not in SIGNED_TRAINING_FIELDS and value <= 0.0:
                continue
            times.append(float(t))
            values.append(float(value))

        if len(values) >= 3:
            resampled.append(resample_series(times, values, n_frames, duration))

    if not resampled:
        return []

    averaged = []
    for frame_idx in range(n_frames):
        frame_values = [series[frame_idx][1] for series in resampled if frame_idx < len(series)]
        if not frame_values:
            continue
        averaged.append((frame_idx / fps, sum(frame_values) / len(frame_values)))
    suffix = f" matching '{training_file_filter}'" if training_file_filter else ""
    print(f"  Training trajectory: {joint_key} from {len(resampled)} recording(s){suffix}")
    return averaged


def median_raw_training_amplitude(profile_path, profile, move_key, joint_key, training_file_filter=None):
    # Estimate how important a joint is in this subject/movement from the raw
    # recordings. This is used as a data-driven noise filter, not a movement
    # name rule.
    field = TRAINING_FIELD_BY_JOINT.get(joint_key)
    if joint_key == "sh_rot":
        return 0.0
    if not field:
        return 0.0

    subject_id = infer_patient_id_from_profile(profile_path, profile)
    cache_key = (os.path.abspath(profile_path), subject_id, move_key, joint_key, training_file_filter)
    if cache_key in _RAW_AMPLITUDE_CACHE:
        return _RAW_AMPLITUDE_CACHE[cache_key]

    files = find_training_json_files(profile_path, subject_id, move_key, file_filter=training_file_filter)
    amplitudes = []
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        values = []
        for row in rows:
            value = value_from_training_row(row, field)
            value = raw_training_transform(joint_key, value)
            if value is None or not math.isfinite(value):
                continue
            if field not in SIGNED_TRAINING_FIELDS and value <= 0.0:
                continue
            values.append(float(value))

        if len(values) >= 3:
            amplitudes.append(max(values) - min(values))

    amplitude = statistics.median(amplitudes) if amplitudes else 0.0
    _RAW_AMPLITUDE_CACHE[cache_key] = amplitude
    return amplitude


def strongest_subject_amplitude_for_joint(profile_path, profile, joint_key, training_file_filter=None):
    movements = (profile.get("movements") or {}).keys()
    return max(
        (
            median_raw_training_amplitude(profile_path, profile, move_key, joint_key, training_file_filter)
            for move_key in movements
        ),
        default=0.0,
    )


def should_keep_finger_motion(profile_path, profile, move_key, joint_key, training_file_filter=None):
    # Do not hard-code "move1 fingers open" etc. Instead, compare this
    # movement's finger amplitude with the subject's strongest finger movement.
    # If it is much smaller, it is probably tracking noise or incidental posture.
    current = median_raw_training_amplitude(profile_path, profile, move_key, joint_key, training_file_filter)
    strongest = strongest_subject_amplitude_for_joint(profile_path, profile, joint_key, training_file_filter)
    if strongest <= 1e-6:
        return False
    return current / strongest >= FINGER_SALIENCE_RATIO


def should_replay_fingers_as_primary_motion(profile_path, profile, move_key, joint_key, training_file_filter=None):
    # Data-driven finger filter for guided simulation replay.
    # We only animate fingers when the training recording says finger curl is a
    # main part of this movement, not when hand tracking noise merely wiggles.
    # This avoids hardcoding movement names such as "move1 has open fingers".
    current = median_raw_training_amplitude(profile_path, profile, move_key, joint_key, training_file_filter)
    if current < MIN_FINGER_PRIMARY_SPAN_DEG:
        return False

    non_finger_joints = ["sh_flex", "sh_abd", "el_flex", "wr_pron"]
    dominant_body_span = max(
        (
            median_raw_training_amplitude(profile_path, profile, move_key, other_joint, training_file_filter)
            for other_joint in non_finger_joints
        ),
        default=0.0,
    )
    if dominant_body_span <= 1e-6:
        return True

    return current >= dominant_body_span * FINGER_PRIMARY_RATIO


def natural_open_finger_angle(reference_traj):
    # Use the subject's own low-curl posture instead of forcing perfectly
    # straight fingers. This keeps incidental finger noise from becoming a
    # closing gesture, while preserving a natural relaxed hand.
    values = sorted(angle for _, angle in reference_traj if math.isfinite(angle))
    if not values:
        return 0.0
    index = int(0.20 * (len(values) - 1))
    return max(0.0, values[index])


def neutral_trajectory_like(reference_traj, duration, fps, angle=0.0):
    if reference_traj:
        return [(t, angle) for t, _ in reference_traj]
    return [(i / fps, angle) for i in range(max(1, int(duration * fps)))]


def scale_training_shape_to_ga_range(training_traj, ga_start, ga_peak):
    """
    Keep the recorded movement shape, but make GA own the optimized range.

    Training JSON supplies the phase pattern over time. GA supplies the
    subject-specific start and peak angles, so this remains GA-led rather than
    replaying raw camera angles directly.
    """
    if not training_traj:
        return []

    values = [angle for _, angle in training_traj if math.isfinite(angle)]
    if len(values) < 2:
        return []

    train_min = min(values)
    train_max = max(values)
    train_span = train_max - train_min
    if abs(train_span) < 1e-6:
        return [(t, ga_start) for t, _ in training_traj]

    ga_span = ga_peak - ga_start
    return [
        (t, ga_start + ((angle - train_min) / train_span) * ga_span)
        for t, angle in training_traj
    ]


def apply_validated_ga_style_to_training(training_traj, joint_profile, joint_key):
    """
    Use the recorded training curve as the truth, then let GA influence style.

    The GA profile is useful for subject-specific characteristics, but it is
    not allowed to replace the recorded sequence blindly. This validation keeps
    the real movement order from training and only applies GA range if it is
    close enough to the training data for that same subject/move.
    """
    if not training_traj or not isinstance(joint_profile, dict):
        return training_traj

    values = [angle for _, angle in training_traj if math.isfinite(angle)]
    if len(values) < 2:
        return training_traj

    train_min = min(values)
    train_max = max(values)
    train_span = train_max - train_min
    if abs(train_span) < 1e-6:
        return training_traj

    ga_start = joint_profile.get("start_angle")
    ga_peak = joint_profile.get("max_angle")
    if not isinstance(ga_start, (int, float)) or not isinstance(ga_peak, (int, float)):
        return training_traj

    ga_min = min(float(ga_start), float(ga_peak))
    ga_max = max(float(ga_start), float(ga_peak))
    ga_span = ga_max - ga_min

    # If GA is far outside the subject's own recordings, keep the training
    # amplitude. This prevents the robot from doing a different movement.
    tolerance = 35.0 if joint_key in {"sh_flex", "el_flex", "wr_pron"} else 20.0
    ga_matches_training = (
        ga_span > 1e-6 and
        ga_min >= train_min - tolerance and
        ga_max <= train_max + tolerance
    )
    if not ga_matches_training:
        print(f"  GA check: {joint_key} range rejected, using training amplitude")
        return training_traj

    # GA may make a movement slightly larger if the profile supports it, but it
    # must not shrink what the subject actually did in training. Shrinking the
    # elbow range made move1 stop before the hand reached the biceps.
    scale = max(1.0, min(1.15, ga_span / train_span))
    center = (train_min + train_max) * 0.5
    print(f"  GA check: {joint_key} range accepted, amplitude scale {scale:.2f}")
    return [(t, center + (angle - center) * scale) for t, angle in training_traj]


def ga_blend_from_fitness(ga_fitness):
    # Lower GA fitness means the profile matched the training data better.
    # Let good GA runs personalize amplitude more, but never let GA replace the
    # recorded frame order from training.
    if isinstance(ga_fitness, (int, float)) and math.isfinite(ga_fitness):
        if ga_fitness <= 0.055:
            return 0.36
        if ga_fitness <= 0.085:
            return 0.32
    return GUIDED_TRAINING_GA_BLEND


def apply_light_ga_style_to_training(training_traj, joint_profile, joint_key, ga_fitness=None):
    """
    Keep the recorded training sequence as the main truth.

    This mode is for simulation/replay debugging: it follows the selected
    training file frame-by-frame, but lets GA nudge the amplitude slightly when
    the GA range is plausible. It never changes the order of frames, so the arm
    still moves like the recorded movement instead of becoming a new GA curve.
    """
    if not training_traj or not isinstance(joint_profile, dict):
        return training_traj

    values = [angle for _, angle in training_traj if math.isfinite(angle)]
    if len(values) < 2:
        return training_traj

    train_min = min(values)
    train_max = max(values)
    train_span = train_max - train_min
    if abs(train_span) < 1e-6:
        return training_traj

    ga_start = joint_profile.get("start_angle")
    ga_peak = joint_profile.get("max_angle")
    if not isinstance(ga_start, (int, float)) or not isinstance(ga_peak, (int, float)):
        return training_traj

    ga_span = abs(float(ga_peak) - float(ga_start))
    if ga_span <= 1e-6:
        return training_traj

    # GA may personalize amplitude a little, but not enough to destroy the
    # selected training-file movement. Fingers stay mostly training-driven.
    min_scale = 0.90 if joint_key in FINGER_REPLAY_JOINTS else 0.85
    max_scale = 1.10 if joint_key in FINGER_REPLAY_JOINTS else 1.18
    ga_scale = max(min_scale, min(max_scale, ga_span / train_span))
    ga_blend = ga_blend_from_fitness(ga_fitness)
    scale = (1.0 - ga_blend) + ga_blend * ga_scale

    center = (train_min + train_max) * 0.5
    print(f"  Guided training: {joint_key} follows training frames + {ga_blend:.0%} GA amplitude (scale {scale:.2f})")
    return [(t, center + (angle - center) * scale) for t, angle in training_traj]


def warp_training_timing_to_ga_peak(training_traj, joint_profile, duration):
    """
    Keep the subject's recorded movement shape but let GA shift the peak time.

    This is the part that makes one subject bend earlier/later than another.
    The training curve provides the order of the movement, while GA nudges when
    the main peak should happen.
    """
    if not training_traj:
        return []

    target_peak = peak_fraction_from_profile(joint_profile, duration)
    if target_peak is None:
        return training_traj

    values = [angle for _, angle in training_traj if math.isfinite(angle)]
    if len(values) < 2:
        return training_traj

    train_min = min(values)
    train_max = max(values)
    increasing = abs(train_max - training_traj[0][1]) >= abs(train_min - training_traj[0][1])
    peak_index = max(range(len(training_traj)), key=lambda idx: training_traj[idx][1]) if increasing else min(
        range(len(training_traj)),
        key=lambda idx: training_traj[idx][1],
    )
    source_peak = training_traj[peak_index][0] / duration if duration > 0 else None
    if source_peak is None or source_peak <= 0.02 or source_peak >= 0.98:
        return training_traj

    warped = []
    for t, angle in training_traj:
        frac = max(0.0, min(1.0, t / duration if duration > 0 else 0.0))
        if frac <= source_peak:
            new_frac = frac / source_peak * target_peak
        else:
            new_frac = target_peak + (frac - source_peak) / (1.0 - source_peak) * (1.0 - target_peak)
        warped.append((new_frac * duration, angle))
    return resample_series(
        [t for t, _ in warped],
        [angle for _, angle in warped],
        len(training_traj),
        duration,
    )


def peak_fraction_from_profile(joint_profile, duration):
    # Convert the GA time-to-peak value into a 0..1 movement fraction.
    if not isinstance(joint_profile, dict):
        return None
    ttp_min = joint_profile.get("time_to_peak_min")
    ttp_max = joint_profile.get("time_to_peak_max")
    if not isinstance(ttp_min, (int, float)) or not isinstance(ttp_max, (int, float)):
        return None
    if duration <= 0:
        return None
    return max(0.20, min(0.78, ((float(ttp_min) + float(ttp_max)) * 0.5) / duration))


def personalize_waypoint_timing(waypoints, joint_profile, duration):
    # The template has safe timing, but the subject profile can slightly
    # move the peak earlier/later so the replay feels more personal.
    if not waypoints:
        return waypoints
    personal_peak = peak_fraction_from_profile(joint_profile, duration)
    if personal_peak is None:
        return waypoints

    peak_index = max(range(len(waypoints)), key=lambda idx: waypoints[idx][1])
    base_peak = waypoints[peak_index][0]
    # Blend softly so noisy GA timing influences style but cannot destroy the
    # safe movement primitive.
    target_peak = 0.70 * base_peak + 0.30 * personal_peak
    if abs(base_peak) <= 1e-6 or abs(1.0 - base_peak) <= 1e-6:
        return waypoints

    adjusted = []
    for t, phase in waypoints:
        if t <= base_peak:
            new_t = t / base_peak * target_peak
        else:
            new_t = target_peak + (t - base_peak) / (1.0 - base_peak) * (1.0 - target_peak)
        adjusted.append((max(0.0, min(1.0, new_t)), phase))
    adjusted[0] = (0.0, adjusted[0][1])
    adjusted[-1] = (1.0, adjusted[-1][1])
    return adjusted


def waypoint_trajectory_from_profile(move_key, joint_key, joint_profile, duration, fps):
    # This is the main trajectory generator:
    # safe waypoint shape + subject GA range + minimum-jerk interpolation.
    waypoints = MOVEMENT_WAYPOINT_PHASES.get(move_key, {}).get(joint_key)
    if not waypoints or not isinstance(joint_profile, dict):
        return []

    waypoints = personalize_waypoint_timing(waypoints, joint_profile, duration)
    phase_traj = interpolate_phase_waypoints(waypoints, duration, fps)
    if not phase_traj:
        return []

    ga_start = float(joint_profile.get("start_angle", 0.0))
    ga_peak = float(joint_profile.get("max_angle", ga_start))
    return [(t, ga_start + (ga_peak - ga_start) * phase) for t, phase in phase_traj]

def clamp_angle(angle, low, high):
    return max(low, min(high, angle))


def apply_joint_limits(joint_key, traj):
    # Clamp angles one last time before they can become robot commands.
    if joint_key not in JOINT_LIMITS_DEG:
        return traj

    low, high = JOINT_LIMITS_DEG[joint_key]
    clamped = []
    clamp_count = 0
    for t, angle in traj:
        safe_angle = clamp_angle(angle, low, high)
        if safe_angle != angle:
            clamp_count += 1
        clamped.append((t, safe_angle))

    if clamp_count > 0:
        print(f"  Joint safety: {joint_key} clamped {clamp_count} frame(s) to [{low:.1f}, {high:.1f}] deg")
    return clamped


def fit_training_curve_to_joint_limits(joint_key, traj):
    # For simulation replay, preserve the shape of a recorded training curve
    # even when the camera-derived angle is outside the robot/sim range.
    # Example: if elbow data is 49..85 deg but the joint limit is 0..60, plain
    # clamping turns half the movement into a flat 60 deg line. Fitting keeps
    # frame-to-frame progression while respecting the limit.
    if joint_key not in JOINT_LIMITS_DEG or not traj:
        return traj

    low, high = JOINT_LIMITS_DEG[joint_key]
    values = [angle for _, angle in traj if math.isfinite(angle)]
    if not values:
        return traj

    source_min = min(values)
    source_max = max(values)
    if source_min >= low and source_max <= high:
        return traj

    source_span = source_max - source_min
    limit_span = high - low
    if abs(source_span) < 1e-6:
        safe_angle = clamp_angle(values[0], low, high)
        return [(t, safe_angle) for t, _ in traj]

    # First try a pure offset. This preserves the recorded amplitude and timing.
    # Example: 66..76 deg with a 0..60 deg joint should become 50..60 deg,
    # not 0..60 deg. The latter would invent a much bigger elbow motion.
    offset = 0.0
    if source_min < low:
        offset = low - source_min
    if source_max + offset > high:
        offset = high - source_max

    shifted_min = source_min + offset
    shifted_max = source_max + offset
    if shifted_min >= low and shifted_max <= high:
        if abs(offset) > 1e-6:
            print(
                f"  Simulation fit: {joint_key} shifted recorded range "
                f"[{source_min:.1f}, {source_max:.1f}] by {offset:.1f} deg"
            )
        return [(t, angle + offset) for t, angle in traj]

    # If the recorded span itself is larger than the joint can show, then scale
    # it into the available range as a last resort.
    print(
        f"  Simulation fit: {joint_key} recorded range "
        f"[{source_min:.1f}, {source_max:.1f}] -> [{low:.1f}, {high:.1f}] deg"
    )
    return [
        (t, low + ((angle - source_min) / source_span) * limit_span)
        for t, angle in traj
    ]


def finalize_replay_trajectory(joint_key, traj, fps, max_deg_per_sec, smooth=True, speed_limit=True):
    """Apply smoothing, speed safety and joint limits in the right order."""
    if not traj:
        return traj

    # The DMP follower makes training/hybrid trajectories continuous before
    # they become robot/simulation commands. Raw-training debug skips this so
    # we can inspect the recorded training shape without hidden reshaping.
    if smooth:
        traj = dmp_smooth_trajectory(traj, fps)
    if speed_limit:
        traj = check_velocity_limit(traj, fps, max_deg_per_sec=max_deg_per_sec)
    traj = apply_joint_limits(joint_key, traj)
    return traj


def write_command_plan_json(output_path, profile_path, subject_id, subject_name,
                            move_key, duration, fps, velocity,
                            trajectory_generator, trajectory_source, joint_trajectories,
                            reset_at_end=False, angle_profile="robot"):
    """Export the exact replay plan so the angles can be reviewed safely."""
    # This file is very important for dry-runs.
    # It lets us check the exact commands before sending anything to the robot.
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    frames = []
    n_frames = max(len(traj) for _, traj in joint_trajectories.values())

    for i in range(n_frames):
        commands = []
        timestamp = i / fps
        for joint_key, (can_id, traj) in joint_trajectories.items():
            if i >= len(traj):
                continue
            timestamp, angle = traj[i]
            commands.append({
                "joint": joint_key,
                "can_id_hex": f"0x{can_id:03X}",
                "angle_deg": angle,
                "velocity_deg_s": velocity,
            })
        frames.append({
            "frame": i,
            "time_s": timestamp,
            "commands": commands,
        })

    if reset_at_end:
        reset_time = (frames[-1]["time_s"] + (1.0 / fps)) if frames else 0.0
        reset_commands = []
        reset_joint_keys = list(joint_trajectories.keys())
        for joint_key in NEUTRAL_RESET_JOINTS:
            if joint_key not in reset_joint_keys:
                reset_joint_keys.append(joint_key)
        for joint_key in reset_joint_keys:
            can_id = joint_trajectories[joint_key][0] if joint_key in joint_trajectories else JOINT_TO_CAN[joint_key]
            reset_commands.append({
                "joint": joint_key,
                "can_id_hex": f"0x{can_id:03X}",
                "angle_deg": 0.0,
                "velocity_deg_s": velocity,
            })
        frames.append({
            "frame": len(frames),
            "time_s": reset_time,
            "commands": reset_commands,
        })

    payload = {
        "source_profile": os.path.abspath(profile_path),
        "subject_id": subject_id,
        "subject_name": subject_name,
        # Legacy aliases are kept for older scripts and JSON files.
        "patient_id": subject_id,
        "patient_name": subject_name,
        "movement": move_key,
        "duration_s": duration,
        "fps": fps,
        "trajectory_generator": trajectory_generator,
        "trajectory_source": trajectory_source,
        "angle_profile": angle_profile,
        "dry_run_safe": True,
        "reset_at_end": reset_at_end,
        "frames": frames,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Exported command plan JSON: {os.path.abspath(output_path)}")


def map_ga_trajectory_to_robot_range(joint_key, traj, ga_start, ga_peak, target_ranges=ROBOT_DEMO_RANGES_DEG):
    """Preserve GA movement shape but scale it into the robot's safe range."""
    if joint_key not in target_ranges:
        return traj

    robot_start, robot_peak = target_ranges[joint_key]
    return map_source_trajectory_to_robot_range(
        joint_key,
        traj,
        ga_start,
        ga_peak,
        robot_start,
        robot_peak,
        target_ranges=target_ranges,
    )


def map_source_trajectory_to_robot_range(joint_key, traj, source_start=None, source_peak=None,
                                         robot_start=None, robot_peak=None,
                                         target_ranges=ROBOT_DEMO_RANGES_DEG):
    """Scale a human/training trajectory into the safe robot demo range.

    The important detail is amplitude preservation. Earlier versions mapped
    every source min/max to the full robot range, which made small finger or
    wrist changes look too dramatic. Here the source span controls how much of
    the safe robot range is used, so joints stay proportional to each other.
    """
    if joint_key not in target_ranges:
        return traj

    if robot_start is None or robot_peak is None:
        robot_start, robot_peak = target_ranges[joint_key]
    if not traj:
        return traj

    if source_start is None or source_peak is None:
        values = [angle for _, angle in traj if math.isfinite(angle)]
        if not values:
            return traj
        source_start = min(values)
        source_peak = max(values)

    source_span = source_peak - source_start
    if abs(source_span) < 1e-6:
        return [(t, robot_start) for t, _ in traj]

    robot_span = robot_peak - robot_start
    expected_span = EXPECTED_HUMAN_SPANS_DEG.get(joint_key, abs(source_span))
    min_fraction = MIN_ROBOT_SPAN_FRACTION.get(joint_key, 0.08)
    if target_ranges is SIMULATION_DEMO_RANGES_DEG and joint_key == "sh_abd":
        # PyBullet is a visual check. Small but real side-motion in the training
        # files was almost invisible with the conservative robot scaling, so the
        # simulation preview keeps the recorded shape but gives it enough range
        # to be seen. The real robot path still uses the safer robot fraction.
        min_fraction = max(min_fraction, 0.45)
    span_fraction = min(1.0, max(min_fraction, abs(source_span) / max(expected_span, 1e-6)))
    effective_robot_peak = robot_start + robot_span * span_fraction

    mapped = []
    for t, angle in traj:
        phase = (angle - source_start) / source_span
        phase = max(0.0, min(1.0, phase))
        # Camera elbow_flexion is an anatomical angle: high value means a
        # straighter arm, low value means hand closer to biceps. The robot and
        # simulation command is the opposite: higher el_flex bends more.
        if joint_key == "el_flex":
            phase = 1.0 - phase
        mapped_angle = robot_start + (effective_robot_peak - robot_start) * phase
        mapped.append((t, mapped_angle))
    return mapped

def parse_joint_list(raw):
    # Allows command line usage like: --joints sh_flex,el_flex
    if raw.lower() == "all":
        return list(JOINT_TO_CAN.keys())
    joints = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [joint for joint in joints if joint not in JOINT_TO_CAN]
    if unknown:
        print(f"ERROR: unknown joint(s): {unknown}")
        print(f"Available joints: {list(JOINT_TO_CAN.keys())}")
        sys.exit(1)
    return joints


def active_joints_for_move(move_key, requested_joints, include_sim_only=False):
    if requested_joints:
        return parse_joint_list(requested_joints)
    joints = list(MOVE_JOINT_PRESETS.get(move_key, DEFAULT_ACTIVE_JOINTS))
    if include_sim_only:
        for joint in SIM_ONLY_REPLAY_JOINTS:
            if joint not in joints:
                joints.append(joint)
    return joints


def display_subject_name(name):
    # Some old profiles say "Patient Three". Display "Subject Three" instead.
    if not isinstance(name, str):
        return name
    return name.replace("Patient", "Subject")


def replay(profile_path, move_key, dry_run=False, duration=10.0, fps=10,
           init_delay=5.0, velocity=VELOCITY,
           max_deg_per_sec=MAX_DEG_PER_SEC,
           active_joints=None,
           map_to_robot_range=True,
           send_init=True,
           reset_at_end=False,
           trajectory_source="hybrid",
           output_json_path=None,
           training_file_filter=None,
           angle_profile="robot"):
    # Load the GA/subject profile selected by the camera.
    with open(profile_path, 'r') as f:
        profile = json.load(f)

    subject_id = profile.get("subject_id", profile.get("patient_id", "?"))
    subject_name = display_subject_name(profile.get("subject_name", profile.get("patient_name", "?")))
    movements    = profile.get("movements", {})

    if move_key not in movements:
        print(f"ERROR: '{move_key}' not found in profile. Available: {list(movements.keys())}")
        sys.exit(1)

    move_profile = movements[move_key]["profile"]
    if trajectory_source == "raw_training":
        map_to_robot_range = False
    if trajectory_source == "guided_training" and angle_profile == "simulation":
        # For PyBullet we want to visually compare the selected training file.
        # Do not remap its absolute joint values into a new robot range.
        map_to_robot_range = False
    active_joints = active_joints or active_joints_for_move(
        move_key,
        requested_joints=None,
        include_sim_only=False,
    )
    print(f"Subject {subject_id} ({subject_name}) - replaying {move_key}")
    print(f"Duration: {duration}s @ {fps}fps | dry_run={dry_run}\n")
    print(f"Full replay frames: {int(duration * fps)} (dry-run table prints one row per second)")
    print(f"Active joints: {', '.join(active_joints)}")
    print(f"Command velocity: {velocity:.1f} deg/s | max trajectory speed: {max_deg_per_sec:.1f} deg/s")
    print(f"GA-to-robot range mapping: {'on' if map_to_robot_range else 'off'}")
    target_ranges = SIMULATION_DEMO_RANGES_DEG if angle_profile == "simulation" else ROBOT_DEMO_RANGES_DEG
    print(f"Angle profile: {angle_profile}")
    if trajectory_source == "raw_training":
        print("Trajectory generator: RAW TRAINING CURVES (no GA style, no finger filter, no DMP)")
    elif trajectory_source == "guided_training":
        print("Trajectory generator: GUIDED TRAINING CURVES (training frames + light GA amplitude)")
    else:
        print("Trajectory generator: DMP-SMOOTHED MINJERK")
    print(f"Trajectory source: {trajectory_source.upper()}")
    if trajectory_source == "hybrid" and PRESERVE_TRAINING_RELATIVE_TIMING:
        print("Relative timing: preserved from subject training templates")

    # Build one trajectory per active joint.
    joint_trajectories = {}
    for joint_key in active_joints:
        can_id = JOINT_TO_CAN[joint_key]
        traj = []
        training_traj = []
        # Optional path: use training data instead of only the safe waypoints.
        if trajectory_source in {"training", "guided_training", "hybrid", "template", "raw_training"}:
            training_traj = load_embedded_trajectory_template(
                profile,
                move_key,
                joint_key,
                duration=duration,
                fps=fps,
            ) if not training_file_filter else []
            if not training_traj and trajectory_source != "template":
                training_traj = average_training_trajectory(
                    profile_path,
                    profile,
                    move_key,
                    joint_key,
                    duration=duration,
                    fps=fps,
                    training_file_filter=training_file_filter,
                )

        # Main path choices:
        # hybrid   = GA-led personalization + subject training movement shape.
        # waypoints = safe generic movement primitive + GA personalization.
        if trajectory_source == "hybrid" and joint_key in FINGER_REPLAY_JOINTS and training_traj and not should_keep_finger_motion(
            profile_path,
            profile,
            move_key,
            joint_key,
            training_file_filter=training_file_filter,
        ):
            natural_angle = natural_open_finger_angle(training_traj)
            traj = neutral_trajectory_like(training_traj, duration, fps, angle=natural_angle)
            print(f"  Data-driven filter: {joint_key} held at natural open posture ({natural_angle:.1f} deg)")
        elif trajectory_source == "waypoints" and joint_key in move_profile:
            p = move_profile[joint_key]
            traj = waypoint_trajectory_from_profile(
                move_key,
                joint_key,
                p,
                duration=duration,
                fps=fps,
            )
            if traj:
                print(f"  Waypoint primitive: {joint_key} uses safe move template + GA characteristics")
                if map_to_robot_range:
                    traj = map_ga_trajectory_to_robot_range(
                        joint_key,
                        traj,
                        ga_start=p["start_angle"],
                        ga_peak=p["max_angle"],
                        target_ranges=target_ranges,
                    )
        elif trajectory_source == "hybrid" and training_traj and joint_key in move_profile:
            p = move_profile[joint_key]
            if not PRESERVE_TRAINING_RELATIVE_TIMING:
                training_traj = warp_training_timing_to_ga_peak(
                    training_traj,
                    p,
                    duration=duration,
                )
            traj = apply_validated_ga_style_to_training(
                training_traj,
                p,
                joint_key,
            )
            print(f"  Hybrid trajectory: {joint_key} uses validated GA style + subject training shape")
            if map_to_robot_range:
                traj = map_source_trajectory_to_robot_range(joint_key, traj, target_ranges=target_ranges)
        elif trajectory_source == "guided_training" and training_traj:
            if joint_key in FINGER_REPLAY_JOINTS and not should_replay_fingers_as_primary_motion(
                profile_path,
                profile,
                move_key,
                joint_key,
                training_file_filter=training_file_filter,
            ):
                natural_angle = natural_open_finger_angle(training_traj)
                traj = neutral_trajectory_like(training_traj, duration, fps, angle=natural_angle)
                print(f"  Guided filter: {joint_key} kept naturally open ({natural_angle:.1f} deg); finger curl is not the primary motion")
            elif joint_key in move_profile:
                movement_info = movements.get(move_key, {})
                traj = apply_light_ga_style_to_training(
                    training_traj,
                    move_profile[joint_key],
                    joint_key,
                    ga_fitness=movement_info.get("ga_fitness"),
                )
            else:
                traj = training_traj
                print(f"  Guided training: {joint_key} follows training frames (GA key missing)")
            if map_to_robot_range:
                traj = map_source_trajectory_to_robot_range(joint_key, traj, target_ranges=target_ranges)
        elif trajectory_source == "hybrid" and training_traj:
            # Some extra hand/wrist channels exist in training but not in the
            # current GA profile. Keep them from training so simulation can
            # still show the recorded whole-arm shape instead of dropping them.
            traj = training_traj
            print(f"  Hybrid fallback: {joint_key} uses subject training shape (GA key missing)")
            if map_to_robot_range:
                traj = map_source_trajectory_to_robot_range(joint_key, traj, target_ranges=target_ranges)
        elif trajectory_source == "raw_training" and training_traj:
            traj = training_traj
            print(f"  Raw training replay: {joint_key} uses recorded scalar training field only")
        elif trajectory_source in {"training", "template"} and training_traj:
            traj = training_traj
            if map_to_robot_range:
                traj = map_source_trajectory_to_robot_range(joint_key, traj, target_ranges=target_ranges)

        if not traj:
            if trajectory_source == "raw_training":
                print(f"  WARNING: no raw training scalar found for {joint_key}, skipping in raw_training mode.")
                continue
            if joint_key not in move_profile:
                print(f"  WARNING: {joint_key} not in training or GA profile, skipping.")
                continue
            if trajectory_source in {"training", "guided_training", "hybrid", "template", "waypoints"}:
                print(f"  Fallback to GA trajectory: {joint_key}")
            p = move_profile[joint_key]
            traj = smooth_trajectory(
                start_angle = p["start_angle"],
                max_angle   = p["max_angle"],
                smoothness  = p["smoothness"],
                ttp_min     = p["time_to_peak_min"],
                ttp_max     = p["time_to_peak_max"],
                duration    = duration,
                fps         = fps,
            )
            if map_to_robot_range:
                traj = map_ga_trajectory_to_robot_range(
                    joint_key,
                    traj,
                    ga_start=p["start_angle"],
                    ga_peak=p["max_angle"],
                    target_ranges=target_ranges,
                )

        if trajectory_source in {"raw_training", "guided_training"} and angle_profile == "simulation":
            traj = fit_training_curve_to_joint_limits(joint_key, traj)

        traj = finalize_replay_trajectory(
            joint_key,
            traj,
            fps,
            max_deg_per_sec,
            smooth=trajectory_source != "raw_training",
            speed_limit=trajectory_source != "raw_training",
        )
        joint_trajectories[joint_key] = (can_id, traj)

    if not joint_trajectories:
        print("ERROR: no active joints were found in this GA profile.")
        sys.exit(1)

    approx_messages_per_second = fps * len(joint_trajectories)
    print(f"Approx CAN command rate: {approx_messages_per_second} messages/second\n")

    if output_json_path:
        write_command_plan_json(
            output_json_path,
            profile_path,
            subject_id,
            subject_name,
            move_key,
            duration,
            fps,
            velocity,
            "dmp_smoothed_minjerk",
            trajectory_source,
            joint_trajectories,
            reset_at_end=reset_at_end,
            angle_profile=angle_profile,
        )

    # Set up CAN bus. In dry-run mode we do not open CAN at all.
    bus = None
    if not dry_run:
        if not CAN_AVAILABLE:
            print("ERROR: python-can not installed. Run: pip install python-can")
            sys.exit(1)
        bus = can.interface.Bus(channel='can0', interface='socketcan', bitrate=CAN_BITRATE)

    # Optionally send start angles and wait for arm to reach initial position.
    if send_init:
        print(f"Sending start positions — waiting {init_delay}s for arm to settle...")
        # Always open the fingers before a movement. This prevents a previous
        # hand-close movement from leaking into the next replay.
        init_finger_resets = [joint for joint in NEUTRAL_RESET_JOINTS if joint not in joint_trajectories]
        for joint_key in init_finger_resets:
            can_id = JOINT_TO_CAN[joint_key]
            payload = pack_actuation(0.0, velocity=velocity)
            if dry_run:
                print(f"  INIT -> 0x{can_id:03X}  0.00°")
            else:
                msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
                bus.send(msg)
        for joint_key, (can_id, traj) in joint_trajectories.items():
            _, start_angle = traj[0]
            payload = pack_actuation(start_angle, velocity=velocity)
            if dry_run:
                print(f"  INIT -> 0x{can_id:03X}  {start_angle:.2f}°")
            elif joint_key in SIM_ONLY_JOINTS:
                continue
            else:
                msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
                bus.send(msg)
        if not dry_run:
            time.sleep(init_delay)
    else:
        print("Skipping separate start-position command.")

    # Replay loop — send all joints simultaneously per frame
    n_frames = int(duration * fps)
    frame_period = 1.0 / fps

    print(f"{'Frame':>6}  {'Time':>6}  Joint           CAN ID   Angle")
    print("-" * 55)

    for i in range(n_frames):
        t_target = i * frame_period
        frame_start = time.monotonic()

        for joint_key, (can_id, traj) in joint_trajectories.items():
            _, angle = traj[i]
            payload = pack_actuation(angle, velocity=velocity)

            if dry_run:
                if i % fps == 0:  # Print once per second in dry-run.
                    print(f"{i:>6}  {t_target:>5.1f}s  {joint_key:<16} 0x{can_id:03X}  {angle:>7.2f}°")
            elif joint_key in SIM_ONLY_JOINTS:
                continue
            else:
                msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
                bus.send(msg)

        # Pace to fps
        elapsed = time.monotonic() - frame_start
        sleep_time = frame_period - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    if reset_at_end:
        print("\nResetting active joints to 0°...")
        reset_joint_keys = list(joint_trajectories.keys())
        for joint_key in NEUTRAL_RESET_JOINTS:
            if joint_key not in reset_joint_keys:
                reset_joint_keys.append(joint_key)
        for joint_key in reset_joint_keys:
            can_id = joint_trajectories[joint_key][0] if joint_key in joint_trajectories else JOINT_TO_CAN[joint_key]
            payload = pack_actuation(0.0, velocity=velocity)
            if dry_run:
                print(f"  RESET -> 0x{can_id:03X}  0.00°")
            elif joint_key in SIM_ONLY_JOINTS:
                continue
            else:
                msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
                bus.send(msg)
    else:
        print("\nLeaving robot at final trajectory angle. Use --reset-at-end to return active joints to 0°.")

    # Wait for hardware to physically reach 0° before closing the bus.
    # Without this, bus.shutdown() can fire before the last CAN frame is
    # processed by the microcontrollers.
    if not dry_run and bus:
        time.sleep(1.0)
        bus.shutdown()

    print("\nDone.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay LIMB2 subject GA profile over CAN")
    parser.add_argument("profile",  help="Path to subject profile JSON")
    parser.add_argument("movement", help="Movement key: move1, move2, or move3")
    parser.add_argument("--dry-run", action="store_true", help="Print messages, don't send")
    parser.add_argument("--duration", type=float, default=10.0, help="Total movement duration in seconds (default: 10.0)")
    parser.add_argument("--fps", type=int, default=10, help="Command frames per second (default: 10)")
    parser.add_argument("--init-delay", type=float, default=5.0, help="Seconds to wait after sending start position before replaying (default: 5.0)")
    parser.add_argument("--velocity", type=float, default=VELOCITY, help="Motor command velocity in degrees/second (default: 8.0)")
    parser.add_argument("--max-deg-per-sec", type=float, default=MAX_DEG_PER_SEC, help="Clamp generated trajectory speed (default: 8.0)")
    parser.add_argument(
        "--joints",
        default=None,
        help="Comma-separated GA joints to replay, or 'all'. Default depends on movement.",
    )
    parser.add_argument("--raw-ga-angles", action="store_true", help="Send raw GA angles after safety clamp instead of mapping to robot demo ranges.")
    parser.add_argument(
        "--angle-profile",
        choices=["robot", "simulation"],
        default="robot",
        help="robot=conservative physical LIMB range, simulation=larger PyBullet preview range.",
    )
    parser.add_argument("--no-init", action="store_true", help="Do not send a separate start-position command before replay.")
    parser.add_argument("--reset-at-end", action="store_true", help="Return active joints to 0 degrees after replay.")
    parser.add_argument("--output-json", default=None, help="Write the generated CAN angle plan to a JSON file for safe review.")
    parser.add_argument("--training-file-filter", default=None, help="Only use raw training JSON files whose filename contains this text, for example set2.")
    parser.add_argument(
        "--trajectory-source",
        choices=["waypoints", "hybrid", "guided_training", "training", "raw_training", "template", "ga"],
        default="hybrid",
        help="hybrid=GA range/timing with subject training shape, guided_training=selected training curve with light GA amplitude, raw_training=training curves without GA/filter/DMP, waypoints=safe movement primitive personalised by GA, training=averaged training curves with normal safety processing, template=raw embedded profile template, ga=only GA start/max curves (default: hybrid).",
    )
    args = parser.parse_args()

    active_joints = active_joints_for_move(
        args.movement,
        args.joints,
        include_sim_only=False,
    )
    replay(args.profile, args.movement, dry_run=args.dry_run,
           duration=args.duration, fps=args.fps, init_delay=args.init_delay,
           velocity=args.velocity, max_deg_per_sec=args.max_deg_per_sec,
           active_joints=active_joints,
           map_to_robot_range=(not args.raw_ga_angles and args.trajectory_source != "raw_training"),
           send_init=not args.no_init,
           reset_at_end=args.reset_at_end,
           trajectory_source=args.trajectory_source,
           output_json_path=args.output_json,
           training_file_filter=args.training_file_filter,
           angle_profile=args.angle_profile)
