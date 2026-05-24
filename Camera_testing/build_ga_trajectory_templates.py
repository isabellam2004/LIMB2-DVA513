#!/usr/bin/env python3
"""
Attach averaged per-frame training trajectories to LIMB GA subject profiles.

The MATLAB GA profile stores optimized summary features:
start_angle, max_angle, smoothness, time_to_peak_min, time_to_peak_max.
Those are useful, but they are not a movement sequence. This script adds
trajectory_templates so replay can use the real recorded phase/shape while
still scaling it with the GA range.
"""

import argparse
import json
import math
import os
import re
from pathlib import Path


TRAINING_FIELD_BY_JOINT = {
    # These are the training features we can extract for each replay joint.
    "sh_flex": "shoulder_flexion",
    "sh_abd": "shoulder_abduction",
    "el_flex": "elbow_flexion",
    "wr_pron": "wrist_twist",
    "thumb_MCP": "finger_curl",
    "index_MCP": "finger_curl",
    "middle_MCP": "finger_curl",
    "ring_MCP": "finger_curl",
    "pinky_MCP": "finger_curl",
}


def point_valid(point):
    # Depth z=0 means the camera did not get a real 3D point.
    return isinstance(point, dict) and point.get("valid", True) and point.get("z", 0) not in (0, None)


def angle_between_three_points(p1, p2, p3):
    # Calculate the angle at p2 using three 3D landmark points.
    va = (p1["x"] - p2["x"], p1["y"] - p2["y"], p1["z"] - p2["z"])
    vb = (p3["x"] - p2["x"], p3["y"] - p2["y"], p3["z"] - p2["z"])
    dot = sum(a * b for a, b in zip(va, vb))
    mag_a = math.sqrt(sum(a * a for a in va))
    mag_b = math.sqrt(sum(b * b for b in vb))
    if mag_a <= 1e-6 or mag_b <= 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (mag_a * mag_b)))))


def calculate_finger_curl(hand_landmarks):
    # Estimate average finger bend from the hand landmark chain.
    finger_joints = [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    curls = []
    for ids in finger_joints:
        if len(hand_landmarks) <= ids[-1]:
            continue
        if not all(point_valid(hand_landmarks[i]) for i in ids):
            continue
        angle = angle_between_three_points(hand_landmarks[ids[0]], hand_landmarks[ids[1]], hand_landmarks[ids[2]])
        if angle is not None:
            curls.append(max(0.0, min(180.0, 180.0 - angle)))
    return sum(curls) / len(curls) if curls else None


def calculate_wrist_twist_proxy(hand_landmarks):
    # Approximate wrist rotation using the index-to-pinky line across the palm.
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
    return abs(math.degrees(math.atan2(dy, dx))) % 180.0


def named_arm_point(row, wanted_name):
    # Older training files save shoulder/elbow/wrist inside arm_landmarks_3d.
    for item in row.get("arm_landmarks_3d") or []:
        if item.get("name") == wanted_name and point_valid(item):
            return item
    return None


def calculate_shoulder_abduction_proxy(row):
    # Approximate shoulder side movement from the shoulder->elbow vector.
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
    # First try to read a saved value. If it is missing, calculate it.
    value = row.get(field)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    hand_landmarks = row.get("hand_landmarks_3d") or []
    if field == "finger_curl":
        return calculate_finger_curl(hand_landmarks)
    if field == "wrist_twist":
        return calculate_wrist_twist_proxy(hand_landmarks)
    if field == "shoulder_abduction":
        return calculate_shoulder_abduction_proxy(row)
    return None


def resample_series(times, values, sample_count):
    # Convert every recording to the same number of samples.
    # This makes averaging possible even if recordings have different lengths.
    if len(values) < 3:
        return []
    start = times[0]
    end = times[-1]
    span = max(end - start, 1e-6)
    normalized = [max(0.0, min(1.0, (t - start) / span)) for t in times]
    output = []
    cursor = 0
    for i in range(sample_count):
        u = i / max(1, sample_count - 1)
        while cursor < len(normalized) - 2 and normalized[cursor + 1] < u:
            cursor += 1
        u0 = normalized[cursor]
        u1 = normalized[cursor + 1]
        v0 = values[cursor]
        v1 = values[cursor + 1]
        alpha = 0.0 if abs(u1 - u0) <= 1e-6 else (u - u0) / (u1 - u0)
        output.append(v0 + (v1 - v0) * alpha)
    return output


def infer_patient_id(profile_path, profile):
    # Old file names still use "patient", so we keep supporting that format.
    patient_id = profile.get("subject_id", profile.get("patient_id"))
    if isinstance(patient_id, int):
        return patient_id
    match = re.search(r"patient_(\d+)", profile_path.name)
    return int(match.group(1)) if match else None


def training_dir_for_profile(profile_path):
    parent = profile_path.resolve().parent
    return parent.parent if parent.name == "ga_profiles" else parent


def find_training_files(training_dir, patient_id, movement):
    # Find all training recordings for one subject and one movement.
    prefix = f"patient_{patient_id}_{movement}_"
    return sorted(
        path for path in training_dir.glob(f"{prefix}*.json")
        if "partial" not in path.name and path.is_file()
    )


def average_template(files, field, sample_count):
    # Load every recording, resample it, and average it into one template curve.
    resampled = []
    for path in files:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        times = []
        values = []
        for row in rows:
            t = row.get("time")
            value = value_from_training_row(row, field)
            if isinstance(t, (int, float)) and value is not None and math.isfinite(value):
                times.append(float(t))
                values.append(float(value))
        series = resample_series(times, values, sample_count)
        if series:
            resampled.append(series)
    if not resampled:
        return [], 0
    samples = [
        sum(series[i] for series in resampled) / len(resampled)
        for i in range(sample_count)
    ]
    return samples, len(resampled)


def attach_templates(profile_path, output_path, sample_count):
    # Open one GA profile and add trajectory_templates under each movement.
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    patient_id = infer_patient_id(profile_path, profile)
    if patient_id is None:
        raise ValueError(f"Cannot infer subject id from {profile_path}")
    profile.setdefault("subject_id", patient_id)
    if "patient_name" in profile:
        profile.setdefault("subject_name", str(profile["patient_name"]).replace("Patient", "Subject"))

    training_dir = training_dir_for_profile(profile_path)
    movements = profile.get("movements") or {}
    for movement, movement_block in movements.items():
        files = find_training_files(training_dir, patient_id, movement)
        templates = {}
        for joint, field in TRAINING_FIELD_BY_JOINT.items():
            samples, recordings_used = average_template(files, field, sample_count)
            if not samples:
                continue
            templates[joint] = {
                "source": "averaged_training_json",
                "field": field,
                "sample_count": sample_count,
                "recordings_used": recordings_used,
                "samples": [round(v, 4) for v in samples],
            }
        movement_block["trajectory_templates"] = templates
        print(f"{profile_path.name} {movement}: attached {len(templates)} joint templates from {len(files)} files")

    output_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


def main():
    # Example:
    # python3 build_ga_trajectory_templates.py json_files/ga_profiles/patient_3_profile.json --in-place
    parser = argparse.ArgumentParser(description="Attach averaged training trajectories to LIMB GA profiles.")
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--in-place", action="store_true")
    args = parser.parse_args()

    for profile_path in args.profiles:
        output_path = profile_path if args.in_place else profile_path.with_name(profile_path.stem + "_with_templates.json")
        attach_templates(profile_path, output_path, args.samples)


if __name__ == "__main__":
    main()
