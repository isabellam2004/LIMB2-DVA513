#!/usr/bin/env python3
"""
live_camera_to_dva513_sim.py
----------------------------
Reads Camera_testing/json_files/robot_bridge/latest_live_state.json and sends
continuous UDP commands to the DVA513 PyBullet simulation.

This is intentionally not GA/replay. It is a live "puppeting" test path:
camera arm/hand estimates -> simple safe simulation angles.
"""

import argparse
import json
import math
import socket
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_STATE_JSON = SCRIPT_DIR / "json_files" / "robot_bridge" / "latest_live_state.json"

CAN_IDS = {
    "sh_flex": "0x220",
    "sh_abd": "0x221",
    "el_flex": "0x240",
    "wr_pron": "0x260",
    "thumb_MCP": "0x261",
    "index_MCP": "0x262",
    "middle_MCP": "0x263",
    "ring_MCP": "0x264",
    "pinky_MCP": "0x265",
}

FINGER_JOINTS = ["thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP"]


def clamp(value, low, high):
    return max(low, min(high, value))


def load_json(path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def smooth(previous, target, alpha):
    if previous is None:
        return target
    return previous + (target - previous) * alpha


def send(sock, host, port, joint, angle):
    msg = f"{joint} {CAN_IDS.get(joint, '0x000')} {angle:.2f}"
    sock.sendto(msg.encode("utf-8"), (host, port))


def main():
    parser = argparse.ArgumentParser(description="Live camera state -> DVA513 simulation UDP bridge.")
    parser.add_argument("--state-json", type=Path, default=DEFAULT_STATE_JSON)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--alpha", type=float, default=0.35, help="Smoothing alpha, 0..1.")
    parser.add_argument("--finger-scale", type=float, default=1.0)
    parser.add_argument("--wrist-scale", type=float, default=2.5)
    parser.add_argument("--side-scale", type=float, default=0.45)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    period = 1.0 / max(args.hz, 1.0)
    last_timestamp = None
    wrist_baseline = None
    smoothed = {}

    print(f"[LIVE-SIM] Watching {args.state_json}")
    print(f"[LIVE-SIM] Sending UDP to {args.host}:{args.port}")

    while True:
        start = time.monotonic()
        state = load_json(args.state_json)
        if not state:
            time.sleep(period)
            continue

        timestamp = state.get("timestamp_s")
        if timestamp == last_timestamp:
            time.sleep(period)
            continue
        last_timestamp = timestamp

        elbow_angle = float(state.get("elbow_flexion", 180.0))
        shoulder_angle = float(state.get("shoulder_flexion", 0.0))
        shoulder_abduction = float(state.get("shoulder_abduction", 0.0))
        finger_curl = float(state.get("finger_curl", 0.0))
        wrist_twist = float(state.get("wrist_twist", 0.0))
        hand_valid = bool(state.get("hand_valid", False))

        if wrist_baseline is None and hand_valid:
            wrist_baseline = wrist_twist
        if wrist_baseline is None:
            wrist_baseline = wrist_twist

        # MediaPipe elbow angle is usually large when straight and smaller when
        # bent. The simulator expects a positive "bend amount" over UDP, then
        # simTestDVA513 maps it to its negative elbow_x internally.
        elbow_cmd = clamp(180.0 - elbow_angle, 0.0, 85.0)
        shoulder_cmd = clamp((shoulder_angle - 25.0) * 0.35 + 8.0, 0.0, 35.0)
        shoulder_side_cmd = clamp(shoulder_abduction * args.side_scale, -35.0, 35.0)
        wrist_cmd = clamp((wrist_twist - wrist_baseline) * args.wrist_scale, -85.0, 85.0)
        finger_cmd = clamp(finger_curl * args.finger_scale, 0.0, 65.0) if hand_valid else 0.0

        targets = {
            "sh_flex": shoulder_cmd,
            "sh_abd": shoulder_side_cmd,
            "el_flex": elbow_cmd,
            "wr_pron": wrist_cmd,
        }
        for joint in FINGER_JOINTS:
            targets[joint] = finger_cmd

        for joint, target in targets.items():
            smoothed[joint] = smooth(smoothed.get(joint), target, clamp(args.alpha, 0.01, 1.0))
            send(sock, args.host, args.port, joint, smoothed[joint])

        elapsed = time.monotonic() - start
        if elapsed < period:
            time.sleep(period - elapsed)


if __name__ == "__main__":
    main()
