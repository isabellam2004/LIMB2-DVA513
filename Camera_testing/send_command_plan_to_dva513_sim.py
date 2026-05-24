#!/usr/bin/env python3
"""
send_command_plan_to_dva513_sim.py
----------------------------------
Sends the latest Camera_testing command-plan JSON to the DVA513 PyBullet
simulation over UDP.

The simulation listens for simple text messages:
    joint_name 0xCAN_ID angle_deg

This mirrors the working replay_profile_sim2.py approach from
/Users/sarazrno/LIMB2-DVA513/simulation, but it reuses the live camera output
instead of a separate GA profile reader.
"""

import argparse
import json
import socket
import time
from pathlib import Path


DEFAULT_PLAN = (
    Path(__file__).resolve().parent
    / "json_files"
    / "robot_command_tests"
    / "latest_live_queue_commands.json"
)

DEFAULT_CAN_IDS = {
    "sh_flex": "0x220",
    "sh_abd": "0x221",
    "el_flex": "0x240",
    "wr_pron": "0x260",
    "wr_flex": "0x000",
    "wr_dev": "0x000",
    "thumb_MCP": "0x261",
    "index_MCP": "0x262",
    "middle_MCP": "0x263",
    "ring_MCP": "0x264",
    "pinky_MCP": "0x265",
}

FINGER_JOINTS = ["thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP"]


def minjerk(x):
    x = max(0.0, min(1.0, x))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def load_plan(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def command_to_message(joint, angle):
    if not joint:
        return None

    can_id = DEFAULT_CAN_IDS.get(joint, "0x000")
    return f"{joint} {can_id} {angle:.2f}"


def mirror_left_recording_to_right_sim(joint, angle):
    # Camera/training tracks the left arm, while the DVA513 PyBullet model is a
    # right arm. Flexion and finger closing stay the same, but side movement and
    # rotations need mirrored signs so the simulation moves like the recorded
    # left arm instead of the opposite right-arm direction.
    if joint in {"sh_abd", "wr_pron", "wr_dev"}:
        return -angle
    return angle


def frame_command_map(frame):
    return {
        command.get("joint"): float(command.get("angle_deg", 0.0))
        for command in frame.get("commands", [])
        if command.get("joint")
    }


def is_reset_frame(frame):
    commands = frame_command_map(frame)
    return bool(commands) and all(abs(angle) <= 1e-6 for angle in commands.values())


def with_open_fingers(commands):
    # The hand in the simulation can otherwise stay curled from the previous
    # movement. Send all finger joints to zero whenever we reset or start a
    # movement that does not explicitly control the fingers.
    out = dict(commands)
    for joint in FINGER_JOINTS:
        out.setdefault(joint, 0.0)
    return out


def normalized_motion(frames, preferred_joint):
    # Preserve the subject/GA timing if that joint exists. If not, use a safe
    # minimum-jerk movement primitive for the simulation preview.
    values = []
    for frame in frames:
        commands = frame_command_map(frame)
        if preferred_joint in commands:
            values.append(commands[preferred_joint])

    if len(values) >= 2 and max(values) - min(values) > 1e-3:
        lo, hi = min(values), max(values)
        out = []
        value_index = 0
        for frame in frames:
            commands = frame_command_map(frame)
            if preferred_joint in commands:
                value = commands[preferred_joint]
                value_index += 1
            else:
                value = values[min(value_index, len(values) - 1)]
            out.append((value - lo) / (hi - lo))
        return out

    n = max(1, len(frames) - 1)
    return [minjerk(i / n) for i in range(len(frames))]


def adapted_sim_commands(plan, frame_index, frame):
    # Do not invent simulator-only motion here. The command plan already comes
    # from the subject's GA profile plus training-derived movement features.
    # Sending it directly keeps the simulation faithful to the recorded data.
    return frame_command_map(frame)


def send_plan(path: Path, host: str, port: int, speed: float, hold_end: float, dry_run: bool, raw: bool, mirror_left_to_right: bool):
    plan = load_plan(path)
    frames = plan.get("frames", [])
    if not frames:
        raise ValueError(f"No frames found in command plan: {path}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    previous_time = 0.0
    speed = max(speed, 0.01)

    print(
        f"[SIM-UDP] Sending Subject {plan.get('subject_id', plan.get('patient_id'))} / "
        f"{plan.get('movement')} to {host}:{port}"
    )
    print(f"[SIM-UDP] Command JSON: {path}")
    if mirror_left_to_right:
        print("[SIM-UDP] Mirroring left-arm recording to right-arm simulation.")

    for frame_index, frame in enumerate(frames):
        frame_time = float(frame.get("time_s", previous_time))
        wait_time = max(0.0, frame_time - previous_time) / speed
        previous_time = frame_time
        if wait_time > 0:
            time.sleep(wait_time)

        sim_commands = frame_command_map(frame) if raw else adapted_sim_commands(plan, frame_index, frame)
        for joint, angle in sim_commands.items():
            if mirror_left_to_right:
                angle = mirror_left_recording_to_right_sim(joint, angle)
            msg = command_to_message(joint, angle)
            if not msg:
                continue
            if dry_run:
                print(msg)
            else:
                sock.sendto(msg.encode("utf-8"), (host, port))

    if hold_end > 0:
        time.sleep(hold_end)

    print("[SIM-UDP] Done.")


def main():
    parser = argparse.ArgumentParser(description="Send Camera_testing command JSON to DVA513 simulation over UDP.")
    parser.add_argument("command_json", nargs="?", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--hold-end", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Send raw command JSON angles instead of DVA513 demo mapping.")
    parser.add_argument("--no-mirror-left-to-right", action="store_true", help="Disable sign mirroring from left-arm camera data to the right-arm PyBullet model.")
    parser.add_argument("--table-start", action="store_true", help="Accepted for compatibility; DVA513 sim owns its start pose.")
    args = parser.parse_args()

    send_plan(
        args.command_json,
        args.host,
        args.port,
        args.speed,
        args.hold_end,
        args.dry_run,
        args.raw,
        mirror_left_to_right=not args.no_mirror_left_to_right,
    )


if __name__ == "__main__":
    main()
