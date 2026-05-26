#!/usr/bin/env python3
"""
send_command_plan_to_ht25_sim.py
----------------------------------
Sends the latest Camera_testing command-plan JSON to the HT25 PyBullet
simulation over UDP.

The simulation listens for simple text messages:
    joint_name 0xCAN_ID angle_deg

This reuses the live camera/replay output instead of a separate GA profile
reader.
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
SIM_WRIST_LIMIT_DEG = 60.0
SIM_FINGER_LIMIT_DEG = 60.0

# Do not inject simulator-only wrist helpers for HT25.
# In the HT25 receiver, wr_pron and wr_flex both target wrist_x, so adding
# wr_flex=0.0 after wr_pron cancels the visible wrist rotation.
SIM_ONLY_WRIST_HELPERS = []


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def unwrap_degrees(value, reference):
    """Return value adjusted by +/-360 so it is closest to reference."""
    while value - reference > 180.0:
        value -= 360.0
    while value - reference < -180.0:
        value += 360.0
    return value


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
    # Camera/training tracks the left arm, while the HT25 PyBullet model is a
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


def with_neutral_wrist_helpers(commands):
    # HT25 fix: do not add wr_flex=0 or wr_dev=0 here.
    # wr_pron is the replay wrist-rotation signal. The HT25 simulation maps
    # wr_pron to the same wrist_x joint as Q/D. If we append wr_flex=0 after it,
    # the receiver immediately resets wrist_x and the hand looks like it never
    # rotated.
    return dict(commands)


def normalized_motion(frames, preferred_joint):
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
    # Data-preserving HT25 mapping.
    # Do not hardcode motion per movement here. The command JSON should decide
    # how the robot moves. This function only fixes angle wrap for wr_pron so a
    # +179/-179 style recording does not create a fake sudden snap.
    commands = frame_command_map(frame)
    frames = plan.get("frames", [])
    out = dict(commands)

    if "wr_pron" in out and frames:
        # Keep the absolute palm orientation. For move3 this means if the
        # recording says the palm is turned left, the simulation receives that
        # same absolute wr_pron value. Do NOT subtract the first frame.
        reference = frame_command_map(frames[0]).get("wr_pron", out["wr_pron"])
        out["wr_pron"] = clamp(unwrap_degrees(out["wr_pron"], reference), -90.0, 90.0)

    return out


def relative_to_first_frame(commands, first_commands):
    # The camera stores angles in the camera/world coordinate system. For the
    # PyBullet preview we want each replay to start from the simulation's
    # neutral pose, then show the recorded movement as a delta from frame 0.
    out = {}
    for joint, angle in commands.items():
        if joint in first_commands:
            out[joint] = angle - first_commands[joint]
        else:
            out[joint] = angle
    return out


def compute_simulation_wrist_maps(plan):
    frames = plan.get("frames", [])
    values_by_joint = {"wr_pron": [], "wr_flex": [], "wr_dev": []}
    for frame_index, frame in enumerate(frames):
        commands = adapted_sim_commands(plan, frame_index, frame)
        for joint in values_by_joint:
            if joint in commands:
                # Keep the sign. Mapping abs(values) destroys left/right wrist
                # direction and can turn a smooth twist into a clipped jump.
                values_by_joint[joint].append(commands[joint])

    maps = {}
    for joint, values in values_by_joint.items():
        if not values:
            continue
        lo = min(values)
        hi = max(values)
        span = hi - lo
        if lo >= -SIM_WRIST_LIMIT_DEG and hi <= SIM_WRIST_LIMIT_DEG:
            # Already visible and safe. Do not amplify it to the full range,
            # because that makes small wrist changes look like a new movement.
            continue
        if span <= 2.0 * SIM_WRIST_LIMIT_DEG:
            offset = 0.0
            if lo < -SIM_WRIST_LIMIT_DEG:
                offset = -SIM_WRIST_LIMIT_DEG - lo
            if hi + offset > SIM_WRIST_LIMIT_DEG:
                offset = SIM_WRIST_LIMIT_DEG - hi
            maps[joint] = ("shift", offset)
            continue
        maps[joint] = ("range", lo, hi)
    return maps


def clamp_simulation_commands(commands, wrist_maps=None):
    # Keep the PyBullet preview inside the same safe ranges as the HT25
    # controls. This is especially important after neutral-start conversion,
    # because a recorded wrist twist can cross the +/-180 wrap point and create
    # a huge visual jump if we do not clamp it for the simulator.
    out = dict(commands)
    for joint in ("wr_pron", "wr_flex", "wr_dev"):
        if joint in out:
            if wrist_maps and joint in wrist_maps:
                mode = wrist_maps[joint][0]
                if mode == "range":
                    _, lo, hi = wrist_maps[joint]
                    span = max(hi - lo, 1e-6)
                    out[joint] = -SIM_WRIST_LIMIT_DEG + ((out[joint] - lo) / span) * (2.0 * SIM_WRIST_LIMIT_DEG)
                elif mode == "shift":
                    _, offset = wrist_maps[joint]
                    out[joint] += offset
                elif mode == "scale":
                    _, scale = wrist_maps[joint]
                    out[joint] *= scale
            out[joint] = clamp(out[joint], -SIM_WRIST_LIMIT_DEG, SIM_WRIST_LIMIT_DEG)
    for joint in FINGER_JOINTS:
        if joint in out:
            out[joint] = clamp(out[joint], 0.0, SIM_FINGER_LIMIT_DEG)
    return out


def send_udp_commands(sock, commands, host, port, dry_run, mirror_left_to_right):
    for joint, angle in commands.items():
        if mirror_left_to_right:
            angle = mirror_left_recording_to_right_sim(joint, angle)

        msg = command_to_message(joint, angle)
        if not msg:
            continue

        if dry_run:
            print(msg)
        else:
            sock.sendto(msg.encode("utf-8"), (host, port))


def send_plan(path: Path, host: str, port: int, speed: float, start_hold: float,
              hold_end: float, dry_run: bool, raw: bool, mirror_left_to_right: bool,
              neutral_start: bool):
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
    else:
        print("[SIM-UDP] No mirror: sending recorded joint signs directly to the right-arm simulation.")

    print("[SIM-UDP] HT25 mode: not injecting wr_flex/wr_dev zero helpers, so wr_pron is not cancelled.")
    print("[SIM-UDP] HT25 data-preserving mode: no sh_abd amplification and no move-specific remap.")
    if neutral_start:
        print("[SIM-UDP] HT25 neutral-start mode: every joint starts at 0°, then replays recorded delta from first frame.")
    else:
        print("[SIM-UDP] HT25 absolute-start mode: sending command angles directly.")

    wrist_maps = compute_simulation_wrist_maps(plan)
    for joint, wrist_map in sorted(wrist_maps.items()):
        if wrist_map[0] == "range":
            _, lo, hi = wrist_map
            print(f"[SIM-UDP] Mapping {joint} recorded range [{lo:.1f}, {hi:.1f}] into +/-{SIM_WRIST_LIMIT_DEG:.0f} deg.")
        elif wrist_map[0] == "shift":
            _, offset = wrist_map
            print(f"[SIM-UDP] Shifting {joint} by {offset:.1f} deg to fit +/-{SIM_WRIST_LIMIT_DEG:.0f} deg without changing amplitude.")
        else:
            _, scale = wrist_map
            print(f"[SIM-UDP] Scaling {joint} by {scale:.2f} so the whole curve fits +/-{SIM_WRIST_LIMIT_DEG:.0f} deg.")

    first_commands = adapted_sim_commands(plan, 0, frames[0])
    first_pose_commands = (
        relative_to_first_frame(first_commands, first_commands)
        if neutral_start
        else first_commands
    )
    first_pose_commands = clamp_simulation_commands(first_pose_commands, wrist_maps)

    if first_pose_commands and start_hold > 0:
        print(f"[SIM-UDP] Holding first pose for {start_hold:.1f}s before replay.")
        hold_until = time.monotonic() + start_hold

        while time.monotonic() < hold_until:
            send_udp_commands(sock, first_pose_commands, host, port, dry_run, mirror_left_to_right)
            time.sleep(0.05)

    for frame_index, frame in enumerate(frames):
        frame_time = float(frame.get("time_s", previous_time))
        wait_time = max(0.0, frame_time - previous_time) / speed
        previous_time = frame_time

        if wait_time > 0:
            time.sleep(wait_time)

        sim_commands = adapted_sim_commands(plan, frame_index, frame)
        if neutral_start:
            sim_commands = relative_to_first_frame(sim_commands, first_commands)
        sim_commands = clamp_simulation_commands(sim_commands, wrist_maps)
        send_udp_commands(sock, sim_commands, host, port, dry_run, mirror_left_to_right)

    if hold_end > 0:
        time.sleep(hold_end)

    print("[SIM-UDP] Done.")


def main():
    parser = argparse.ArgumentParser(description="Send Camera_testing command JSON to HT25 simulation over UDP.")
    parser.add_argument("command_json", nargs="?", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--start-hold", type=float, default=0.8)
    parser.add_argument("--hold-end", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--mirror-left-to-right", action="store_true")
    parser.add_argument(
        "--no-mirror-left-to-right",
        action="store_true",
        help="Compatibility flag. No-mirror is now the default for the HT25 right-arm simulation.",
    )
    parser.add_argument(
        "--neutral-start",
        action="store_true",
        help="Start every joint at 0 and replay deltas from the first frame. Useful only for special debugging.",
    )
    parser.add_argument(
        "--absolute-start",
        action="store_true",
        help="Compatibility flag. Absolute-start is now the default.",
    )
    parser.add_argument("--table-start", action="store_true")
    args = parser.parse_args()

    send_plan(
        args.command_json,
        args.host,
        args.port,
        args.speed,
        args.start_hold,
        args.hold_end,
        args.dry_run,
        args.raw,
        mirror_left_to_right=args.mirror_left_to_right and not args.no_mirror_left_to_right,
        neutral_start=args.neutral_start and not args.absolute_start,
    )


if __name__ == "__main__":
    main()
