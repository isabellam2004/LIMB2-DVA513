"""
replay_profile.py
-----------------
Replays a LIMB2 subject profile JSON as CAN actuation messages.

Usage:
    uv run replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]
    python replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]

Use --dry-run to print messages without sending, useful for testing.
"""

import argparse
import json
import math
import time
import sys

# ---------------------------------------------------------------------------
# CAN actuation message IDs (from message_ids.md)
# ---------------------------------------------------------------------------
JSON_IDS = {
    "sh_flex":    0x220,  # Shoulder up/down
    "sh_abd":     0x221,  # Shoulder left/right
    "el_flex":    0x240,  # Elbow up/down
    # 0x241 = upper arm rotation stepper — not in GA profile, skipped
    "wr_pron":    0x260,  # Lower arm rotation
    "thumb":      0x261,
    "index":      0x262,
    "middle":     0x263,
    "ring":       0x264,
    "pinky":      0x265,
}

# Map GA profile joint keys to CAN IDs.
# Fingers: each has MCP and PIP in the profile; we send MCP as the primary
# finger angle (most significant joint for gross movement).
JOINT_TO_CAN = {
    "sh_flex":    JSON_IDS["sh_flex"],
    "sh_abd":     JSON_IDS["sh_abd"],
    "el_flex":    JSON_IDS["el_flex"],
    "wr_pron":    JSON_IDS["wr_pron"],
    "thumb_MCP":  JSON_IDS["thumb"],
    "index_MCP":  JSON_IDS["index"],
    "middle_MCP": JSON_IDS["middle"],
    "ring_MCP":   JSON_IDS["ring"],
    "pinky_MCP":  JSON_IDS["pinky"],
}

# ---------------------------------------------------------------------------
# Angle extraction
# ---------------------------------------------------------------------------

def extract_angle(frame, joint):
    if joint == "el_flex":
        return frame["elbow_flexion"]
    if joint == "sh_flex":
        return frame["shoulder_flexion"]
    return None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VELOCITY          = 20.0   # deg/s — matches hardware team's working script
MAX_DEG_PER_SEC   = 22.0   # hardware safety limit

# ---------------------------------------------------------------------------
# Main replay logic
# ---------------------------------------------------------------------------

def replay(profile_path, move_key, subject_id, dry_run=False, duration=7.0, fps=50, init_delay=10.0):
    with open(profile_path, "r") as f:
        data = json.load(f)

    # ---- HANDLE TIME SERIES FORMAT ----
    if isinstance(data, list):
        frames = data
        profile = None
    else:
        print("ERROR: Expected time-series JSON (list of frames)")
        sys.exit(1)
    
    print(f"subject {subject_id} — replaying {move_key}", file=sys.stderr)
    print(f"Duration: {duration}s @ {fps}fps | dry_run={dry_run}\n", file=sys.stderr)

    # Build per-joint trajectories
    joint_trajectories = {}

    for joint in JOINT_TO_CAN.keys():
        traj = []
        
        for f in frames:
            angle = extract_angle(f, joint)
            if angle is None:
                continue
            traj.append((f["time"], angle))

        if len(traj) > 1:
            joint_trajectories[joint] = (JOINT_TO_CAN[joint], traj)

    # Send start angles and wait for arm to reach initial position
    print(f"Sending start positions — waiting {init_delay}s for arm to settle...", file=sys.stderr)
    for joint_key, (json_id, traj) in joint_trajectories.items():
        _, start_angle = traj[0]
        message = json.dumps({
            "type": "init",
            "subject_id": subject_id,
            "movement": move_key,
            "json_id": json_id,
            "joint": joint_key,
            "angle": round(start_angle, 2),
            "velocity": VELOCITY,
            "time_sent": time.time()
        })
        print(message, flush=True)
    if not dry_run:
        time.sleep(init_delay)

    # Replay loop — send all joints simultaneously per frame
    frame_period = 1.0 / fps

    min_len = min(len(traj) for _, traj in joint_trajectories.values())

    for i in range(min_len):
        frame_start = time.monotonic()

        t_target = i * frame_period

        for joint_key, (json_id, traj) in joint_trajectories.items():
            t, angle = traj[i]

            message = {
                "type": "frame",
                "subject_id": subject_id,
                "movement": move_key,
                "frame": i,
                "timestamp": t_target,
                "joint": joint_key,
                "json_id": f"0x{json_id:03X}",
                "angle_deg": round(angle, 2),
                "velocity_deg_s": VELOCITY,
                "time_sent": time.time()
            }

            print(json.dumps(message), flush=True)

        elapsed = time.monotonic() - frame_start
        sleep_time = frame_period - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)

    # Reset all joints to 0
    for joint_key, (json_id, _) in joint_trajectories.items():
        message = json.dumps({
            "type": "reset",
            "subject_id": subject_id,
            "movement": move_key,
            "json_id": json_id,
            "joint": joint_key,
            "angle": 0.0,
            "velocity": VELOCITY,
            "time_sent": time.time()
        })

        print(message, flush=True)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay LIMB2 GA profile over JSON message")
    parser.add_argument("profile",  help="Path to subject profile JSON")
    parser.add_argument("movement", help="Movement key: move1, move2, or move3")
    parser.add_argument("subjectID", help="The subject ID: 1, 2, 3, ...")
    parser.add_argument("--dry-run", action="store_true", help="Print messages, don't send")
    parser.add_argument("--duration", type=float, default=7.0, help="Total movement duration in seconds (default: 7.0)")
    parser.add_argument("--fps", type=int, default=50, help="Frames per second (default: 50)")
    parser.add_argument("--init-delay", type=float, default=10.0, help="Seconds to wait after sending start position before replaying (default: 10.0)")
    args = parser.parse_args()

    replay(args.profile, args.movement, args.subjectID, dry_run=args.dry_run,
           duration=args.duration, fps=args.fps, init_delay=args.init_delay)
