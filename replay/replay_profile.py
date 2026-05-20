# /// script
# dependencies = ["python-can"]
# ///

"""
replay_profile.py
-----------------
Replays a LIMB2 patient profile JSON as CAN actuation messages.

Usage:
    uv run replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]
    python replay_profile.py <profile.json> <move1|move2|move3> [--dry-run]

Requirements:
    uv run replay_profile.py  (auto-installs dependencies)
    -- or --
    pip install python-can

The CAN interface (can0) must already be up via the setup script.
Use --dry-run to print messages without sending, useful for testing.
"""

import argparse
import json
import math
import struct
import time
import sys

try:
    import can
    CAN_AVAILABLE = True
except ImportError:
    CAN_AVAILABLE = False

# ---------------------------------------------------------------------------
# CAN actuation message IDs (from message_ids.md)
# ---------------------------------------------------------------------------
CAN_IDS = {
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
    "sh_flex":    CAN_IDS["sh_flex"],
    "sh_abd":     CAN_IDS["sh_abd"],
    "el_flex":    CAN_IDS["el_flex"],
    "wr_pron":    CAN_IDS["wr_pron"],
    "thumb_MCP":  CAN_IDS["thumb"],
    "index_MCP":  CAN_IDS["index"],
    "middle_MCP": CAN_IDS["middle"],
    "ring_MCP":   CAN_IDS["ring"],
    "pinky_MCP":  CAN_IDS["pinky"],
}

# ---------------------------------------------------------------------------
# Trajectory generation
# ---------------------------------------------------------------------------

def smooth_trajectory(start_angle, max_angle, smoothness, ttp_min, ttp_max,
                       duration, fps=50):
    """
    Generate a time series of angles for one joint.

    Uses a smoothstep-based interpolation:
      - Rises from start_angle to max_angle, peaking at ttp (midpoint of window)
      - Then returns back toward start_angle (rehab movement = go and return)
      - smoothness [0,1] controls how sigmoid vs linear the curve is

    Returns list of (timestamp_s, angle_deg) tuples.
    """
    n_frames = int(duration * fps)
    ttp = (ttp_min + ttp_max) / 2.0  # Use midpoint of ttp window
    trajectory = []

    for i in range(n_frames):
        t = i / fps  # Current time in seconds

        # Normalised position in [0, 1] relative to ttp
        if t <= ttp:
            u = t / ttp if ttp > 0 else 1.0
        else:
            u = 1.0 - (t - ttp) / (duration - ttp) if duration > ttp else 0.0

        u = max(0.0, min(1.0, u))

        # Blend between linear (smoothness=0) and smoothstep (smoothness=1)
        u_smooth = u * u * (3 - 2 * u)  # Classic smoothstep
        u_blend = (1 - smoothness) * u + smoothness * u_smooth

        angle = start_angle + (max_angle - start_angle) * u_blend
        trajectory.append((t, angle))

    return trajectory

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VELOCITY          = 20.0   # deg/s — matches hardware team's working script
MAX_DEG_PER_SEC   = 22.0   # hardware safety limit
CAN_BITRATE       = 1000000  # 1 Mbit/s — matches agx_setup_can.sh

# ---------------------------------------------------------------------------
# CAN message packing (from message_data_layout.md)
# Motor actuation: little-endian float angle + little-endian float velocity
# ---------------------------------------------------------------------------

def pack_actuation(angle_deg, velocity=VELOCITY):
    """Pack angle and velocity into 8-byte CAN payload."""
    return struct.pack('<ff', float(angle_deg), float(velocity))


def check_velocity_limit(traj, fps):
    """
    Validates that no frame-to-frame angular change exceeds MAX_DEG_PER_SEC.
    Clamps trajectory if needed and warns.
    Returns corrected trajectory.
    """
    corrected = [traj[0]]
    max_delta = MAX_DEG_PER_SEC / fps  # max degrees per frame

    for i in range(1, len(traj)):
        t_prev, a_prev = corrected[-1]
        t_curr, a_curr = traj[i]
        delta = a_curr - a_prev

        if abs(delta) > max_delta:
            a_curr = a_prev + math.copysign(max_delta, delta)
            print(f"  WARNING: velocity limit hit at frame {i} — clamped to {a_curr:.2f}°")

        corrected.append((t_curr, a_curr))

    return corrected

# ---------------------------------------------------------------------------
# Main replay logic
# ---------------------------------------------------------------------------

def replay(profile_path, move_key, dry_run=False, duration=7.0, fps=50, init_delay=10.0):
    with open(profile_path, 'r') as f:
        profile = json.load(f)

    patient_id   = profile.get("patient_id", "?")
    patient_name = profile.get("patient_name", "?")
    movements    = profile.get("movements", {})

    if move_key not in movements:
        print(f"ERROR: '{move_key}' not found in profile. Available: {list(movements.keys())}")
        sys.exit(1)

    move_profile = movements[move_key]["profile"]
    print(f"Patient {patient_id} ({patient_name}) — replaying {move_key}")
    print(f"Duration: {duration}s @ {fps}fps | dry_run={dry_run}\n")

    # Build per-joint trajectories
    joint_trajectories = {}
    for joint_key, can_id in JOINT_TO_CAN.items():
        if joint_key not in move_profile:
            print(f"  WARNING: {joint_key} not in profile, skipping.")
            continue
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
        traj = check_velocity_limit(traj, fps)
        joint_trajectories[joint_key] = (can_id, traj)

    # Set up CAN bus
    bus = None
    if not dry_run:
        if not CAN_AVAILABLE:
            print("ERROR: python-can not installed. Run: pip install python-can")
            sys.exit(1)
        bus = can.interface.Bus(channel='can0', interface='socketcan', bitrate=CAN_BITRATE)

    # Send start angles and wait for arm to reach initial position
    print(f"Sending start positions — waiting {init_delay}s for arm to settle...")
    for joint_key, (can_id, traj) in joint_trajectories.items():
        _, start_angle = traj[0]
        payload = pack_actuation(start_angle)
        if dry_run:
            print(f"  INIT -> 0x{can_id:03X}  {start_angle:.2f}°")
        else:
            msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
            bus.send(msg)
    if not dry_run:
        time.sleep(init_delay)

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
            payload = pack_actuation(angle)

            if dry_run:
                if i % fps == 0:  # Print once per second in dry-run
                    print(f"{i:>6}  {t_target:>5.1f}s  {joint_key:<16} 0x{can_id:03X}  {angle:>7.2f}°")
            else:
                msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
                bus.send(msg)

        # Pace to fps
        elapsed = time.monotonic() - frame_start
        sleep_time = frame_period - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    # Reset all joints to 0
    print("\nResetting all joints to 0°...")
    for joint_key, (can_id, _) in joint_trajectories.items():
        payload = pack_actuation(0.0)
        if dry_run:
            print(f"  RESET -> 0x{can_id:03X}  0.00°")
        else:
            msg = can.Message(arbitration_id=can_id, data=payload, is_extended_id=False)
            bus.send(msg)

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
    parser = argparse.ArgumentParser(description="Replay LIMB2 GA profile over CAN")
    parser.add_argument("profile",  help="Path to patient profile JSON")
    parser.add_argument("movement", help="Movement key: move1, move2, or move3")
    parser.add_argument("--dry-run", action="store_true", help="Print messages, don't send")
    parser.add_argument("--duration", type=float, default=7.0, help="Total movement duration in seconds (default: 7.0)")
    parser.add_argument("--fps", type=int, default=50, help="Frames per second (default: 50)")
    parser.add_argument("--init-delay", type=float, default=10.0, help="Seconds to wait after sending start position before replaying (default: 10.0)")
    args = parser.parse_args()

    replay(args.profile, args.movement, dry_run=args.dry_run,
           duration=args.duration, fps=args.fps, init_delay=args.init_delay)
