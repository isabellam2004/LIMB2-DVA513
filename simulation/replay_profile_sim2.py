"""
replay_profile.py
-----------------
Replays a LIMB2 subject profile JSON as message actuation messages.
"""

import argparse
import json
import math
import struct
import time
import sys
import socket

# ---------------------------------------------------------------------------
# actuation message IDs (from message_ids.md)
# ---------------------------------------------------------------------------
MESSAGE_IDS = {
    "sh_flex":    0x220,  # Shoulder up/down
    "sh_abd":     0x221,  # Shoulder left/right
    "el_flex":    0x240,  # Elbow up/down
    "wr_pron":    0x260,  # Lower arm rotation
    "thumb":      0x261,
    "index":      0x262,
    "middle":     0x263,
    "ring":       0x264,
    "pinky":      0x265,
}

# ---------------------------------------------------------------------------
# MAPPA ROBOTLEDER TILL JSON-PROFILENS NYCKLAR (ÅTERSTÄLLD)
# ---------------------------------------------------------------------------
GA_MAP = {
    "sh_flex": "shoulder_flexion",
    "sh_abd":  "shoulder_abduction",
    "el_flex": "elbow_flexion",
}

def replay(profile_path, move_key, dry_run=False, duration=7.0, fps=50):
    """
    Reads actutations from profile_path for move_key, streams them via UDP,
    and then smoothly returns the arm and hand to the default starting position.
    """
    print(f"Loading profile: {profile_path} for movement: {move_key}")
    try:
        with open(profile_path, 'r') as f:
            profile = json.load(f)
    except Exception as e:
        print(f"Error loading JSON profile: {e}")
        return

    # Sätt upp UDP-socket för simulatorn
    UDP_IP = "127.0.0.1"
    UDP_PORT = 5005
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    joint_trajectories = {}

    movements = profile.get("movements", {})
    movement = movements.get(move_key, {})
    if not movement:
        print(f"Movement '{move_key}' not found in profile.")
        return

    movement_profile = movement.get("profile", {})
    if not movement_profile:
        print(f"No 'profile' section found inside movement '{move_key}'.")
        return

    # Standard-startposition (Rakt ut i mitten)
    target_start_angles = {
        "sh_flex": 0.0,
        "sh_abd": 0.0,
        "el_flex": 0.0,
        "wr_pron": 0.0,
        "thumb": 0.0,
        "index": 0.0,
        "middle": 0.0,
        "ring": 0.0,
        "pinky": 0.0
    }

    # Denna håller koll på exakt var rörelsen slutar
    last_angles = target_start_angles.copy()

    # Loopa igenom alla leder som sändaren stödjer
    for joint_name, msg_id in MESSAGE_IDS.items():
        joint_data = movement_profile.get(joint_name)
        if not joint_data:
            continue
            
        trajectory = joint_data.get("trajectory", [])
        
        # SÄKRING FÖR ER PROFIL: Om trajectory saknas, bygg rampen manuellt här
        if not trajectory and "start_angle" in joint_data and "max_angle" in joint_data:
            start_ang = joint_data["start_angle"]
            max_ang = joint_data["max_angle"]
            steps = int(duration * fps)
            
            # Generera rampen
            trajectory = []
            for t in range(steps + 1):
                alpha = t / steps
                current_val = start_ang + (max_ang - start_ang) * alpha
                trajectory.append([t / fps, current_val])
        
        if trajectory:
            joint_trajectories[joint_name] = (msg_id, trajectory)
            # KORRIGERING: Spara det FAKTISKA slutvärdet (max_angle) från profilen!
            last_angles[joint_name] = trajectory[-1][1]

    if not joint_trajectories:
        print(f"No valid data found for movement '{move_key}'.")
        return

    # =======================================================================
    # STAG 1: KÖR PATIENTENS RÖRELSE
    # =======================================================================
    frame_count = max(len(traj) for _, traj in joint_trajectories.values())
    frame_period = 1.0 / fps

    print(f"Starting playback: {frame_count} frames...")

    for i in range(frame_count):
        for joint, (msg_id, traj) in joint_trajectories.items():
            idx = min(i, len(traj) - 1)
            angle = traj[idx][1]
            
            msg = f"{joint} 0x{msg_id:03X} {angle:.2f}"
            if not dry_run:
                sock.sendto(msg.encode('utf-8'), (UDP_IP, UDP_PORT))
            else:
                print(msg)
        time.sleep(frame_period)
        
    print("Movement playback completed.")

    # =======================================================================
    # STAG 2: MJUK ÅTERGÅNG TILL GRUNDPOS POSITION (90, 0, 0...)
    # =======================================================================
    print("Returning smoothly to start position...")
    
    return_duration = 3.0   # Återgången tar 3 sekunder
    return_steps = int(return_duration * fps)
    return_period = 1.0 / fps

    for step in range(return_steps + 1):
        alpha = step / return_steps
        # Cosinus-smoothing för mjuk start och mjukt stopp
        smooth_alpha = (1.0 - math.cos(alpha * math.pi)) / 2.0
        
        for joint, msg_id in MESSAGE_IDS.items():
            start_pos = last_angles[joint]       # Startar från max_angle där vi slutade
            end_pos = target_start_angles[joint] # Går till 90.0 (sh_flex) eller 0.0 (övriga)
            
            current_angle = start_pos + (end_pos - start_pos) * smooth_alpha
            
            msg = f"{joint} 0x{msg_id:03X} {current_angle:.2f}"
            if not dry_run:
                sock.sendto(msg.encode('utf-8'), (UDP_IP, UDP_PORT))
            else:
                print(msg)
                
        time.sleep(return_period)

    # =======================================================================
    # STAG 3: STABILISERING (Håll kvar signalen i 1 sekund)
    # =======================================================================
    print("Holding start position...")
    for _ in range(int(1.0 * fps)):
        for joint, msg_id in MESSAGE_IDS.items():
            msg = f"{joint} 0x{msg_id:03X} {target_start_angles[joint]:.2f}"
            if not dry_run:
                sock.sendto(msg.encode('utf-8'), (UDP_IP, UDP_PORT))
            else:
                print(msg)
        time.sleep(return_period)

    print("Back at start position. Ready for next movement command.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay LIMB2 GA profile over message")
    parser.add_argument("profile",  help="Path to patient profile JSON")
    parser.add_argument("movement", help="Movement key: move1, move2, or move3")
    parser.add_argument("--dry-run", action="store_true", help="Print messages, don't send")
    parser.add_argument("--duration", type=float, default=7.0, help="Total movement duration in seconds (default: 7.0)")
    parser.add_argument("--fps", type=int, default=50, help="Frames per second (default: 50)")
    args = parser.parse_args()

    replay(args.profile, args.movement, dry_run=args.dry_run, duration=args.duration, fps=args.fps)
