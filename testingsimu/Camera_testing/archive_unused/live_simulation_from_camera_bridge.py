import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import deque

import pybullet as p
import pybullet_data

from simulation_from_limb2_commands import (
    SAFE_START_DEG,
    TABLE_START_DEG,
    apply_start_pose,
    build_joint_map,
    command_frame_to_targets,
    first_command_angles_from_plan,
    set_joint_deg,
)


DEFAULT_SELECTION_JSON = (
    "/Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing/"
    "json_files/robot_bridge/latest_limb_selection.json"
)
DEFAULT_REPLAY_PROFILE = "/Users/sarazrno/mediapipe/LIMB2-DVA513/replay_profile.py"
DEFAULT_OUTPUT_JSON = (
    "/Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing/"
    "json_files/robot_command_tests/latest_live_sim_commands.json"
)
DEFAULT_ALLOWED_MOVEMENTS = {"move1", "move2", "move3"}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def selection_signature(selection):
    ga_file = str(selection.get("ga_file") or selection.get("ga_profile") or "")
    return (
        int(selection.get("patient_id") or selection.get("patientId") or -1),
        str(selection.get("movement") or selection.get("movement_name") or ""),
        ga_file.split("#", 1)[0],
    )


def selection_timestamp(selection):
    try:
        return float(selection.get("timestamp_s") or selection.get("timestamp") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def same_selection(a, b):
    return a is not None and b is not None and selection_signature(a) == selection_signature(b)


def profile_from_selection(selection):
    patient_id = int(selection.get("patient_id") or selection.get("patientId") or -1)
    movement = str(selection.get("movement") or selection.get("movement_name") or "move1")
    ga_file = str(selection.get("ga_file") or selection.get("ga_profile") or "")
    profile = ga_file.split("#", 1)[0]

    if not profile or not os.path.exists(profile):
        profile = (
            "/Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing/"
            f"json_files/ga_profiles/patient_{patient_id}_profile.json"
        )
    return patient_id, movement, profile


def allowed_movements_from_arg(raw):
    return {item.strip() for item in raw.split(",") if item.strip()}


def movement_allowed(args, selection):
    _, movement, _ = profile_from_selection(selection)
    return movement in args.allowed_movements


def generate_dmp_plan(args, selection):
    patient_id, movement, profile = profile_from_selection(selection)
    if patient_id <= 0:
        raise ValueError(f"Invalid patient_id from camera selection: {patient_id}")
    if not os.path.exists(profile):
        raise FileNotFoundError(f"Selected GA profile does not exist: {profile}")

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    cmd = [
        sys.executable,
        args.replay_profile,
        profile,
        movement,
        "--dry-run",
        "--duration",
        str(args.duration),
        "--fps",
        str(args.fps),
        "--init-delay",
        "0",
        "--velocity",
        str(args.velocity),
        "--max-deg-per-sec",
        str(args.max_deg_per_sec),
        "--output-json",
        args.output_json,
    ]
    if args.reset_at_end:
        cmd.append("--reset-at-end")
    if args.trajectory_generator:
        cmd += ["--trajectory-generator", args.trajectory_generator]

    subprocess.run(cmd, check=True)
    plan = load_json(args.output_json)
    print(
        f"[LIVE] Camera selected Patient {patient_id} / {movement}. "
        f"Loaded {plan.get('trajectory_generator', args.trajectory_generator)} plan "
        f"with {len(plan.get('frames', []))} frames."
    )
    return plan


def setup_simulation(direct, table_start, simulation_dir=None):
    project_dir = os.path.abspath(simulation_dir) if simulation_dir else os.path.abspath(os.path.dirname(__file__))
    urdf_path = os.path.join(project_dir, "arm", "right_arm.urdf")

    p.connect(p.DIRECT if direct else p.GUI)
    p.setAdditionalSearchPath(project_dir)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, [0, 0, 1.0], useFixedBase=True)

    joints = build_joint_map(robot_id)
    start_pose = TABLE_START_DEG if table_start else SAFE_START_DEG
    apply_start_pose(robot_id, joints, start_pose)

    if not direct:
        p.resetDebugVisualizerCamera(
            cameraDistance=1.0,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.6],
        )

    print("[LIVE] LIMB simulation is running.")
    print(f"[LIVE] Start pose: {'table/seated' if table_start else 'safe default'}")
    print(f"[LIVE] Shoulder outward safety kept: shoulder_z={start_pose['shoulder_z']} deg")
    return robot_id, joints, start_pose


def read_selection_if_available(path):
    if not os.path.exists(path):
        return None
    try:
        return load_json(path)
    except (json.JSONDecodeError, OSError):
        return None


def current_signature(path):
    selection = read_selection_if_available(path)
    if not selection:
        return None, None
    return selection_signature(selection), selection


def step_idle(args):
    if not p.isConnected():
        return
    p.stepSimulation()
    if not args.direct:
        time.sleep(1.0 / 240.0)


def apply_targets(args, robot_id, joints, targets):
    for joint_name, angle_deg in targets.items():
        set_joint_deg(
            robot_id,
            joints,
            joint_name,
            angle_deg,
            hard_sync=args.hard_sync,
        )


def queue_selection_if_new(args, queue, selection):
    if not selection:
        return
    if not movement_allowed(args, selection):
        _, movement, _ = profile_from_selection(selection)
        print(f"[QUEUE] Ignoring {movement}; allowed movements: {', '.join(sorted(args.allowed_movements))}")
        return
    if queue and same_selection(queue[-1], selection):
        return
    queue.append(selection)
    patient_id, movement, _ = profile_from_selection(selection)
    print(f"[QUEUE] Next after current replay: Patient {patient_id} / {movement}")


def replay_plan_live(args, robot_id, joints, plan, active_signature, queued_selections):
    frames = plan.get("frames", [])
    if not frames:
        return active_signature

    previous_time = 0.0
    check_every = max(1, int(240 * args.poll_seconds))
    first_command_angles = first_command_angles_from_plan(frames)

    first_targets = command_frame_to_targets(
        frames[0],
        start_pose=args.start_pose,
        first_command_angles=first_command_angles,
        relative_to_start=args.table_start,
    )
    apply_targets(args, robot_id, joints, first_targets)
    for _ in range(int(240 * args.start_settle_seconds)):
        if not p.isConnected():
            break
        p.stepSimulation()
        if not args.direct:
            time.sleep(1.0 / 240.0)

    for frame in frames:
        new_signature, _ = current_signature(args.selection_json)
        if new_signature and new_signature != active_signature:
            _, new_selection = current_signature(args.selection_json)
            queue_selection_if_new(args, queued_selections, new_selection)

        frame_time = float(frame.get("time_s", previous_time))
        wait_time = max(0.0, frame_time - previous_time) / max(args.playback_speed, 0.01)
        previous_time = frame_time

        targets = command_frame_to_targets(
            frame,
            start_pose=args.start_pose,
            first_command_angles=first_command_angles,
            relative_to_start=args.table_start,
        )
        apply_targets(args, robot_id, joints, targets)

        steps = max(1, int(wait_time * 240))
        for i in range(steps):
            if not p.isConnected():
                return active_signature
            p.stepSimulation()
            if not args.direct:
                time.sleep(1.0 / 240.0)
            if i % check_every == 0:
                new_signature, new_selection = current_signature(args.selection_json)
                if new_signature and new_signature != active_signature:
                    queue_selection_if_new(args, queued_selections, new_selection)

    return active_signature


def main():
    parser = argparse.ArgumentParser(
        description="Live bridge: camera selection JSON -> DMP command plan -> PyBullet LIMB simulation."
    )
    parser.add_argument("--selection-json", default=DEFAULT_SELECTION_JSON)
    parser.add_argument("--simulation-dir", default="/Users/sarazrno/LIMB-HT25/LIMB Simulation")
    parser.add_argument("--replay-profile", default=DEFAULT_REPLAY_PROFILE)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--velocity", type=float, default=20.0)
    parser.add_argument("--max-deg-per-sec", type=float, default=25.0)
    parser.add_argument("--trajectory-generator", choices=["smoothstep", "dmp"], default="smoothstep")
    parser.add_argument("--allowed-movements", default="move1,move2,move3")
    parser.add_argument("--reset-at-end", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--playback-speed", type=float, default=1.0)
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument(
        "--same-move-replay-cooldown",
        type=float,
        default=999999.0,
        help="Replay same patient/movement again when camera timestamp advances after this many seconds.",
    )
    parser.add_argument(
        "--table-start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use seated/table start pose and apply DMP commands as offsets from it.",
    )
    parser.add_argument("--start-settle-seconds", type=float, default=0.35)
    parser.add_argument("--hard-sync", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--once", action="store_true", help="Replay one camera selection and exit, useful for tests.")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    args.allowed_movements = allowed_movements_from_arg(args.allowed_movements)

    if not os.path.exists(args.replay_profile):
        raise FileNotFoundError(f"Missing replay profile script: {args.replay_profile}")

    robot_id, joints, start_pose = setup_simulation(args.direct, args.table_start, args.simulation_dir)
    args.start_pose = start_pose
    active_signature = None
    active_plan = None
    last_played_signature = None
    last_played_selection_time = -1.0
    queued_selections = deque(maxlen=6)
    last_ignored_signature = None

    try:
        while p.isConnected():
            if queued_selections:
                selection = queued_selections.popleft()
                signature = selection_signature(selection)
            else:
                signature, selection = current_signature(args.selection_json)
            if not signature:
                print(f"[LIVE] Waiting for camera selection: {args.selection_json}")
                for _ in range(int(240 * 1.0)):
                    step_idle(args)
                continue
            if not movement_allowed(args, selection):
                _, movement, _ = profile_from_selection(selection)
                if signature != last_ignored_signature:
                    print(f"[LIVE] Ignoring {movement}; allowed movements: {', '.join(sorted(args.allowed_movements))}")
                    last_ignored_signature = signature
                if args.once:
                    return
                for _ in range(int(240 * args.poll_seconds)):
                    step_idle(args)
                continue
            last_ignored_signature = None

            if signature != active_signature:
                try:
                    active_plan = generate_dmp_plan(args, selection)
                    active_signature = signature
                    last_played_signature = None
                    last_played_selection_time = -1.0
                except Exception as exc:
                    print(f"[WARN] Could not generate DMP plan yet: {exc}")
                    for _ in range(int(240 * 1.0)):
                        step_idle(args)
                    continue

            current_selection_time = selection_timestamp(selection)
            should_replay_same_move = (
                active_signature == last_played_signature
                and current_selection_time > last_played_selection_time + args.same_move_replay_cooldown
            )

            if active_signature != last_played_signature or should_replay_same_move:
                result_signature = replay_plan_live(
                    args,
                    robot_id,
                    joints,
                    active_plan,
                    active_signature,
                    queued_selections,
                )
                last_played_signature = active_signature
                last_played_selection_time = current_selection_time
                if args.once:
                    return

            # Hold final pose while waiting for the camera to choose a different movement.
            for _ in range(int(240 * args.poll_seconds)):
                step_idle(args)
    finally:
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
