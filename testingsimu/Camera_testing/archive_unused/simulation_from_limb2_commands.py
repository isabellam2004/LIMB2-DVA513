import argparse
import glob
import json
import math
import os
import time

import pybullet as p
import pybullet_data


SAFE_START_DEG = {
    # LIMB starts slightly away from the body for safety. Keep that offset.
    "shoulder_y": 5.0,
    "shoulder_z": 20.0,
    "elbow_x": -10.0,
}

TABLE_START_DEG = {
    # Seated/table pose for demos: arm starts supported forward instead of
    # hanging from the shoulder. Keep shoulder_z outward for LIMB safety.
    "shoulder_y": 45.0,
    "shoulder_z": 20.0,
    "elbow_x": -65.0,
}

SIM_JOINT_LIMITS_DEG = {
    "shoulder_x": (-120.0, 40.0),
    "shoulder_y": (-85.0, 150.0),
    "shoulder_z": (-95.0, 50.0),
    "elbow_x": (-90.0, 0.0),
    "elbow_y": (-90.0, 90.0),
}

JOINT_COMMAND_MAP = {
    "sh_flex": ("shoulder_y", 1.0),
    "sh_abd": ("shoulder_z", 1.0),
    # Simulation elbow flexion bends in the negative direction.
    "el_flex": ("elbow_x", -1.0),
}

URDF_TO_SIM_JOINT = {
    "jRightShoulder_rotx": "shoulder_x",
    "jRightShoulder_roty": "shoulder_y",
    "jRightShoulder_rotz": "shoulder_z",
    "jRightElbow_roty": "elbow_x",
    "jRightElbow_rotz": "elbow_y",
}


def latest_command_plan():
    pattern = (
        "/Users/sarazrno/mediapipe/LIMB2-DVA513/Camera_testing/"
        "json_files/robot_command_tests/*_dmp_commands.json"
    )
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No DMP command JSON found with pattern: {pattern}")
    return max(matches, key=os.path.getmtime)


def load_plan(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_joint_map(robot_id):
    joints = {}
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        urdf_name = info[1].decode("utf-8")
        if urdf_name in URDF_TO_SIM_JOINT:
            joints[URDF_TO_SIM_JOINT[urdf_name]] = i
    return joints


def set_joint_deg(robot_id, joints, logical_name, angle_deg, force=260.0, hard_sync=False):
    if logical_name not in joints:
        return
    if logical_name in SIM_JOINT_LIMITS_DEG:
        low, high = SIM_JOINT_LIMITS_DEG[logical_name]
        angle_deg = max(low, min(high, angle_deg))
    if hard_sync:
        p.resetJointState(robot_id, joints[logical_name], math.radians(angle_deg))
    p.setJointMotorControl2(
        robot_id,
        joints[logical_name],
        p.POSITION_CONTROL,
        targetPosition=math.radians(angle_deg),
        force=force,
        positionGain=0.22,
        velocityGain=1.0,
    )


def apply_start_pose(robot_id, joints, start_pose):
    for joint_name, angle_deg in start_pose.items():
        if joint_name in joints:
            p.resetJointState(robot_id, joints[joint_name], math.radians(angle_deg))
        set_joint_deg(robot_id, joints, joint_name, angle_deg)
    # Lock unused axes so the simulated arm does not drift.
    if "shoulder_x" in joints:
        p.resetJointState(robot_id, joints["shoulder_x"], 0.0)
    if "elbow_y" in joints:
        p.resetJointState(robot_id, joints["elbow_y"], 0.0)
    set_joint_deg(robot_id, joints, "shoulder_x", 0.0)
    set_joint_deg(robot_id, joints, "elbow_y", 0.0)


def apply_safe_start(robot_id, joints):
    apply_start_pose(robot_id, joints, SAFE_START_DEG)


def command_frame_to_targets(frame, start_pose=None, first_command_angles=None, relative_to_start=False):
    start_pose = start_pose or SAFE_START_DEG
    targets = dict(start_pose)
    for command in frame.get("commands", []):
        joint = command.get("joint")
        if joint not in JOINT_COMMAND_MAP:
            continue
        sim_joint, sign = JOINT_COMMAND_MAP[joint]
        angle = float(command.get("angle_deg", 0.0))
        if relative_to_start and first_command_angles and joint in first_command_angles:
            angle -= first_command_angles[joint]
            targets[sim_joint] = start_pose.get(sim_joint, 0.0) + sign * angle
        else:
            targets[sim_joint] = sign * angle
    return targets


def first_command_angles_from_plan(frames):
    first_angles = {}
    for frame in frames:
        for command in frame.get("commands", []):
            joint = command.get("joint")
            if joint and joint not in first_angles:
                first_angles[joint] = float(command.get("angle_deg", 0.0))
        if first_angles:
            return first_angles
    return first_angles


def main():
    parser = argparse.ArgumentParser(
        description="Replay LIMB2 DMP command JSON in the LIMB-HT25 PyBullet simulation."
    )
    parser.add_argument(
        "command_json",
        nargs="?",
        default=None,
        help="Path to *_dmp_commands.json. Defaults to latest generated LIMB2 command plan.",
    )
    parser.add_argument("--direct", action="store_true", help="Run without GUI for quick syntax/runtime checks.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--hold-end", type=float, default=2.0, help="Seconds to hold final pose.")
    parser.add_argument(
        "--table-start",
        action="store_true",
        help="Start in a seated/table pose and replay DMP angles as offsets from that pose.",
    )
    args = parser.parse_args()

    command_path = args.command_json or latest_command_plan()
    plan = load_plan(command_path)
    frames = plan.get("frames", [])
    if not frames:
        raise ValueError(f"No frames found in command plan: {command_path}")

    project_dir = os.path.abspath(os.path.dirname(__file__))
    urdf_path = os.path.join(project_dir, "arm", "right_arm.urdf")

    client_mode = p.DIRECT if args.direct else p.GUI
    p.connect(client_mode)
    p.setAdditionalSearchPath(project_dir)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, [0, 0, 1.0], useFixedBase=True)

    joints = build_joint_map(robot_id)
    start_pose = TABLE_START_DEG if args.table_start else SAFE_START_DEG
    apply_start_pose(robot_id, joints, start_pose)
    first_command_angles = first_command_angles_from_plan(frames)

    title = (
        f"LIMB2 sim replay: patient {plan.get('patient_id')} / "
        f"{plan.get('movement')} / {plan.get('trajectory_generator')}"
    )
    print(title)
    print(f"Command JSON: {command_path}")
    print(f"Start pose: {'table/seated' if args.table_start else 'safe default'}")
    print(f"Shoulder outward safety kept: shoulder_z={start_pose['shoulder_z']} deg")

    if not args.direct:
        p.resetDebugVisualizerCamera(
            cameraDistance=1.0,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.6],
        )

    previous_time = 0.0
    for frame in frames:
        frame_time = float(frame.get("time_s", previous_time))
        wait_time = max(0.0, frame_time - previous_time) / max(args.speed, 0.01)
        previous_time = frame_time

        targets = command_frame_to_targets(
            frame,
            start_pose=start_pose,
            first_command_angles=first_command_angles,
            relative_to_start=args.table_start,
        )
        for joint_name, angle_deg in targets.items():
            set_joint_deg(robot_id, joints, joint_name, angle_deg)

        for _ in range(max(1, int(wait_time * 240))):
            p.stepSimulation()
            if not args.direct:
                time.sleep(1.0 / 240.0)

    end_steps = int(max(0.0, args.hold_end) * 240)
    for _ in range(end_steps):
        p.stepSimulation()
        if not args.direct:
            time.sleep(1.0 / 240.0)

    p.disconnect()


if __name__ == "__main__":
    main()
