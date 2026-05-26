import pybullet as p
import pybullet_data
import time
import os
import math
import pygame
import tkinter as tk
import argparse
import socket
import threading
from arm_kinamatics import calculer_angles_triangle, is_reachable
from Sensors_Calculations.sensor_logic import ArmController

# --- Runtime options ---
_arg_parser = argparse.ArgumentParser(add_help=True)
_arg_parser.add_argument("--no-sensors", action="store_true", help="Disable Tkinter sensor dashboard.")
_arg_parser.add_argument("--udp-camera", action="store_true", help="Listen for replay UDP joint commands on port 5005.")
_arg_parser.add_argument("--udp-port", type=int, default=5005)
_arg_parser.add_argument("--control-source", choices=["pygame", "pybullet", "both"], default="both")
SIM_ARGS, _UNKNOWN_ARGS = _arg_parser.parse_known_args()

# Replay calibration:
# The URDF's raw 0,0,0 pose is not the same as the seated/table pose used in
# the camera recordings. These offsets define what a replay command of 0 deg
# should mean visually in the simulation. Keyboard control still uses raw
# relative movement; this only affects UDP replay from the camera/GA pipeline.
REPLAY_ZERO_SHOULDER_Y_DEG = float(os.environ.get("LIMB_SIM_ZERO_SH_Y", "-8.0"))
REPLAY_ZERO_ELBOW_X_DEG = float(os.environ.get("LIMB_SIM_ZERO_EL_X", "-18.0"))
REPLAY_ZERO_WRIST_X_DEG = float(os.environ.get("LIMB_SIM_ZERO_WR_X", "-45.0"))
REPLAY_ZERO_WRIST_Z_DEG = float(os.environ.get("LIMB_SIM_ZERO_WR_Z", "0.0"))

# --- Utility functions for angles ---
def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))

def deg_to_rad(deg: float) -> float:
    return deg * math.pi / 180.0

def rad_to_deg(rad: float) -> float:
    return rad * 180.0 / math.pi

# --- "Brain" Classes (LimbArm) ---
class Shoulder:
    """Shoulder Joint 3-DoF"""
    def __init__(self):
        self.angle_x = 0.0
        self.angle_y = 0.0
        self.angle_z = 0.0
        self.min_angle_x = -120
        self.max_angle_x = 40
        self.min_angle_y = -85
        self.max_angle_y = 150.0
        self.min_angle_z = -95
        self.max_angle_z = 50

class Elbow:
    """Elbow Joint 2-DoF"""
    def __init__(self):
        self.angle_x = 0.0
        self.angle_y = 0.0
        self.min_angle_x = -90.0
        self.max_angle_x = 0.0
        self.min_angle_y = -90.0
        self.max_angle_y = 90.0
        
class Wrist:
    """Wrist Joint 2-DoF"""
    def __init__(self):
        self.angle_x = 0.0
        self.angle_z = 0.0
        self.min_angle_x = -70.0
        self.max_angle_x = 80.0
        self.min_angle_z = -20.0
        self.max_angle_z = 45.0

class AngleSmoother:
    def __init__(self, start_value, max_speed=2.0):
        self.current_value = start_value
        self.max_speed = max_speed

    def update(self, target):
        diff = target - self.current_value
        step = max(-self.max_speed, min(self.max_speed, diff))
        self.current_value += step
        return self.current_value

class Hand:
    """Manages the 4 long fingers (Index, Middle, Ring, Pinky)"""
    def __init__(self):
        self.curl = 0.0
        self.min_curl = 0.0
        self.max_curl = 1.5

        self.easteregg = False
        self.gesture_progress = 0.0

class LimbArm:
    """The complete 'Brain' of the arm"""
    def __init__(self):
        self.shoulder = Shoulder()
        self.elbow = Elbow()
        self.wrist = Wrist()
        self.hand = Hand()

def set_shoulder(arm, x: float = None, y: float = None, z: float = None, mode: str = "abs") -> None:
    if x is not None:
        target = (arm.shoulder.angle_x + x) if mode == "rel" else x
        arm.shoulder.angle_x = clamp(target, arm.shoulder.min_angle_x, arm.shoulder.max_angle_x)
    if y is not None:
        target = (arm.shoulder.angle_y + y) if mode == "rel" else y
        arm.shoulder.angle_y = clamp(target, arm.shoulder.min_angle_y, arm.shoulder.max_angle_y)
    if z is not None:
        target = (arm.shoulder.angle_z + z) if mode == "rel" else z
        arm.shoulder.angle_z = clamp(target, arm.shoulder.min_angle_z, arm.shoulder.max_angle_z)

def set_elbow(arm, x: float = None, y: float = None, mode: str = "abs") -> None:
    if x is not None:
        target = (arm.elbow.angle_x + x) if mode == "rel" else x
        arm.elbow.angle_x = clamp(target, arm.elbow.min_angle_x, arm.elbow.max_angle_x)
    if y is not None:
        target = (arm.elbow.angle_y + y) if mode == "rel" else y
        arm.elbow.angle_y = clamp(target, arm.elbow.min_angle_y, arm.elbow.max_angle_y)

def set_wrist(arm, x: float = None, z: float = None, mode: str = "abs") -> None:
    if x is not None:
        target = (arm.wrist.angle_x + x) if mode == "rel" else x
        arm.wrist.angle_x = clamp(target, arm.wrist.min_angle_x, arm.wrist.max_angle_x)
    if z is not None:
        target = (arm.wrist.angle_z + z) if mode == "rel" else z
        arm.wrist.angle_z = clamp(target, arm.wrist.min_angle_z, arm.wrist.max_angle_z)

def apply_replay_joint(arm, joint_key: str, angle_deg: float) -> None:
    try:
        angle_deg = float(angle_deg)
    except Exception:
        return

    if joint_key == "sh_flex":
        set_shoulder(arm, y=REPLAY_ZERO_SHOULDER_Y_DEG - clamp(angle_deg, 0.0, 80.0), mode="abs")
    elif joint_key == "sh_abd":
        set_shoulder(arm, x=clamp(angle_deg, -45.0, 45.0), mode="abs")
    elif joint_key == "sh_rot":
        set_shoulder(arm, z=clamp(angle_deg, -60.0, 60.0), mode="abs")
    elif joint_key == "el_flex":
        set_elbow(arm, x=REPLAY_ZERO_ELBOW_X_DEG - clamp(angle_deg, 0.0, 60.0), mode="abs")
    elif joint_key == "wr_pron":
        # The model's raw wrist_x=0 points the palm sideways. Offset replay
        # zero so move1 starts closer to a palm-down/table posture.
        set_wrist(arm, x=REPLAY_ZERO_WRIST_X_DEG + clamp(angle_deg, -60.0, 60.0), mode="abs")
    elif joint_key in {"wr_flex", "wrist_flex"}:
        set_wrist(arm, x=REPLAY_ZERO_WRIST_X_DEG + angle_deg, mode="abs")
    elif joint_key in {"wr_dev", "wrist_dev"}:
        set_wrist(arm, z=REPLAY_ZERO_WRIST_Z_DEG + angle_deg, mode="abs")
    # --- FIX: Lyssnar endast på pekfingrets stängning för att undvika hoppigt beteende ---
    elif joint_key == "index_MCP":
        arm.hand.curl = clamp(angle_deg / 40.0, 0.0, 1.5)

def get_angles_deg(arm):
    return {
        "shoulder_x": arm.shoulder.angle_x,
        "shoulder_y": arm.shoulder.angle_y,
        "shoulder_z": arm.shoulder.angle_z,
        "elbow_x": arm.elbow.angle_x,
        "elbow_y": arm.elbow.angle_y,
        "wrist_x": arm.wrist.angle_x,
        "wrist_z": arm.wrist.angle_z,
    }

def get_angles_rad(arm):
    degs = get_angles_deg(arm)
    angles_rad = {k: deg_to_rad(v) for k, v in degs.items()}
    
    normal_value = arm.hand.curl
    mix = arm.hand.gesture_progress
    fingers = ["index", "middle", "ring", "pinky"]

    for d in fingers:
        if d == "middle":
            insult_target = -0.5
        else:
            insult_target = 1.5
            
        local_curl = (normal_value * (1 - mix)) + (insult_target * mix)

        if d in ["ring", "pinky"]:
            angles_rad[f"{d}_1"] = local_curl - 1.4
        else:
            angles_rad[f"{d}_1"] = local_curl

        angles_rad[f"{d}_2"] = local_curl
        
        if d not in ["index", "middle"] or mix > 0:
             angles_rad[f"{d}_3"] = local_curl
            
    return angles_rad

def sync_to_pybullet(arm, body_id, joint_name_to_index, client=None, use_motors=True):
    cli = client if client is not None else p
    
    try:
        if not cli.getConnectionInfo().get("isConnected", 0): return
    except: return
        
    a = get_angles_rad(arm)
    
    ARM_FORCE = 200.0
    ARM_POS_GAIN = 0.05
    ARM_VEL_GAIN = 1.0
    
    # A little stronger than the original keyboard demo, so replayed finger
    # curl is visible instead of being swallowed by the hand collision/weight.
    FINGER_FORCE = 8.0
    FINGER_POS_GAIN = 0.18
    FINGER_VEL_GAIN = 1.0
    
    for name, angle in a.items():
        if name not in joint_name_to_index: continue
        j = joint_name_to_index[name]
        
        is_finger = any(f in name for f in ["thumb", "index", "middle", "ring", "pinky"])
        
        force = FINGER_FORCE if is_finger else ARM_FORCE
        p_gain = FINGER_POS_GAIN if is_finger else ARM_POS_GAIN
        v_gain = FINGER_VEL_GAIN if is_finger else ARM_VEL_GAIN
        
        if use_motors:
            cli.setJointMotorControl2(
                bodyIndex=body_id,
                jointIndex=j,
                controlMode=cli.POSITION_CONTROL,
                targetPosition=angle,
                positionGain=p_gain,
                velocityGain=v_gain,
                force=force
            )
        else:
            cli.resetJointState(bodyUniqueId=body_id, jointIndex=j, targetValue=angle)

def build_human_joint_map(robot_id, client):
    print("Building joint mapping (Joint Map)...")
    
    URDF_NAME_TO_BRAIN_NAME = {
        "jRightShoulder_rotx": "shoulder_x",
        "jRightShoulder_roty": "shoulder_y",
        "jRightShoulder_rotz": "shoulder_z",
        "jRightElbow_roty": "elbow_x",
        "jRightElbow_rotz": "elbow_y",
        "jRightWrist_rotx": "wrist_x",
        "jRightWrist_rotz": "wrist_z",
        "index_joint_1": "index_1", "index_joint_2": "index_2",
        "middle_joint_1": "middle_1", "middle_joint_2": "middle_2",
        "ring_joint_1": "ring_1", "ring_joint_2": "ring_2", "ring_joint_3": "ring_3",
        "pinky_joint_1": "pinky_1", "pinky_joint_2": "pinky_2", "pinky_joint_3": "pinky_3",
    }
    
    BRAIN_NAME_TO_URDF_NAME = {v: k for k, v in URDF_NAME_TO_BRAIN_NAME.items()}
    joint_map = {}
    
    num_joints = client.getNumJoints(robot_id)
    for i in range(num_joints):
        info = client.getJointInfo(robot_id, i)
        joint_name = info[1].decode('UTF-8')
        
        if joint_name in URDF_NAME_TO_BRAIN_NAME:
            brain_name = URDF_NAME_TO_BRAIN_NAME[joint_name]
            joint_map[brain_name] = info[0]

    print("--- Joint Map (Brain -> PyBullet) ---")
    for brain_name, index in joint_map.items():
        urdf_name = BRAIN_NAME_TO_URDF_NAME[brain_name]
        print(f"  {brain_name} -> joint {index} ({urdf_name})")
    print("----------------------------------------------")
    
    if len(joint_map) != 7:
        print(f"Warning: {len(joint_map)}/7 arm joints found. Check names in URDF.")
        
    return joint_map

def build_link_name_index_map(robot_id, client):
    link_map = {}
    try:
        base_name = client.getBodyInfo(robot_id)[0].decode("UTF-8")
        link_map[base_name] = -1
    except Exception:
        pass
    try:
        num_joints = client.getNumJoints(robot_id)
        for i in range(num_joints):
            info = client.getJointInfo(robot_id, i)
            child_link_name = info[12].decode('UTF-8')
            link_map[child_link_name] = i
    except Exception:
        pass
    return link_map

def resolve_link_index(link_name_map: dict, base_names: list, heuristic_key: str) -> tuple:
    for name in base_names:
        if name in link_name_map:
            return name, link_name_map[name]
    for name, idx in link_name_map.items():
        if isinstance(name, str) and heuristic_key in name.lower():
            return name, idx
    if heuristic_key == "hand":
        filtered = {n: i for n, i in link_name_map.items() if i is not None and i >= 0}
        if filtered:
            name_idx = max(filtered.items(), key=lambda kv: kv[1])
            return name_idx[0], name_idx[1]
            
    raise KeyError(f"No link found for '{heuristic_key}'")


project_dir = os.path.abspath(os.path.dirname(__file__))
urdf_path = os.path.join(project_dir, "arm", "right_arm.urdf")

print(f"Project directory (expected) : {project_dir}")
print(f"Path to URDF : {urdf_path}")

try:
    clientId = p.connect(p.GUI)
except p.error as e:
    print(f"\n--- PYBULLET ERROR --- \n {e}")
    exit()

p.setAdditionalSearchPath(project_dir)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

p.setPhysicsEngineParameter(
    fixedTimeStep=1.0/240.0,
    numSolverIterations=100,
    numSubSteps=4
)
planeId = p.loadURDF("plane.urdf")

tableId = p.loadURDF("table/table.urdf", [0, 0.8, -0.2], useFixedBase=True)

cup_pos = [0.2, 0.5, 0.5]
cup_orn = p.getQuaternionFromEuler([0, 0, 0])

try:
    cupId = p.loadURDF("dinnerware/cup_small.urdf", cup_pos, cup_orn, useFixedBase=True)
    print(f"Cup (URDF) loaded (ID: {cupId}) at {cup_pos}")
except Exception:
    print("Cup not found, creating a red cube (with collision).")
    half_extents = [0.03, 0.03, 0.05]
    collisionShapeId = p.createCollisionShape(shapeType=p.GEOM_BOX, halfExtents=half_extents)
    visualShapeId = p.createVisualShape(shapeType=p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[1, 0.2, 0.2, 1])
    cupId = p.createMultiBody(
        baseMass=0.1,
        baseCollisionShapeIndex=collisionShapeId,
        baseVisualShapeIndex=visualShapeId,
        basePosition=cup_pos
    )
    print(f"Replacement cube (ID: {cupId}) placed at {cup_pos}")

p.resetDebugVisualizerCamera(
    cameraDistance=1.0,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0.5]
)

try:
    print("Attempting to load robot...")
    base_orientation = p.getQuaternionFromEuler([0, 0, 0])
    robotId = p.loadURDF(
        urdf_path,
        [0, 0, 0.7],
        base_orientation,
        useFixedBase=True
    )
    print("\nRobot loaded successfully!")
    p.changeDynamics(cupId, -1, lateralFriction=2.5, spinningFriction=0.1, rollingFriction=0.1)
    for i in range(p.getNumJoints(robotId)):
        p.changeDynamics(robotId, i, lateralFriction=2.5, spinningFriction=0.1, rollingFriction=0.001)

except Exception as e:
    print("\n--- ERROR LOADING ROBOT ---")
    print(f"Check that the path is correct and .stl files are in 'arm/'")
    print(f"PyBullet Error : {e}")
    p.disconnect()
    exit()

print("Initializing 'brain'...")

my_arm = LimbArm()
target_arm = LimbArm()
human_joint_map = build_human_joint_map(robotId, p)
link_name_map = build_link_name_index_map(robotId, p)

shoulder_y_smoother = AngleSmoother(0.0, max_speed=1.5)
shoulder_x_smoother = AngleSmoother(0.0, max_speed=1.5)
shoulder_z_smoother = AngleSmoother(0.0, max_speed=1.5)
elbow_smoother    = AngleSmoother(0.0, max_speed=2.0)
elbow_y_smoother = AngleSmoother(0.0, max_speed=2.0)
wrist_x_smoother = AngleSmoother(0.0, max_speed=2.0)
wrist_z_smoother = AngleSmoother(0.0, max_speed=2.0)
hand_curl_smoother = AngleSmoother(0.0, max_speed=0.04)

try:
    hand_link_name, hand_link_index = resolve_link_index(link_name_map, ["right_hand", "RightHand"], "hand")
    print(f"Link 'Hand' found: {hand_link_name} (Index: {hand_link_index})")
    forearm_link_name, forearm_link_index = resolve_link_index(link_name_map, ["right_forearm", "RightForeArm"], "forearm")
    print(f"Link 'Forearm' (wrist) found: {forearm_link_name} (Index: {forearm_link_index})")
    upperarm_link_name, upperarm_link_index = resolve_link_index(link_name_map, ["right_upper_arm", "RightUpperArm"], "upper")
    print(f"Link 'Upper Arm' (elbow) found: {upperarm_link_name} (Index: {upperarm_link_index})")
    
except KeyError as e:
    print(f"ERROR: {e}. Real position display will fail.")
    print("Links found:", list(link_name_map.keys()))
    hand_link_index = forearm_link_index = upperarm_link_index = -1

sensor_window = None
sensor_vars = {}
tk_font = ("Consolas", 11)
tk_font_bold = ("Consolas", 12, "bold")
joint_names_map = {
    "Sh_x": "shoulder_x",
    "Sh_y": "shoulder_y",
    "Sh_z": "shoulder_z",
    "Elb_x": "elbow_x",
    "Elb_y": "elbow_y",
    "Wr_x": "wrist_x",
    "Wr_z": "wrist_z"
}

if SIM_ARGS.no_sensors:
    print("Skipping Tkinter sensor window (--no-sensors).")
else:
    print("Initializing sensor window (Tkinter)...")
    sensor_window = tk.Tk()
    sensor_window.title("LIMB Sensor Dashboard")
    sensor_window.geometry("450x450+50+50")
    sensor_window.attributes('-topmost', True)

    joint_frame = tk.Frame(sensor_window, padx=10, pady=10)
    joint_frame.pack(fill='x')
    tk.Label(joint_frame, text="--- JOINT SENSORS ---", font=tk_font_bold).pack(anchor='w')

    row = tk.Frame(joint_frame)
    tk.Label(row, text="", width=6, font=("Consolas", 11, "bold")).pack(side=tk.LEFT)
    tk.Label(row, text="Angle", width=12, anchor='w', font=("Consolas", 11, "underline")).pack(side=tk.LEFT)
    tk.Label(row, text="Torque", width=12, anchor='w', font=("Consolas", 11, "underline")).pack(side=tk.LEFT)
    row.pack(anchor='w')

    for name, key in joint_names_map.items():
        sensor_vars[f"{key}_angle"] = tk.StringVar(value="--.- deg")
        sensor_vars[f"{key}_torque"] = tk.StringVar(value="--.- Nm")
        row = tk.Frame(joint_frame)
        tk.Label(row, text=f"{name}:", width=6, font=tk_font_bold).pack(side=tk.LEFT)
        tk.Label(row, textvariable=sensor_vars[f"{key}_angle"], width=12, anchor='w', font=tk_font).pack(side=tk.LEFT)
        tk.Label(row, textvariable=sensor_vars[f"{key}_torque"], width=10, anchor='w', font=tk_font).pack(side=tk.LEFT)
        row.pack(anchor='w')

    imu_frame = tk.Frame(sensor_window, padx=10, pady=10)
    imu_frame.pack(fill='x')
    tk.Label(imu_frame, text="--- IMU SENSOR (Hand) ---", font=tk_font_bold).pack(anchor='w')
    sensor_vars["imu_roll"] = tk.StringVar(value="Roll:  --.-")
    sensor_vars["imu_pitch"] = tk.StringVar(value="Pitch: --.-")
    sensor_vars["imu_yaw"] = tk.StringVar(value="Yaw:   --.-")
    tk.Label(imu_frame, textvariable=sensor_vars["imu_roll"], font=tk_font).pack(anchor='w')
    tk.Label(imu_frame, textvariable=sensor_vars["imu_pitch"], font=tk_font).pack(anchor='w')
    tk.Label(imu_frame, textvariable=sensor_vars["imu_yaw"], font=tk_font).pack(anchor='w')

    bio_frame = tk.Frame(sensor_window, padx=10, pady=10)
    bio_frame.pack(fill='x')
    tk.Label(bio_frame, text="--- BIO-SENSORS (Simulated) ---", font=tk_font_bold).pack(anchor='w')
    sensor_vars["emg_shoulder"] = tk.StringVar(value="EMG Shoulder: --.-")
    sensor_vars["pressure_hand"] = tk.StringVar(value="Hand Pressure: N/A")
    tk.Label(bio_frame, textvariable=sensor_vars["emg_shoulder"], font=tk_font).pack(anchor='w')
    tk.Label(bio_frame, textvariable=sensor_vars["pressure_hand"], font=tk_font).pack(anchor='w')

print("Initializing Pygame interface...")
pygame.init()
screen = pygame.display.set_mode((700, 250))
pygame.display.set_caption("Arm Control (LIMB) - [ESC] to quit")
font = pygame.font.SysFont("Consolas", 16)
clock = pygame.time.Clock()
step_deg = 1.5

print("\n--- Keyboard Controls ---")
print("Shoulder (Y/X/Z): Up/Down (Y) | Left/Right (X) | C/V (Z)")
print("Elbow (flexion):  Z (close) / S (open)")
print("Wrist: Q/D controls wrist_x | W/X controls wrist_z | Replay wr_pron uses same wrist_x as Q/D")
print("Modifiers: Shift (fast), Ctrl (slow)")
print("[SIM VERSION] Replay wr_pron -> wrist_x, same as Q/D keyboard control")
print(
    "[SIM ZERO] Replay 0 deg -> "
    f"shoulder_y={REPLAY_ZERO_SHOULDER_Y_DEG:.1f}, "
    f"elbow_x={REPLAY_ZERO_ELBOW_X_DEG:.1f}, "
    f"wrist_x={REPLAY_ZERO_WRIST_X_DEG:.1f}, "
    f"wrist_z={REPLAY_ZERO_WRIST_Z_DEG:.1f}"
)

OFFSET_G_AZIMUTH = 15.0
OFFSET_H_CORRECTION = 0.0
OFFSET_Z_GRAB = 0.02

running = True
last_udp_command_time = -1.0
hud_visible = True
cid_attach = None
cid_floating_cup = None

def camera_udp_listener():
    global last_udp_command_time
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", SIM_ARGS.udp_port))
    sock.settimeout(0.1)
    print(f"[UDP] Replay bridge listening on 127.0.0.1:{SIM_ARGS.udp_port}")
    print("[SIM VERSION] UDP replay ACTIVE: wr_pron -> wrist_x (same as Q/D)")

    while running:
        try:
            data, _addr = sock.recvfrom(1024)
        except socket.timeout:
            continue
        except OSError:
            break

        try:
            parts = data.decode("utf-8").split()
            if len(parts) < 3:
                continue
            joint_key = parts[0]
            angle_deg = float(parts[2])
            apply_replay_joint(target_arm, joint_key, angle_deg)
            last_udp_command_time = time.time()
        except Exception as exc:
            print(f"[UDP] Ignored bad replay command: {exc}")

camera_mode = "orbit"
default_cam_yaw = 45
default_cam_pitch = -30
default_cam_target = [0, 0, 0.5]

if SIM_ARGS.udp_camera:
    listener_thread = threading.Thread(target=camera_udp_listener, daemon=True)
    listener_thread.start()
else:
    print("[SIM VERSION] UDP replay listener is OFF. Start with --udp-camera for replay.")


while running and p.isConnected():
    try:
        cup_pos_world, _ = p.getBasePositionAndOrientation(cupId)
        robot_pos_world, _ = p.getBasePositionAndOrientation(robotId)
    except p.error:
        running = False
        break

    shoulder_z_offset = 0.0
    cup_x_rel = cup_pos_world[0] - robot_pos_world[0]
    cup_y_rel = cup_pos_world[1] - robot_pos_world[1]
    cup_z_rel = cup_pos_world[2] - (robot_pos_world[2] + shoulder_z_offset)
    cup_pos_relative = (cup_x_rel, cup_y_rel, cup_z_rel)


    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_t:
                hud_visible = not hud_visible

            if event.key == pygame.K_TAB:
                if camera_mode == "orbit":
                    camera_mode = "shoulder"
                    print(">>> VIEW: Shoulder (Embedded) ACTIVATED.")
                else:
                    camera_mode = "orbit"
                    p.resetDebugVisualizerCamera(
                        cameraDistance=1.0,
                        cameraYaw=default_cam_yaw,
                        cameraPitch=default_cam_pitch,
                        cameraTargetPosition=default_cam_target
                    )

    keys = pygame.key.get_pressed()
    if keys[pygame.K_ESCAPE]:
        running = False
        
    if keys[pygame.K_SPACE]:
        set_shoulder(my_arm, x=0, y=0, z=0, mode="abs")
        set_elbow(my_arm, x=0, y=0, mode="abs")
        set_wrist(my_arm, x=0, z=0, mode="abs")
        if p.isConnected():
            for name, idx in human_joint_map.items():
                p.resetJointState(bodyUniqueId=robotId, jointIndex=idx, targetValue=0.0)

        p.resetBasePositionAndOrientation(cupId, cup_pos, cup_orn)
        p.resetBaseVelocity(cupId, [0, 0, 0], [0, 0, 0])

        if cid_attach is not None:
            p.removeConstraint(cid_attach)
            cid_attach = None
            p.changeDynamics(cupId, -1, mass=0.1)
            p.setCollisionFilterGroupMask(cupId, -1, collisionFilterGroup=1, collisionFilterMask=1)
            print(">>> TOTAL RESET (Robot + Cup)")

    if keys[pygame.K_h]:
        try:
            Tx, Ty, Tz = cup_pos_relative
            horizontal_dist = math.sqrt(Tx**2 + Ty**2)
            height_diff = Tz
            
            target_y, target_elbow = calculer_angles_triangle(horizontal_dist, height_diff)

            world_angle_z = math.atan2(Ty, Tx)
            target_z = math.degrees(world_angle_z - 1.5708)
            while target_z > 180: target_z -= 360
            while target_z <= -180: target_z += 360
            
            speed = 0.8
            
            diff_y = target_y - my_arm.shoulder.angle_y
            diff_elb = target_elbow - my_arm.elbow.angle_x
            
            diff_z = target_z - my_arm.shoulder.angle_z
            if diff_z > 180: diff_z -= 360
            elif diff_z < -180: diff_z += 360
            
            target_x = 0.0
            diff_x = target_x - my_arm.shoulder.angle_x
            
            target_wrist_x = 0.0
            diff_wrist_x = target_wrist_x - my_arm.wrist.angle_x
            
            set_shoulder(my_arm,
                         z=my_arm.shoulder.angle_z + max(-speed, min(speed, diff_z)),
                         y=my_arm.shoulder.angle_y + max(-speed, min(speed, diff_y)),
                         x=my_arm.shoulder.angle_x + max(-speed, min(speed, diff_x)),
                         mode="abs")
                         
            set_elbow(my_arm,
                      x=my_arm.elbow.angle_x + max(-speed, min(speed, diff_elb)),
                      mode="abs")

            set_wrist(my_arm,
                      x=my_arm.wrist.angle_x + max(-speed, min(speed, diff_wrist_x)),
                      mode="abs")
                      
        except Exception as e:
            print(f"Error H: {e}")

    if keys[pygame.K_1] and (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]):
        my_arm.hand.easteregg = True
    else:
        my_arm.hand.easteregg = False

    if my_arm.hand.easteregg:
        my_arm.hand.gesture_progress += 0.05
    else:
        my_arm.hand.gesture_progress -= 0.05
    
    my_arm.hand.gesture_progress = max(0.0, min(1.0, my_arm.hand.gesture_progress))

    delta_hand = (0.05 if keys[pygame.K_f] else 0) + (-0.05 if keys[pygame.K_g] else 0)
    
    if delta_hand:
        new_value = my_arm.hand.curl + delta_hand
        my_arm.hand.curl = max(0.0, min(1.5, new_value))

    if keys[pygame.K_f] and cid_attach is None and hand_link_index != -1:
        dx = cup_pos_world[0] - real_hand_pos[0]
        dy = cup_pos_world[1] - real_hand_pos[1]
        dz = cup_pos_world[2] - real_hand_pos[2]
        contact_dist = math.sqrt(dx**2 + dy**2 + dz**2)
        
        if contact_dist < 0.20:
            print(">>> DYNAMIC GRIP ACTIVATED")
            
            hand_state = p.getLinkState(robotId, hand_link_index)
            hand_pos_world = hand_state[0]
            hand_orn_world = hand_state[1]
            
            cup_pos_w, cup_orn_w = p.getBasePositionAndOrientation(cupId)
            
            inv_hand_pos, inv_hand_orn = p.invertTransform(hand_pos_world, hand_orn_world)
            cup_pos_local, cup_orn_local = p.multiplyTransforms(
                inv_hand_pos, inv_hand_orn,
                cup_pos_w, cup_orn_w
            )

            p.changeDynamics(cupId, -1, mass=0.01)
            p.setCollisionFilterGroupMask(cupId, -1, collisionFilterGroup=0, collisionFilterMask=0)

            cid_attach = p.createConstraint(
                parentBodyUniqueId=robotId,
                parentLinkIndex=hand_link_index,
                childBodyUniqueId=cupId,
                childLinkIndex=-1,
                jointType=p.JOINT_FIXED,
                jointAxis=[0, 0, 0],
                parentFramePosition=cup_pos_local,
                parentFrameOrientation=cup_orn_local,
                childFramePosition=[0, 0, 0],
                childFrameOrientation=[0, 0, 0, 1]
            )
            p.changeConstraint(cid_attach, maxForce=200)

    if keys[pygame.K_g] and cid_attach is not None:
        print(">>> RELEASE")
        p.removeConstraint(cid_attach)
        cid_attach = None
        
        p.changeDynamics(cupId, -1, mass=0.1)
        p.setCollisionFilterGroupMask(cupId, -1, collisionFilterGroup=1, collisionFilterMask=1)
        
        p.resetBaseVelocity(cupId, linearVelocity=[0, 0, -0.2])

    speed_mult = 1.0
    if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]: speed_mult = 4.0
    if keys[pygame.K_LCTRL] or keys[pygame.K_RSHIFT]: speed_mult = 0.25
    step = step_deg * speed_mult

    delta_should_y = (step if keys[pygame.K_UP] else 0) + (-step if keys[pygame.K_DOWN] else 0)
    delta_should_x = (-step if keys[pygame.K_RIGHT] else 0) + (step if keys[pygame.K_LEFT] else 0)
    delta_should_z = (step if keys[pygame.K_c] else 0) + (-step if keys[pygame.K_v] else 0)
    if delta_should_x or delta_should_y or delta_should_z:
        set_shoulder(my_arm, x=delta_should_x, y=delta_should_y, z=delta_should_z, mode="rel")

    delta_elbow_x = (step if keys[pygame.K_z] else 0) + (-step if keys[pygame.K_s] else 0)
    if delta_elbow_x:
        set_elbow(my_arm, x=delta_elbow_x, mode="rel")
        
    delta_wrist_x = (step if keys[pygame.K_q] else 0) + (-step if keys[pygame.K_d] else 0)
    delta_wrist_z = (step if keys[pygame.K_w] else 0) + (-step if keys[pygame.K_x] else 0)
    if delta_wrist_x or delta_wrist_z:
        set_wrist(my_arm, x=delta_wrist_x, z=delta_wrist_z, mode="rel")

    if not p.isConnected():
        running = False
        continue

    replay_is_active = SIM_ARGS.udp_camera and last_udp_command_time > 0.0
    source_arm = target_arm if replay_is_active else my_arm

    target_sh_y = source_arm.shoulder.angle_y
    target_sh_x = source_arm.shoulder.angle_x
    target_sh_z = source_arm.shoulder.angle_z
    target_elb_x = source_arm.elbow.angle_x
    target_elb_y = source_arm.elbow.angle_y
    target_wr_x = source_arm.wrist.angle_x
    target_wr_z = source_arm.wrist.angle_z
    target_hand = source_arm.hand.curl

    cmd_sh_y = shoulder_y_smoother.update(target_sh_y)
    cmd_sh_x = shoulder_x_smoother.update(target_sh_x)
    cmd_sh_z = shoulder_z_smoother.update(target_sh_z)
    cmd_elb_x = elbow_smoother.update(target_elb_x)
    cmd_elb_y = elbow_y_smoother.update(target_elb_y)
    cmd_wr_x = wrist_x_smoother.update(target_wr_x)
    cmd_wr_z = wrist_z_smoother.update(target_wr_z)
    cmd_hand = hand_curl_smoother.update(target_hand)

    if replay_is_active:
        my_arm.shoulder.angle_y = cmd_sh_y
        my_arm.shoulder.angle_x = cmd_sh_x
        my_arm.shoulder.angle_z = cmd_sh_z
        my_arm.elbow.angle_x = cmd_elb_x
        my_arm.elbow.angle_y = cmd_elb_y
        my_arm.wrist.angle_x = cmd_wr_x
        my_arm.wrist.angle_z = cmd_wr_z
        my_arm.hand.curl = cmd_hand

    motor_commands = {
        "shoulder_y": cmd_sh_y,
        "shoulder_x": cmd_sh_x,
        "shoulder_z": cmd_sh_z,
        "elbow_x":    cmd_elb_x,
    }

    sync_to_pybullet(
        arm=my_arm,
        body_id=robotId,
        joint_name_to_index=human_joint_map,
        client=p,
        use_motors=True
    )

    if camera_mode == "shoulder":
        if 'robotId' in locals():
            pos_base, _ = p.getBasePositionAndOrientation(robotId)
            cam_target_pos = [
                pos_base[0] - 0.05,
                pos_base[1] + 0.05,
                pos_base[2] + 0.05
            ]

            current_rot_z = real_angles_deg.get('shoulder_z', 0)
            current_rot_y = real_angles_deg.get('shoulder_y', 0)

            fps_yaw = 0 + current_rot_z
            fps_pitch = -15 - current_rot_y

            p.resetDebugVisualizerCamera(
                cameraDistance=0.2,
                cameraYaw=fps_yaw,
                cameraPitch=fps_pitch,
                cameraTargetPosition=cam_target_pos
            )

    p.stepSimulation()
    
    torques = {}
    real_angles_deg = {}
    default_torque = 0.0
    
    try:
        for name, index in human_joint_map.items():
            state = p.getJointState(robotId, index)
            real_angle_rad = state[0]
            torques[name] = state[3]
            real_angles_deg[name] = rad_to_deg(real_angle_rad)
            
    except Exception:
        for name in human_joint_map.keys():
            torques[name] = default_torque
            real_angles_deg[name] = 0.0
            
    default_real_pos = (0.0, 0.0, 0.0)
    default_imu_rad = (0.0, 0.0, 0.0)
    try:
        if hand_link_index != -1:
            hand_state = p.getLinkState(robotId, hand_link_index)
            real_hand_pos = hand_state[0]
            imu_quaternion = hand_state[1]
            imu_euler_rad = p.getEulerFromQuaternion(imu_quaternion)
        else:
             real_hand_pos = default_real_pos
             imu_euler_rad = default_imu_rad

        real_wrist_pos = p.getLinkState(robotId, forearm_link_index)[0] if forearm_link_index != -1 else default_real_pos
        real_elbow_pos = p.getLinkState(robotId, upperarm_link_index)[0] if upperarm_link_index != -1 else default_real_pos
    except Exception as e:
        real_hand_pos = real_wrist_pos = real_elbow_pos = default_real_pos
        imu_euler_rad = default_imu_rad

    current_angles = get_angles_deg(my_arm)

    screen.fill((18, 18, 18))
    
    text_lines = [
        f"Shoulder (x,y,z): {real_angles_deg.get('shoulder_x', 0):.1f}, {real_angles_deg.get('shoulder_y', 0):.1f}, {real_angles_deg.get('shoulder_z', 0):.1f} deg",
        f"Elbow (x,y):      {real_angles_deg.get('elbow_x', 0):.1f}, {real_angles_deg.get('elbow_y', 0):.1f} deg",
        f"Wrist (x,z):      {real_angles_deg.get('wrist_x', 0):.1f}, {real_angles_deg.get('wrist_z', 0):.1f} deg",
        "---",
        f"Torque Sh(x,y,z): {torques.get('shoulder_x', 0):.2f}, {torques.get('shoulder_y', 0):.2f}, {torques.get('shoulder_z', 0):.2f} Nm",
        f"Torque Elb(x,y):  {torques.get('elbow_x', 0):.2f}, {torques.get('elbow_y', 0):.2f} | Wr(x,z): {torques.get('wrist_x', 0):.2f}, {torques.get('wrist_z', 0):.2f} Nm",
        "---",
        f"ELB_Real: x={real_elbow_pos[0]:.3f} y={real_elbow_pos[1]:.3f} z={real_elbow_pos[2]:.3f}",
        f"WRI_Real: x={real_wrist_pos[0]:.3f} y={real_wrist_pos[1]:.3f} z={real_wrist_pos[2]:.3f}",
        f"HAND_Real:x={real_hand_pos[0]:.3f} y={real_hand_pos[1]:.3f} z={real_hand_pos[2]:.3f}",
        "---",
        "Keys: Arrows+C/V | Elbow z/s | Wrist q/d, w/x | Space reset | ESC quit",
    ]
    y = 10
    for line in text_lines:
        surf = font.render(line, True, (220, 220, 220))
        screen.blit(surf, (10, y))
        y += 18

    cup_pos_visual, _ = p.getBasePositionAndOrientation(cupId)
    
    is_reachable_status, info_message = is_reachable(cup_pos_relative)
    
    if is_reachable_status:
        status_color = (0, 255, 0)
        status_text = f"GRAPPABLE : {info_message}"
    else:
        status_color = (255, 0, 0)
        status_text = f"UNGRAPPABLE : {info_message}"
    
    surf_status = font.render(status_text, True, status_color)
    screen.blit(surf_status, (10, y + 10))


    if hud_visible and hand_link_index != -1:
        dx = cup_pos_world[0] - real_hand_pos[0]
        dy = cup_pos_world[1] - real_hand_pos[1]
        dz = cup_pos_world[2] - real_hand_pos[2]
        hand_cup_dist = math.sqrt(dx**2 + dy**2 + dz**2)

        p.addUserDebugLine(real_hand_pos, cup_pos_world, lineColorRGB=[1, 0, 0], lifeTime=0.1, lineWidth=2)
            
        p.addUserDebugText(f"TARGET: CUP_ALPHA [DIST: {hand_cup_dist:.2f}m]",
                           [cup_pos_world[0], cup_pos_world[1], cup_pos_world[2]+0.15],
                           textColorRGB=[1, 1, 0],
                           textSize=1.2,
                           lifeTime=0.1)

    pygame.display.flip()

    if sensor_window is not None:
        try:
            for name, key in joint_names_map.items():
                sensor_vars[f"{key}_angle"].set(f"{real_angles_deg.get(key, 0):.1f} deg")
                sensor_vars[f"{key}_torque"].set(f"{torques.get(key, 0):.2f} Nm")

            sensor_vars["imu_roll"].set(f"Roll:  {rad_to_deg(imu_euler_rad[0]):.1f}")
            sensor_vars["imu_pitch"].set(f"Pitch: {rad_to_deg(imu_euler_rad[1]):.1f}")
            sensor_vars["imu_yaw"].set(f"Yaw:   {rad_to_deg(imu_euler_rad[2]):.1f}")

            emg_sim = (abs(torques.get('shoulder_x',0)) + abs(torques.get('shoulder_y',0)) + abs(torques.get('shoulder_z',0))) / 3
            sensor_vars["emg_shoulder"].set(f"EMG Shoulder: {emg_sim:.2f} (Sim-Torque)")
            sensor_vars["pressure_hand"].set("Hand Pressure: N/A (No Object)")

            sensor_window.update()
        except tk.TclError:
            print("Sensor window closed.")
            running = False

    clock.tick(60)

print("Simulation finished.")
try:
    sensor_window.destroy()
except:
    pass
    
try:
    pygame.quit()
except:
    pass
    
try:
    p.disconnect()
except:
    pass
