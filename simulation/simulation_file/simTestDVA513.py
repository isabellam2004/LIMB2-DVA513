import pybullet as p
import pybullet_data
import time
import os
import math
import pygame
import tkinter as tk
from arm_kinamatics import calculer_angles_triangle, is_reachable
from Sensors_Calculations.sensor_logic import ArmController

import threading
import socket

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
        # Limits (in degrees)
        self.min_angle_x = -120
        self.max_angle_x = 40
        self.min_angle_y = -85
        self.max_angle_y = 150.0
        self.min_angle_z = -95
        self.max_angle_z = 50

class Elbow:
    """Elbow Joint 2-DoF"""
    def __init__(self):
        self.angle_x = 0.0  # Flexion
        self.angle_y = 0.0  # Pronation
        # Limits (in degrees)
        self.min_angle_x = -90.0
        self.max_angle_x = 0.0
        self.min_angle_y = -90.0
        self.max_angle_y = 90.0

class Wrist:
    """Wrist Joint 2-DoF"""
    def __init__(self):
        self.angle_x = 0.0  # Flexion
        self.angle_z = 0.0  # Deviation
        # Limits (in degrees)
        self.min_angle_x = -70.0
        self.max_angle_x = 80.0
        self.min_angle_z = -20.0
        self.max_angle_z = 45.0
        
class AngleSmoother: # Renamed LisseurAngle to AngleSmoother
    def __init__(self, start_value, max_speed=2.0): # Renamed valeur_depart, vitesse_max
        """
        max_speed : Maximum degrees per 'frame' (movement speed)
        """
        self.current_value = start_value # Renamed valeur_actuelle
        self.max_speed = max_speed # Renamed vitesse_max

    def update(self, target): # Renamed cible
        """Calculates the next step to smoothly approach the target"""
        diff = target - self.current_value # Renamed cible
        
        # Limit the displacement to max speed (clamping)
        step = max(-self.max_speed, min(self.max_speed, diff)) # Renamed pas
        
        self.current_value += step
        return self.current_value

class Hand:
    """Manages the 4 long fingers (Index, Middle, Ring, Pinky)"""
    def __init__(self):
        self.curl = 0.0  # 0.0 = Open (Flat hand), 1.0 = Closed (Fist)
        # Limits (in radians, because it's simpler for fingers)
        self.min_curl = 0.0
        self.max_curl = 1.5  # ~90 degrees, closed fist

        self.easteregg = False
        self.gesture_progress = 0.0


class LimbArm:
    """The complete 'Brain' of the arm"""
    def __init__(self):
        self.shoulder = Shoulder()
        self.elbow = Elbow()
        self.wrist = Wrist()
        self.hand = Hand()

# --- "Setter" Functions for the brain (applies limits) ---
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
        # Note: Keyboard control does not use 'y' (pronation) by default
        target = (arm.elbow.angle_y + y) if mode == "rel" else y
        arm.elbow.angle_y = clamp(target, arm.elbow.min_angle_y, arm.elbow.max_angle_y)

def set_wrist(arm, x: float = None, z: float = None, mode: str = "abs") -> None:
    if x is not None:
        target = (arm.wrist.angle_x + x) if mode == "rel" else x
        arm.wrist.angle_x = clamp(target, arm.wrist.min_angle_x, arm.wrist.max_angle_x)
    if z is not None:
        target = (arm.wrist.angle_z + z) if mode == "rel" else z
        arm.wrist.angle_z = clamp(target, arm.wrist.min_angle_z, arm.wrist.max_angle_z)

# --- "Getter" Functions (read brain state) ---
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
    
    # 1. Current state requested by F and G
    normal_value = arm.hand.curl # Renamed valeur_normale
    
    # 2. "Middle Finger" animation progress (0.0 to 1.0)
    mix = arm.hand.gesture_progress 
    
    fingers = ["index", "middle", "ring", "pinky"] # Renamed doigts

    for d in fingers:
        # --- A. CALCULATION OF THEORETICAL "CURL" ---
        # What curvature do we want for this finger (ignoring URDF bugs)?
        
        if d == "middle":
            # The middle finger wants to be straight (-0.5) during the insult
            insult_target = -0.5 # Renamed cible_insulte 
        else:
            # The others want to be fully closed (1.5)
            insult_target = 1.5 # Renamed cible_insulte
            
        # We mix the normal position (F/G) with the insult position (!)
        # If mix = 0, we are in normal mode. If mix = 1, we are in insult mode.
        local_curl = (normal_value * (1 - mix)) + (insult_target * mix)
        # Renamed valeur_normale, cible_insulte, local_curl

        # --- B. APPLICATION OF CORRECTIONS (Your original F/G code) ---
        # This is where we handle the phalanx 1 bug for Ring and Pinky
        
        if d in ["ring", "pinky"]:
            # Apply the offset to the mixed value
            angles_rad[f"{d}_1"] = local_curl - 1.4 
        else:
            angles_rad[f"{d}_1"] = local_curl

        # Phalanges 2 (and 3) have no offset
        angles_rad[f"{d}_2"] = local_curl
        
        # We force phalanx 3 for ring/pinky (as in your original code)
        # or for all if we are in insult mode to fully close the fist
        if d not in ["index", "middle"] or mix > 0: 
             angles_rad[f"{d}_3"] = local_curl
            
    return angles_rad

# --- PyBullet Synchronization Functions ---
def sync_to_pybullet(arm, body_id, joint_name_to_index, client=None, use_motors=True):
    cli = client if client is not None else p
    
    # Connection safety
    try:
        if not cli.getConnectionInfo().get("isConnected", 0): return
    except: return
        
    a = get_angles_rad(arm)
    
    # --- FINE MOTOR SETTINGS ---
    # ARM: Strong (200N) but smooth (Gain 0.05) to avoid jerks
    ARM_FORCE = 200.0
    ARM_POS_GAIN = 0.05  # Drastically lowered (was often at 0.5 or 1.0)
    ARM_VEL_GAIN = 1.0   # Maximum damping
    
    # FINGERS: Weak (2N) and precise (Gain 0.1)
    FINGER_FORCE = 2.0
    FINGER_POS_GAIN = 0.1
    FINGER_VEL_GAIN = 1.0
    
    for name, angle in a.items():
        if name not in joint_name_to_index: continue
        j = joint_name_to_index[name]
        
        # Detection: Is it a finger or the arm?
        is_finger = any(f in name for f in ["thumb", "index", "middle", "ring", "pinky"])
        
        # Value assignment
        force = FINGER_FORCE if is_finger else ARM_FORCE
        p_gain = FINGER_POS_GAIN if is_finger else ARM_POS_GAIN
        v_gain = FINGER_VEL_GAIN if is_finger else ARM_VEL_GAIN
        
        if use_motors:
            cli.setJointMotorControl2(
                bodyIndex=body_id, 
                jointIndex=j,
                controlMode=cli.POSITION_CONTROL,
                targetPosition=angle,
                positionGain=p_gain, # Stiffness (Spring)
                velocityGain=v_gain, # Damping (Damper)
                force=force          # Max Force
            )
        else:
            cli.resetJointState(bodyUniqueId=body_id, jointIndex=j, targetValue=angle)

# --- Mapping Functions (URDF -> Brain) ---
def build_human_joint_map(robot_id, client):
    """
    Scans the robot to find the right arm joint indices
    and associates them with logical names (e.g., 'shoulder_x').
    """
    print("Building joint mapping (Joint Map)...")
    
    # Mapping: URDF Joint Name -> Brain Logical Name
    URDF_NAME_TO_BRAIN_NAME = {
        "jRightShoulder_rotx": "shoulder_x",
        "jRightShoulder_roty": "shoulder_y",
        "jRightShoulder_rotz": "shoulder_z",
        
        "jRightElbow_roty": "elbow_x",
        "jRightElbow_rotz": "elbow_y",
        
        "jRightWrist_rotx": "wrist_x",
        "jRightWrist_rotz": "wrist_z",

        # --- MODIFICATION HERE: REMOVING JOINT_3 ---
        "index_joint_1": "index_1", "index_joint_2": "index_2", # "index_joint_3": "index_3",  <-- REMOVED
        "middle_joint_1": "middle_1", "middle_joint_2": "middle_2", # "middle_joint_3": "middle_3", <-- REMOVED
        
        # The other fingers keep their 3 phalanges if you want, or you do the same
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
            joint_map[brain_name] = info[0] # Map: 'shoulder_x' -> index 1

    print("--- Joint Map (Brain -> PyBullet) ---")
    for brain_name, index in joint_map.items():
        urdf_name = BRAIN_NAME_TO_URDF_NAME[brain_name]
        print(f"  {brain_name} -> joint {index} ({urdf_name})")
    print("----------------------------------------------")
    
    if len(joint_map) != 7:
        print(f"Warning: {len(joint_map)}/7 arm joints found. Check names in URDF.")
        
    return joint_map

# --- Mapping Functions (to find real positions) ---
def build_link_name_index_map(robot_id, client):
    """Builds a map: link_name -> link_index."""
    link_map = {}
    try:
        base_name = client.getBodyInfo(robot_id)[0].decode("UTF-8")
        link_map[base_name] = -1 # Base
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
    """Generic function to find a link."""
    for name in base_names:
        if name in link_name_map:
            return name, link_name_map[name]
    # Heuristic
    for name, idx in link_name_map.items():
        if isinstance(name, str) and heuristic_key in name.lower():
            return name, idx
    # Fallback (last link)
    if heuristic_key == "hand":
        filtered = {n: i for n, i in link_name_map.items() if i is not None and i >= 0}
        if filtered:
            name_idx = max(filtered.items(), key=lambda kv: kv[1])
            return name_idx[0], name_idx[1]
            
    raise KeyError(f"No link found for '{heuristic_key}'")

# ===========================================================================
# 3. Initialize pybullet simulation
# ===========================================================================
print("Connecting to PyBullet...")
physicsClient = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

planeId = p.loadURDF("plane.urdf")
# tableId = p.loadURDF("table/table.urdf", [0, 0.8, -0.2], p.getQuaternionFromEuler([0, 0, 0]))
# cupId = p.loadURDF("cube.urdf", [0.0, 0.6, 0.6], p.getQuaternionFromEuler([0, 0, 0]), globalScaling=0.05)
# p.changeVisualShape(cupId, -1, rgbaColor=[1, 0, 0, 1]) # Make the cup red

# --- 1. Path Configuration ---
project_dir = os.path.abspath(os.path.dirname(__file__)) # Renamed projet_dir
# IMPORTANT: The script expects 'right_arm.urdf' to be in 'arm/'
urdf_path = os.path.join(project_dir, "arm", "right_arm.urdf") 

print("Attempting to load robot...")

robot_id = p.loadURDF(urdf_path, [0, 0, 1], useFixedBase=True)
print("Robot loaded successfully!")

# Initialize the robot's intern logic and limbs
my_arm = LimbArm()
human_joint_map = build_human_joint_map(robot_id, p)

shoulder_x_smoother = AngleSmoother(0.0, max_speed=5.0)
shoulder_y_smoother = AngleSmoother(0, max_speed=5.0)
shoulder_z_smoother = AngleSmoother(0.0, max_speed=5.0)
elbow_smoother = AngleSmoother(0.0, max_speed=5.0)
wrist_x_smoother    = AngleSmoother(0.0, max_speed=2.0)
wrist_z_smoother    = AngleSmoother(0.0, max_speed=2.0)

# Mapping for Tkinter GUI-sensor-window
joint_names_map = {
    "Sh_x": "shoulder_x",
    "Sh_y": "shoulder_y",
    "Sh_z": "shoulder_z",
    "Elb_x": "elbow_x",
    "Elb_y": "elbow_y",
    "Wr_x": "wrist_x",
    "Wr_z": "wrist_z"
}

# Create Tkinter GUI-window for sensors
print("Initializing sensor window (Tkinter)...")
sensor_window = tk.Tk()
sensor_window.title("LIMB Simulation - Real-time Sensors")
sensor_vars = {}

for name, key in joint_names_map.items():
    frame = tk.Frame(sensor_window)
    frame.pack(padx=10, pady=2, fill=tk.X)
    tk.Label(frame, text=name, font=('Arial', 10, 'bold'), width=25, anchor='w').pack(side=tk.LEFT)
    
    ang_var = tk.StringVar(value="0.0 deg")
    tor_var = tk.StringVar(value="0.00 Nm")
    sensor_vars[f"{key}_angle"] = ang_var
    sensor_vars[f"{key}_torque"] = tor_var
    
    tk.Label(frame, textvariable=ang_var, width=12, fg="blue").pack(side=tk.LEFT)
    tk.Label(frame, textvariable=tor_var, width=12, fg="red").pack(side=tk.LEFT)

# Extern sensors in the window
extra_frame = tk.Frame(sensor_window)
extra_frame.pack(padx=10, pady=5, fill=tk.X)
for ext_key in ["imu_roll", "imu_pitch", "imu_yaw", "emg_shoulder", "pressure_hand"]:
    sensor_vars[ext_key] = tk.StringVar(value="N/A")
    tk.Label(extra_frame, textvariable=sensor_vars[ext_key], font=('Arial', 9, 'italic')).pack(anchor='w')

# Secure the sensor window so it doesn't shut down during errors
def on_gui_close():
    pass
sensor_window.protocol("WM_DELETE_WINDOW", on_gui_close)

print("Initializing Pygame interface...")
pygame.init()
pygame.display.set_mode((100, 100)) # Gets comandos from keyboard

# ---------------------------------------------------------------------------
# UDP Listener
# ---------------------------------------------------------------------------
def udp_listener_thread():
    UDP_IP = "127.0.0.1"
    UDP_PORT = 5005
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.1) # So the thread isn't locking while running
    
    print(f"[UDP] Lyssnar efter meddelanden på port {UDP_PORT}...")
    
    while running: # Runs as long as the simulation is running
        try:
            data, addr = sock.recvfrom(1024)
            msg = data.decode('utf-8')
            
            # Parse string: "joint_name 0xID angle"
            parts = msg.split()
            if len(parts) < 3:
                continue
                
            joint_key = parts[0]
            angle_deg = float(parts[2])
            
            # Update the angles directly in the arm-brain
            if joint_key == "sh_flex":
                set_shoulder(my_arm, y=-angle_deg, mode="abs")
            elif joint_key == "sh_abd":
                set_shoulder(my_arm, x=-angle_deg, mode="abs")
            elif joint_key == "el_flex":
                set_elbow(my_arm, x=-angle_deg, mode="abs")
            elif joint_key == "index_MCP":
                normalized_curl = clamp(angle_deg / 60.0, 0.0, 1.5)
                my_arm.hand.curl = normalized_curl
                
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[UDP Error]: {e}")

# --- START THREADS AND RUN THE SIMULATION ---
running = True 

listener_th = threading.Thread(target=udp_listener_thread)
listener_th.daemon = True
listener_th.start()

clock = pygame.time.Clock()
print("[INFO] Startar simulatorloopen. Tryck på ESCAPE i simulatorfönstret för att stänga.")

# Main loop runs as long as running = True
while running:
    # Control if PyBullet are still connected to internet in the loop
    if not p.isConnected():
        print("[WARNING] Tappade anslutningen till PyBullet fysikserver.")
        break
        
    # 1. Handling keyboard with Pygame (Only ESCAPE to shutdown)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                print("[INFO] Escape tryckt. Stänger simulatorn...")
                running = False

    # 2. Update smoother
    target_sh_x = my_arm.shoulder.angle_x
    target_sh_y = my_arm.shoulder.angle_y
    target_sh_z = my_arm.shoulder.angle_z
    target_el_x = my_arm.elbow.angle_x
    target_wr_x = my_arm.wrist.angle_x
    target_wr_z = my_arm.wrist.angle_z

    current_sh_x = shoulder_x_smoother.update(target_sh_x)
    current_sh_y = shoulder_y_smoother.update(target_sh_y)
    current_sh_z = shoulder_z_smoother.update(target_sh_z)
    current_el_x = elbow_smoother.update(target_el_x)
    current_wr_x = wrist_x_smoother.update(target_wr_x)
    current_wr_z = wrist_z_smoother.update(target_wr_z)

    my_arm.shoulder.angle_x = current_sh_x
    my_arm.shoulder.angle_y = current_sh_y
    my_arm.shoulder.angle_z = current_sh_z
    my_arm.elbow.angle_x = current_el_x
    my_arm.wrist.angle_x = current_wr_x
    my_arm.wrist.angle_z = current_wr_z

    # 3. Send angles to PyBullet
    sync_to_pybullet(my_arm, robot_id, human_joint_map, client=p, use_motors=True)
    p.stepSimulation()

    # 4. Handling sensors and Tkinter-window
    try:
        for name, key in joint_names_map.items():
            sensor_vars[f"{key}_angle"].set(f"{get_angles_deg(my_arm).get(key, 0):.1f} deg")
            sensor_vars[f"{key}_torque"].set("0.00 Nm")
        sensor_window.update()
    except Exception:
        pass

    clock.tick(60)

# --- SECURE SHUTDOWN ---
print("Closing recources...")
running = False # Stop the UDP-thread

pygame.quit()

# Control before shuting down
if p.isConnected():
    p.disconnect()
    print("[INFO] PyBullet physics closed.")

try:
    sensor_window.destroy()
except Exception:
    pass

print("[INFO] Everything is closed.")