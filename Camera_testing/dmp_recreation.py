import json
import numpy as np
import argparse
import glob
import math

# Mappning
TRAINING_FIELD_BY_JOINT = {
    "sh_flex": "shoulder_flexion",
    "sh_abd": "shoulder_abduction",
    "el_flex": "elbow_flexion",
    "wr_pron": "wrist_twist",
    "thumb_MCP": "finger_curl",
    "index_MCP": "finger_curl",
    "middle_MCP": "finger_curl",
    "ring_MCP": "finger_curl",
    "pinky_MCP": "finger_curl"
}

# --- HJÄLPFUNKTIONER FÖR LANDMARKS ---
def point_valid(point):
    return isinstance(point, dict) and point.get("valid", True) and point.get("z", 0) not in (0, None)

def angle_between_three_points(p1, p2, p3):
    va = (p1["x"] - p2["x"], p1["y"] - p2["y"], p1["z"] - p2["z"])
    vb = (p3["x"] - p2["x"], p3["y"] - p2["y"], p3["z"] - p2["z"])
    dot = sum(a * b for a, b in zip(va, vb))
    mag_a = math.sqrt(sum(a * a for a in va))
    mag_b = math.sqrt(sum(b * b for b in vb))
    if mag_a <= 1e-6 or mag_b <= 1e-6: return None
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (mag_a * mag_b)))))

def calculate_finger_curl(hand_landmarks):
    finger_joints = [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    curls = []
    for ids in finger_joints:
        if len(hand_landmarks) <= ids[-1]: continue
        if not all(point_valid(hand_landmarks[i]) for i in ids): continue
        angle = angle_between_three_points(hand_landmarks[ids[0]], hand_landmarks[ids[1]], hand_landmarks[ids[2]])
        if angle is not None: curls.append(max(0.0, min(180.0, 180.0 - angle)))
    return sum(curls) / len(curls) if curls else 0.0

def calculate_wrist_twist_proxy(hand_landmarks):
    if len(hand_landmarks) <= 17: return 0.0
    index_mcp, pinky_mcp = hand_landmarks[5], hand_landmarks[17]
    if not point_valid(index_mcp) or not point_valid(pinky_mcp): return 0.0
    dy = pinky_mcp["y"] - index_mcp["y"]
    dx = pinky_mcp["x"] - index_mcp["x"]
    return abs(math.degrees(math.atan2(dy, dx))) % 180.0

def get_joint_value(row, joint_key):
    field_map = {"sh_flex": "shoulder_flexion", "el_flex": "elbow_flexion", "sh_abd": "shoulder_abduction"}
    if joint_key in field_map: return row.get(field_map[joint_key], 0.0)
    if joint_key == "wr_pron": return calculate_wrist_twist_proxy(row.get("hand_landmarks_3d", []))
    if "MCP" in joint_key: return calculate_finger_curl(row.get("hand_landmarks_3d", []))
    return 0.0

# --- DMP KLASS ---
class DMP1D:
    def __init__(self, n_bfs=50, alpha_y=25.0, beta_y=6.25, alpha_s=4.0):
        self.n_bfs, self.alpha_y, self.beta_y, self.alpha_s = n_bfs, alpha_y, beta_y, alpha_s
        self.w = np.zeros(n_bfs)
        self.c = np.exp(-self.alpha_s * np.linspace(0, 1, self.n_bfs))
        self.h = 1.0 / (np.diff(self.c)**2).mean()

    def train(self, t, y):
        tau = t[-1] - t[0]
        if tau <= 0: return
        dy, ddy = np.gradient(y, t), np.gradient(np.gradient(y, t), t)
        y0, g = y[0], y[-1]
        if abs(g - y0) < 1e-4: g += 1e-4
        s = np.exp(-self.alpha_s * (t - t[0]) / tau)
        f_target = (tau**2 * ddy - self.alpha_y * (self.beta_y * (g - y) - tau * dy)) / (g - y0)
        for i in range(self.n_bfs):
            phi = np.exp(-self.h * (s - self.c[i])**2)
            denom = np.sum(phi * s**2)
            self.w[i] = np.sum(phi * s * f_target) / denom if denom > 1e-8 else 0.0

    def generate(self, y0, g, tau, dt=0.02):
        steps = max(int(tau / dt), 2)
        t, y, v = np.linspace(0, tau, steps), np.zeros(steps), 0.0
        y[0], s = y0, np.exp(-self.alpha_s * np.linspace(0, tau, steps) / tau)
        for i in range(1, steps):
            phi = np.exp(-self.h * (s[i] - self.c)**2)
            f_s = np.sum(self.w * phi) / (np.sum(phi) + 1e-8) * s[i]
            dv = (self.alpha_y * (self.beta_y * (g - y[i-1]) - v) + f_s * (g - y0)) / tau
            v += dv * dt
            y[i] = y[i-1] + (v / tau) * dt
        return t, y

def transform_joint(joint_key, angle):
    # Din fixerade logik för att hålla sig inom gränserna
    if joint_key == "el_flex": return max(0.0, min(60.0, (160.0 - angle) * (60.0 / 160.0)))
    if joint_key == "sh_flex": return max(0.0, min(80.0, abs(angle)))
    if joint_key == "sh_abd": return max(5.0, min(45.0, angle))
    if joint_key == "wr_pron": return max(-180.0, min(180.0, -angle))
    return angle

def get_averaged_training_data(patient_id, move_key):
    pattern = f"Camera_testing/json_files/patient_{patient_id}_{move_key}_*.json"
    files = glob.glob(pattern)
    if not files: return None
    
    joint_data = {k: [] for k in TRAINING_FIELD_BY_JOINT.keys()}
    for f in files:
        with open(f, 'r') as file:
            try:
                data = json.load(file)
                for joint in TRAINING_FIELD_BY_JOINT.keys():
                    vals = [get_joint_value(frame, joint) for frame in data]
                    if len(vals) > 5:
                        resampled = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(vals)), vals)
                        joint_data[joint].append(resampled)
            except: continue
    return {k: np.mean(joint_data[k], axis=0) for k in joint_data if joint_data[k]}

def create_sim_recreation(patient_id, ga_data, move_key, output_file):
    avg_data = get_averaged_training_data(patient_id, move_key)
    if not avg_data: return print("Ingen data hittad!")
        
    dt, ga_tau = 0.02, 3.0
    steps = int(ga_tau / dt)
    profile = ga_data.get("movements", {}).get(move_key, {}).get("profile", {})
    t_demo = np.linspace(0, 1, 100)
    
    generated = {}
    for joint_key, y_demo in avg_data.items():
        dmp = DMP1D()
        dmp.train(t_demo, y_demo)
        joint_prof = profile.get(joint_key, {})
        _, y_gen = dmp.generate(joint_prof.get("start_angle", y_demo[0]), joint_prof.get("max_angle", y_demo[-1]), ga_tau, dt)
        generated[joint_key] = y_gen

    final_frames = [{"time": round(t, 3), "commands": [{"joint": k, "angle_deg": round(transform_joint(k, generated[k][i]), 3)} for k in generated.keys()]} for i, t in enumerate(np.linspace(0, ga_tau, steps))]
    
    # VIKTIGASTE ÄNDRINGEN: Wrappa i dict
    output_data = {"subject_id": int(patient_id), "movement": move_key, "frames": final_frames}
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"Rörelse sparad: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ga_profile", required=True)
    parser.add_argument("--patient_id", required=True)
    parser.add_argument("--move", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.ga_profile, 'r') as f:
        ga_data = json.load(f)
    create_sim_recreation(args.patient_id, ga_data, args.move, args.output)
