#!/usr/bin/env python3
"""
live_replay_queue.py
--------------------
Starts the camera app in Live mode, watches the camera bridge JSON, and replays
stable subject/movement selections one at a time.

Default is dry-run only. Real CAN requires both --real and SEND_TO_LIMB=1.
"""

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MEDIAPIPE_ROOT = REPO_ROOT.parent

# The camera writes the latest selected subject/movement to this JSON file.
SELECTION_JSON = SCRIPT_DIR / "json_files" / "robot_bridge" / "latest_limb_selection.json"

# This script generates the actual robot command plan.
REPLAY_PROFILE = REPO_ROOT / "replay_profile.py"

# This starts the compiled C++ camera program.
RUN_CAMERA = SCRIPT_DIR / "run_camera_mac.sh"

# Dry-run command JSON files are saved here for checking.
OUTPUT_DIR = SCRIPT_DIR / "json_files" / "robot_command_tests"

# PyBullet simulation that should be opened for preview/replay.
# IMPORTANT: this must be the HT25 simulation, not simTestDVA513.py.
# The handover folder includes HT25_simulation locally. If somebody keeps the
# simulation elsewhere, they can override this with LIMB_HT25_SIM_DIR.
SIMULATION_DIR = Path(os.environ.get("LIMB_HT25_SIM_DIR", REPO_ROOT / "HT25_simulation"))
SIMULATION_APP = SIMULATION_DIR / "simulation.py"

# This script only sends UDP commands to the simulation window.
# Do not change this to simulation.py.
SIMULATION_SCRIPT = SCRIPT_DIR / "send_command_plan_to_ht25_sim.py"


def log(args, message, *, force=False, file=None):
    """Print only important messages when quiet mode is enabled."""
    if force or not getattr(args, "quiet", False):
        print(message, flush=True, file=file)


def epoch_ms():
    return int(time.time() * 1000)


def ms_delta(end_ms, start_ms):
    if not isinstance(end_ms, (int, float)) or not isinstance(start_ms, (int, float)):
        return ""
    return round(float(end_ms) - float(start_ms), 3)


def append_latency_log(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "logged_epoch_ms",
        "subject_id",
        "movement",
        "fps",
        "trajectory_source",
        "angle_profile",
        "camera_timestamp_s",
        "camera_processing_ms",
        "camera_written_epoch_ms",
        "queue_seen_epoch_ms",
        "queue_enqueued_epoch_ms",
        "replay_start_epoch_ms",
        "replay_end_epoch_ms",
        "sim_start_epoch_ms",
        "sim_end_epoch_ms",
        "camera_to_queue_ms",
        "queue_wait_to_replay_ms",
        "replay_build_ms",
        "replay_to_sim_start_ms",
        "sim_send_ms",
        "total_camera_to_replay_end_ms",
        "total_camera_to_sim_end_ms",
    ]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def load_selection(path: Path, quiet: bool = False):
    # Read the latest camera result.
    # If the file is missing or half-written, just wait and try again.
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

    # We accept both subject_id and patient_id so older camera JSON still works.
    subject_id = data.get("subject_id") or data.get("subjectId") or data.get("patient_id") or data.get("patientId")
    movement = data.get("movement") or data.get("movement_name")
    ga_file = data.get("ga_file") or data.get("ga_profile") or ""
    score = data.get("score")
    timestamp = data.get("timestamp_s") or data.get("timestamp")
    identity_verified = data.get("identity_verified", True)
    camera_written_epoch_ms = data.get("camera_written_epoch_ms")
    queue_seen_epoch_ms = epoch_ms()

    if not subject_id or movement not in {"move1", "move2", "move3"}:
        return None
    if identity_verified is False:
        if not quiet:
            print("[QUEUE] Ignoring selection because subject identity is not verified yet.", flush=True)
        return None

    # Sometimes ga_file contains "...json#move1". We only need the JSON path.
    profile = str(ga_file).split("#", 1)[0]
    if not profile or not Path(profile).exists():
        subject_profile = SCRIPT_DIR / "json_files" / "ga_profiles" / f"subject_{subject_id}_profile.json"
        patient_profile = SCRIPT_DIR / "json_files" / "ga_profiles" / f"patient_{subject_id}_profile.json"
        profile = str(subject_profile if subject_profile.exists() else patient_profile)

    if not Path(profile).exists():
        if not quiet:
            print(f"[QUEUE] Ignoring selection, missing GA profile: {profile}", flush=True)
        return None

    return {
        "subject_id": int(subject_id),
        # Keep this alias because some older helper code still expects it.
        "patient_id": int(subject_id),
        "movement": movement,
        "profile": profile,
        "score": score,
        "identity_verified": bool(identity_verified),
        "timestamp": timestamp,
        "camera_processing_ms": data.get("camera_processing_ms"),
        "camera_written_epoch_ms": camera_written_epoch_ms,
        "queue_seen_epoch_ms": queue_seen_epoch_ms,
        "camera_to_queue_ms": ms_delta(queue_seen_epoch_ms, camera_written_epoch_ms),
        "signature": f"{subject_id}:{movement}",
    }


def start_camera_process(subject_id=None):
    # Start the camera program.
    # If subject_id is None, keep stdin attached so the normal C++ menu is shown.
    # If subject_id is set, auto-select Live mode and lock/auto the subject ID.
    if not RUN_CAMERA.exists():
        raise FileNotFoundError(f"Missing camera runner: {RUN_CAMERA}")

    if subject_id is None:
        return subprocess.Popen([str(RUN_CAMERA)], cwd=str(MEDIAPIPE_ROOT))

    proc = subprocess.Popen([str(RUN_CAMERA)], cwd=str(MEDIAPIPE_ROOT), stdin=subprocess.PIPE, text=True)
    try:
        proc.stdin.write("2\n")
        proc.stdin.write(f"{subject_id}\n")
        proc.stdin.flush()
    except BrokenPipeError:
        pass
    return proc


def selection_watcher(args, work_queue: queue.Queue, stop_event: threading.Event):
    # This thread watches the bridge JSON and adds stable selections to a queue.
    last_seen_timestamp = None
    last_enqueued_signature = None
    last_enqueued_time = 0.0
    stable_signature = None
    stable_count = 0

    while not stop_event.is_set():
        selection = load_selection(args.selection_json, args.quiet)
        if not selection:
            time.sleep(args.poll_seconds)
            continue

        timestamp = selection.get("timestamp")
        signature = selection["signature"]
        if timestamp == last_seen_timestamp:
            time.sleep(args.poll_seconds)
            continue
        last_seen_timestamp = timestamp

        # Require the same subject/movement a few times before replaying it.
        if signature == stable_signature:
            stable_count += 1
        else:
            stable_signature = signature
            stable_count = 1

        if stable_count < args.stable_updates:
            time.sleep(args.poll_seconds)
            continue

        # Lower score is better. If it is too high, the match is probably weak.
        score = selection.get("score")
        if isinstance(score, (int, float)) and score > args.max_score:
            log(
                args,
                f"[QUEUE] Waiting, weak movement match Subject {selection['subject_id']} / "
                f"{selection['movement']} (score={score:.3f}, max={args.max_score})",
            )
            time.sleep(args.poll_seconds)
            continue

        # Do not spam the same movement over and over.
        now = time.monotonic()
        same_as_last = signature == last_enqueued_signature
        if same_as_last and now - last_enqueued_time < args.same_selection_cooldown:
            time.sleep(args.poll_seconds)
            continue

        selection["queue_enqueued_epoch_ms"] = epoch_ms()
        work_queue.put(selection)
        last_enqueued_signature = signature
        last_enqueued_time = now
        log(
            args,
            f"[QUEUE] Added Subject {selection['subject_id']} / {selection['movement']} "
            f"(score={selection.get('score')})",
        )
        time.sleep(args.poll_seconds)


def run_replay(args, selection):
    # Build the command that calls replay_profile.py.
    # It is dry-run unless --real is used.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_json = OUTPUT_DIR / "latest_live_queue_commands.json"
    cmd = [
        sys.executable,
        str(REPLAY_PROFILE),
        selection["profile"],
        selection["movement"],
        "--duration",
        str(args.duration),
        "--fps",
        str(args.fps),
        "--init-delay",
        str(args.init_delay),
        "--velocity",
        str(args.velocity),
        "--max-deg-per-sec",
        str(args.max_deg_per_sec),
        "--trajectory-source",
        args.trajectory_source,
        "--angle-profile",
        args.angle_profile,
        "--output-json",
        str(output_json),
    ]
    if args.training_file_filter:
        cmd.extend(["--training-file-filter", args.training_file_filter])
    if args.reset_at_end:
        cmd.append("--reset-at-end")

    if not args.real:
        cmd.append("--dry-run")

    log(
        args,
        f"[REPLAY] {'REAL CAN' if args.real else 'dry-run'} Subject "
        f"{selection['subject_id']} / {selection['movement']}",
    )
    replay_start_ms = epoch_ms()
    result = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=False,
        stdout=subprocess.DEVNULL if args.quiet else None,
    )
    replay_end_ms = epoch_ms()
    sim_start_ms = ""
    sim_end_ms = ""
    if args.simulate and result.returncode == 0:
        sim_start_ms, sim_end_ms = run_simulation(args, output_json)

    camera_written_ms = selection.get("camera_written_epoch_ms")
    row = {
        "logged_epoch_ms": epoch_ms(),
        "subject_id": selection["subject_id"],
        "movement": selection["movement"],
        "fps": args.fps,
        "trajectory_source": args.trajectory_source,
        "angle_profile": args.angle_profile,
        "camera_timestamp_s": selection.get("timestamp"),
        "camera_processing_ms": selection.get("camera_processing_ms"),
        "camera_written_epoch_ms": camera_written_ms,
        "queue_seen_epoch_ms": selection.get("queue_seen_epoch_ms"),
        "queue_enqueued_epoch_ms": selection.get("queue_enqueued_epoch_ms"),
        "replay_start_epoch_ms": replay_start_ms,
        "replay_end_epoch_ms": replay_end_ms,
        "sim_start_epoch_ms": sim_start_ms,
        "sim_end_epoch_ms": sim_end_ms,
        "camera_to_queue_ms": selection.get("camera_to_queue_ms"),
        "queue_wait_to_replay_ms": ms_delta(replay_start_ms, selection.get("queue_enqueued_epoch_ms")),
        "replay_build_ms": ms_delta(replay_end_ms, replay_start_ms),
        "replay_to_sim_start_ms": ms_delta(sim_start_ms, replay_end_ms),
        "sim_send_ms": ms_delta(sim_end_ms, sim_start_ms),
        "total_camera_to_replay_end_ms": ms_delta(replay_end_ms, camera_written_ms),
        "total_camera_to_sim_end_ms": ms_delta(sim_end_ms, camera_written_ms),
    }
    append_latency_log(args.latency_log, row)
    log(args, f"[LATENCY] Logged replay timing: {args.latency_log}")


def profile_for_subject(subject_id: int) -> Path:
    # Prefer current subject_ naming, but keep patient_ support for existing GA
    # files. If both exist, use the newest one so regenerated GA files are picked
    # up even if only the legacy patient_ filename was updated.
    candidates = [
        SCRIPT_DIR / "json_files" / "ga_profiles" / f"subject_{subject_id}_profile.json",
        SCRIPT_DIR / "json_files" / "ga_profiles" / f"patient_{subject_id}_profile.json",
    ]
    existing = [candidate for candidate in candidates if candidate.exists()]
    if existing:
        return max(existing, key=lambda path: path.stat().st_mtime)
    raise FileNotFoundError(f"No GA profile found for Subject {subject_id}: {candidates}")


def find_simulation_python(args):
    # The UDP sender only needs standard Python, but keeping this option makes
    # it possible to run a different simulation helper later without changing
    # the queue code.
    if args.simulation_python:
        return Path(args.simulation_python)
    for candidate in [
        SIMULATION_DIR / ".venv" / "bin" / "python",
        SIMULATION_DIR / ".mamba_limb_sim" / "bin" / "python",
        SIMULATION_DIR / ".venv_limb_sim311" / "bin" / "python",
        SIMULATION_DIR / ".venv_limb_sim" / "bin" / "python",
    ]:
        if candidate.exists():
            return candidate
    return Path(sys.executable)


def simulation_is_running():
    # pgrep is only used to avoid opening duplicate PyBullet windows.
    try:
        result = subprocess.run(
            ["pgrep", "-f", str(SIMULATION_APP)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode == 0
    except OSError:
        return False


def ensure_simulation_window(args):
    # The replay sender only sends UDP. This starts the real PyBullet window
    # when --simulate is used from run_live_ga_queue.sh.
    if not SIMULATION_APP.exists():
        log(args, f"[SIM] Missing simulation app: {SIMULATION_APP}", force=True)
        return None
    if simulation_is_running():
        log(args, f"[SIM] HT25 PyBullet simulation already running: {SIMULATION_APP}")
        return None

    sim_python = find_simulation_python(args)
    cmd = [str(sim_python), str(SIMULATION_APP), "--no-sensors", "--udp-camera"]
    log(args, f"[SIM] Opening HT25 PyBullet simulation: {SIMULATION_APP}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SIMULATION_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(cmd, cwd=str(SIMULATION_DIR), env=env)
    time.sleep(3.0)
    if proc.poll() is not None:
        log(
            args,
            f"[SIM] PyBullet simulation exited immediately with code {proc.returncode}. "
            "Check that pybullet/pygame are installed in the selected simulation Python.",
            force=True,
        )
    return proc


def run_simulation(args, command_json: Path):
    # The camera/replay JSON stays in degrees. This only sends UDP messages to
    # the HT25 simulation.py window started by ensure_simulation_window().
    simulation_script = Path(args.simulation_script)
    if not simulation_script.exists():
        log(args, f"[SIM] Missing simulation script: {simulation_script}", force=True)
        return "", ""

    sim_python = find_simulation_python(args)
    cmd = [
        str(sim_python),
        str(simulation_script),
        str(command_json),
        "--speed",
        str(args.sim_speed),
        "--start-hold",
        str(args.sim_start_hold),
        "--hold-end",
        str(args.sim_hold_end),
    ]
    if args.sim_direct:
        cmd.append("--direct")
    if args.sim_table_start:
        cmd.append("--table-start")

    log(args, f"[SIM] Sending UDP replay to HT25 simulation: {SIMULATION_APP}")
    log(args, f"[SIM] Command JSON: {command_json}")
    sim_start_ms = epoch_ms()
    subprocess.run(
        cmd,
        cwd=str(simulation_script.parent),
        check=False,
        stdout=subprocess.DEVNULL if args.quiet else None,
    )
    return sim_start_ms, epoch_ms()


def replay_worker(args, work_queue: queue.Queue, stop_event: threading.Event):
    # This thread takes queued selections and replays them one at a time.
    while not stop_event.is_set():
        try:
            selection = work_queue.get(timeout=0.25)
        except queue.Empty:
            continue

        # Replay every stable movement in order. Earlier versions kept only the
        # newest queued item, which could skip a correctly detected move2.
        run_replay(args, selection)
        work_queue.task_done()


def main():
    # Command line settings for live replay.
    parser = argparse.ArgumentParser(description="Camera live -> queued subject GA replay bridge")
    parser.add_argument("--no-camera", action="store_true", help="Do not start camera; only watch bridge JSON.")
    parser.add_argument("--replay-once", action="store_true", help="Replay one selected subject/movement without starting the camera.")
    parser.add_argument("--movement", choices=["move1", "move2", "move3"], help="Movement to use with --replay-once.")
    parser.add_argument("--real", action="store_true", help="Send real CAN commands. Requires SEND_TO_LIMB=1.")
    parser.add_argument("--subject-id", "--patient-id", dest="subject_id", type=int, default=None, help="Skip the menu and start Live mode with this subject ID. Use 0 for auto-identify.")
    parser.add_argument("--selection-json", type=Path, default=SELECTION_JSON)
    parser.add_argument("--latency-log", type=Path, default=SCRIPT_DIR / "json_files" / "latency_logs" / "live_latency.csv")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--init-delay", type=float, default=0.0)
    parser.add_argument("--velocity", type=float, default=8.0)
    parser.add_argument("--max-deg-per-sec", type=float, default=8.0)
    parser.add_argument("--reset-at-end", action="store_true", help="Reset joints to 0 after each replay. Default leaves the final pose visible.")
    parser.add_argument("--training-file-filter", default=None, help="Only use raw training JSON files whose name contains this text, for example set2.")
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument("--stable-updates", type=int, default=2)
    parser.add_argument("--same-selection-cooldown", type=float, default=8.0)
    parser.add_argument("--max-score", type=float, default=320.0)
    parser.add_argument(
        "--trajectory-source",
        choices=["training", "guided_training", "raw_training", "hybrid", "template", "waypoints", "ga"],
        default="hybrid",
        help="hybrid=validated GA style plus training shape; guided_training=selected training frames plus light GA amplitude.",
    )
    parser.add_argument(
        "--angle-profile",
        choices=["robot", "simulation"],
        default=None,
        help="robot=conservative real LIMB ranges; simulation=larger PyBullet-only preview ranges. Default: simulation with --simulate, otherwise robot.",
    )
    parser.add_argument("--simulate", action="store_true", help="After each dry-run replay, open/run the PyBullet simulation with the generated command JSON.")
    parser.add_argument("--simulation-script", type=Path, default=SIMULATION_SCRIPT)
    parser.add_argument("--simulation-python", type=Path, default=None)
    parser.add_argument("--sim-speed", type=float, default=1.0)
    parser.add_argument("--sim-start-hold", type=float, default=0.8)
    parser.add_argument("--sim-hold-end", type=float, default=1.0)
    parser.add_argument("--sim-direct", action="store_true", help="Run simulation without GUI, useful for tests.")
    parser.add_argument("--sim-table-start", action="store_true", default=True, help="Start simulation from seated/table pose.")
    parser.add_argument("--quiet", action="store_true", help="Keep terminal output minimal; latency CSV and command JSON are still written.")
    args = parser.parse_args()
    if args.angle_profile is None:
        args.angle_profile = "simulation" if args.simulate and not args.real else "robot"

    # Extra safety: real CAN needs both --real and SEND_TO_LIMB=1.
    if args.real and os.environ.get("SEND_TO_LIMB") != "1":
        print("[SAFE STOP] Real CAN requires SEND_TO_LIMB=1.", file=sys.stderr)
        return 1

    if not REPLAY_PROFILE.exists():
        print(f"[ERROR] Missing replay script: {REPLAY_PROFILE}", file=sys.stderr)
        return 1

    if args.replay_once:
        if not args.subject_id or args.subject_id <= 0 or not args.movement:
            print("[ERROR] --replay-once needs --subject-id N --movement move1|move2|move3", file=sys.stderr)
            return 1
        if args.simulate:
            ensure_simulation_window(args)
        selection = {
            "subject_id": args.subject_id,
            "patient_id": args.subject_id,
            "movement": args.movement,
            "profile": str(profile_for_subject(args.subject_id)),
            "score": 0.0,
            "identity_verified": True,
            "timestamp": time.time(),
            "signature": f"{args.subject_id}:{args.movement}",
        }
        run_replay(args, selection)
        return 0

    stop_event = threading.Event()
    work_queue: queue.Queue = queue.Queue()
    camera_proc = None
    simulation_proc = None

    try:
        if args.simulate:
            simulation_proc = ensure_simulation_window(args)

        if not args.no_camera:
            # Avoid replaying a stale selection from a previous run.
            try:
                args.selection_json.unlink()
            except FileNotFoundError:
                pass
            if args.subject_id is None:
                log(args, "[START] Starting camera with the normal Training/Live menu...", force=True)
            else:
                log(args, "[START] Starting camera in Live mode...", force=True)
            camera_proc = start_camera_process(args.subject_id)
        else:
            log(args, "[START] Watching existing camera bridge JSON only.", force=True)

        watcher = threading.Thread(target=selection_watcher, args=(args, work_queue, stop_event), daemon=True)
        worker = threading.Thread(target=replay_worker, args=(args, work_queue, stop_event), daemon=True)
        watcher.start()
        worker.start()

        while True:
            if camera_proc and camera_proc.poll() is not None:
                log(args, f"[STOP] Camera exited with code {camera_proc.returncode}", force=True)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        log(args, "\n[STOP] Stopping live replay queue...", force=True)
    finally:
        stop_event.set()
        if camera_proc and camera_proc.poll() is None:
            camera_proc.terminate()
        # If this script opened the simulation window, leave it open instead of
        # killing it. That makes it easier to inspect the last robot pose.
        _ = simulation_proc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
