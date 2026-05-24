#!/usr/bin/env python3
"""
Compare GA-generated movement shape against recorded subject training trajectories.

This is a diagnostic, not part of runtime. It helps prove whether a GA profile
actually reconstructs the training movement sequence or only matches summary
features such as start/peak/time-to-peak.
"""

import argparse
import importlib.util
import importlib.machinery
import json
import math
from pathlib import Path


def load_module(path):
    # Import replay_profile.py so we can reuse the exact same helper functions.
    loader = importlib.machinery.SourceFileLoader("replay_profile_runtime", str(path))
    spec = importlib.util.spec_from_loader("replay_profile_runtime", loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rmse(a, b):
    # Root mean square error between two normalized curves.
    if not a or len(a) != len(b):
        return math.inf
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def normalize(values):
    # Put any angle curve into 0..1 so shapes can be compared fairly.
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if abs(span) < 1e-6:
        return [0.0 for _ in values]
    return [(v - lo) / span for v in values]


def corr(a, b):
    # Correlation tells us if two curves move in the same pattern over time.
    if len(a) < 3 or len(a) != len(b):
        return 0.0
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da <= 1e-9 or db <= 1e-9:
        return 0.0
    return num / (da * db)


def main():
    # This script prints one line per movement/joint.
    # BAD SHAPE means the GA curve does not follow the training curve well.
    parser = argparse.ArgumentParser(description="Check GA reconstruction quality against training JSON.")
    parser.add_argument("profile", type=Path)
    parser.add_argument("--replay-profile", type=Path, default=Path(__file__).resolve().parents[1] / "replay_profile.py")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    replay = load_module(args.replay_profile)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    movements = profile.get("movements") or {}

    print(f"Profile: {args.profile}")
    print("Lower NRMSE is better. Correlation near 1.0 means GA shape follows training timing.\n")

    for movement, movement_block in movements.items():
        move_profile = movement_block.get("profile") or {}
        print(f"{movement}")
        for joint in replay.MOVE_JOINT_PRESETS.get(movement, replay.DEFAULT_ACTIVE_JOINTS):
            if joint not in move_profile:
                continue
            training = replay.average_training_trajectory(
                str(args.profile),
                profile,
                movement,
                joint,
                duration=args.duration,
                fps=args.fps,
            )
            if not training:
                print(f"  {joint:<12} no training trajectory")
                continue

            p = move_profile[joint]
            ga = replay.smooth_trajectory(
                p["start_angle"],
                p["max_angle"],
                p["smoothness"],
                p["time_to_peak_min"],
                p["time_to_peak_max"],
                args.duration,
                args.fps,
            )
            train_values = [v for _, v in training]
            ga_values = [v for _, v in ga[:len(training)]]
            n_train = normalize(train_values)
            n_ga = normalize(ga_values)
            shape_rmse = rmse(n_train, n_ga)
            shape_corr = corr(n_train, n_ga)
            verdict = "OK"
            if shape_rmse > 0.35 or shape_corr < 0.50:
                verdict = "BAD SHAPE"
            print(
                f"  {joint:<12} NRMSE={shape_rmse:0.3f} corr={shape_corr:0.3f} "
                f"train_range=[{min(train_values):0.1f},{max(train_values):0.1f}] "
                f"GA=[{p['start_angle']:0.1f}->{p['max_angle']:0.1f}] {verdict}"
            )
        print()


if __name__ == "__main__":
    main()
