#!/usr/bin/env python3
"""Print a small summary of LIMB live latency CSV logs."""

import argparse
import csv
import statistics
from pathlib import Path


DEFAULT_LOG = (
    Path(__file__).resolve().parent
    / "json_files"
    / "latency_logs"
    / "live_latency.csv"
)


def as_float(value):
    try:
        if value in ("", None):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def describe(name, values):
    values = [value for value in values if value is not None]
    if not values:
        print(f"{name}: no samples")
        return
    print(
        f"{name}: n={len(values)} "
        f"mean={statistics.mean(values):.1f} ms "
        f"median={statistics.median(values):.1f} ms "
        f"p95={percentile(values, 0.95):.1f} ms "
        f"max={max(values):.1f} ms"
    )


def main():
    parser = argparse.ArgumentParser(description="Summarize LIMB latency CSV logs.")
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args()

    if not args.csv_path.exists():
        raise SystemExit(f"Missing latency log: {args.csv_path}")

    rows = list(csv.DictReader(args.csv_path.open("r", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"No rows in latency log: {args.csv_path}")

    print(f"Latency log: {args.csv_path}")
    print(f"Rows: {len(rows)}")
    print()

    fields = [
        "camera_processing_ms",
        "camera_to_queue_ms",
        "queue_wait_to_replay_ms",
        "replay_build_ms",
        "sim_send_ms",
        "total_camera_to_replay_end_ms",
        "total_camera_to_sim_end_ms",
    ]
    for field in fields:
        describe(field, [as_float(row.get(field)) for row in rows])


if __name__ == "__main__":
    main()
