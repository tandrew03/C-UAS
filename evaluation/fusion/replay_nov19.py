"""Timestamp-aligned acoustic/thermal availability replay.

Observational only:
- no angular fusion without calibration
- no assertion of same-target association
- no PTZ commands
"""

from pathlib import Path
from bisect import bisect_right
from collections import Counter
import csv
import json

MANIFEST = Path("logs/multimodal_sync_manifest.json")
ACOUSTIC = Path("logs/nov19_acoustic_events")
THERMAL = Path("logs/thermal_tracking_pts")
OUTPUT = Path("logs/multimodal_replay")
OUTPUT.mkdir(parents=True, exist_ok=True)

# At approximately 9 FPS, this permits short observation gaps.
# A thermal track must have a recent confirmed update.
MAX_THERMAL_AGE = 0.25

MODES = [
    "BOTH_UNCALIBRATED",
    "ACOUSTIC_ONLY",
    "THERMAL_ONLY",
    "HOLD",
]


def read_jsonl(path):
    with path.open() as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def read_thermal(session, pts, offset):
    label = session.split("_", 2)[-1]
    path = THERMAL / f"{label}_t60_tracks.csv"

    observations = []

    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["frame_index"])

            if not 0 <= idx < len(pts):
                raise ValueError(
                    f"Thermal index {idx} outside "
                    f"PTS range for {session}"
                )

            observations.append({
                "timestamp_sec": float(pts[idx]) + offset,
                "frame_index": idx,
                "track_id": int(row["track_id"]),
                "x": float(row["center_x"]),
                "y": float(row["center_y"]),
            })

    observations.sort(
        key=lambda r: (
            r["timestamp_sec"],
            r["track_id"],
        )
    )

    return observations


def replay_session(meta):
    session = meta["session"]
    audio_path = ACOUSTIC / f"{session}.jsonl"
    acoustic = read_jsonl(audio_path)

    assert len(acoustic) == 60, session

    pts = meta["thermal_frame_pts_sec"]
    assert len(pts) == meta["thermal_frame_count"]
    assert all(
        a < b for a, b in zip(pts, pts[1:])
    ), f"Non-increasing thermal PTS: {session}"

    # Thermal start relative to audio's logged start.
    # This is provisional software synchronization.
    offset = (
        meta["logged_thermal_minus_acoustic_ms"]
        / 1000.0
    )

    thermal = read_thermal(session, pts, offset)
    times = [r["timestamp_sec"] for r in thermal]

    rows = []

    for event in acoustic:
        t = float(event["timestamp_sec"])

        # Acoustic tracking validity comes from the actual
        # classifier-supervised bearing tracker.
        a_valid = bool(
            event["acoustic_cue_eligible"]
            and event["azimuth_deg"] is not None
            and event["track_state"] == "TRACKING"
        )

        # Find the latest thermal observation at or before
        # this acoustic timestamp. Do not use future frames.
        idx = bisect_right(times, t) - 1

        latest = (
            thermal[idx] if idx >= 0 else None
        )

        thermal_age = (
            t - latest["timestamp_sec"]
            if latest is not None else None
        )

        t_valid = bool(
            latest is not None
            and 0 <= thermal_age <= MAX_THERMAL_AGE
        )

        if a_valid and t_valid:
            mode = "BOTH_UNCALIBRATED"
        elif a_valid:
            mode = "ACOUSTIC_ONLY"
        elif t_valid:
            mode = "THERMAL_ONLY"
        else:
            mode = "HOLD"

        rows.append({
            "session": session,
            "timestamp_sec": t,
            "mode": mode,
            "acoustic_valid": a_valid,
            "thermal_valid": t_valid,
            "drone_probability": event["drone_probability"],
            "acoustic_state": event["track_state"],
            "acoustic_azimuth_array_deg": (
                event["azimuth_deg"] if a_valid else None
            ),
            "thermal_track_id": (
                latest["track_id"] if t_valid else None
            ),
            "thermal_frame_index": (
                latest["frame_index"] if t_valid else None
            ),
            "thermal_age_sec": (
                round(thermal_age, 4)
                if t_valid else None
            ),
            "thermal_x_px": (
                latest["x"] if t_valid else None
            ),
            "thermal_y_px": (
                latest["y"] if t_valid else None
            ),
            "angularly_calibrated": False,
            "same_target_verified": False,
            "ptz_command_authorized": False,
        })

    counts = Counter(row["mode"] for row in rows)

    csv_path = OUTPUT / f"{session}.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "session": session,
        "acoustic_windows": len(acoustic),
        "thermal_timestamped_frames": len(pts),
        "thermal_confirmed_observations": len(thermal),
        "counts": {
            mode: counts[mode] for mode in MODES
        },
        "timeline_csv": csv_path.as_posix(),
        "synchronization_status":
            "provisional_software_timestamps",
        "angularly_calibrated": False,
        "same_target_verified": False,
    }

    (OUTPUT / f"{session}_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    assert sum(counts.values()) == 60
    assert all(
        not r["ptz_command_authorized"]
        for r in rows
    )

    return summary


def main():
    manifest = json.loads(MANIFEST.read_text())
    assert len(manifest) == 5

    print("===== CHECKPOINT 9.4.8: REAL MULTIMODAL REPLAY =====")
    print("Thermal observation maximum age:", MAX_THERMAL_AGE)
    print("Timestamp alignment: PROVISIONAL")
    print("Angular fusion: DISABLED")
    print("PTZ commands: DISABLED")

    results = [
        replay_session(meta)
        for meta in manifest
    ]

    print("\n===== MULTIMODAL SESSION COMPARISON =====")
    print(
        f"{'Session':<24} "
        f"{'Both*':>6} "
        f"{'A only':>7} "
        f"{'T only':>7} "
        f"{'Hold':>6}"
    )
    print("-" * 56)

    totals = Counter()

    for r in results:
        c = r["counts"]
        totals.update(c)
        name = r["session"].split("_", 2)[-1]

        print(
            f"{name:<24} "
            f"{c['BOTH_UNCALIBRATED']:6d} "
            f"{c['ACOUSTIC_ONLY']:7d} "
            f"{c['THERMAL_ONLY']:7d} "
            f"{c['HOLD']:6d}"
        )

    print("\n===== TOTALS =====")
    for mode in MODES:
        print(f"{mode}: {totals[mode]}")

    print("\nPASS: Five real multimodal timelines exported")
    print(
        "*Both means simultaneous sensor availability, "
        "NOT verified same-target fusion."
    )


if __name__ == "__main__":
    main()
