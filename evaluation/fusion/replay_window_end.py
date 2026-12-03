"""Replay sensor availability at acoustic window completion times.

Audio becomes available at window END, not midpoint.
Thermal tracks still come from an offline full-video background model.
No calibrated association or hardware control is performed.
"""

from pathlib import Path
from bisect import bisect_right
from collections import Counter
import csv
import json

MANIFEST = Path("logs/multimodal_sync_manifest.json")
ACOUSTIC = Path("logs/nov19_acoustic_events")
THERMAL = Path("logs/thermal_tracking_pts")
OUT = Path("logs/multimodal_replay_window_end")
OUT.mkdir(parents=True, exist_ok=True)

MAX_THERMAL_AGE = 0.25
MODES = (
    "BOTH_UNCALIBRATED",
    "ACOUSTIC_ONLY",
    "THERMAL_ONLY",
    "HOLD",
)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def classify(a, t):
    if a and t:
        return "BOTH_UNCALIBRATED"
    if a:
        return "ACOUSTIC_ONLY"
    if t:
        return "THERMAL_ONLY"
    return "HOLD"


print("===== CHECKPOINT 9.5.5: WINDOW-END ALIGNMENT =====")

totals = Counter()
previous_totals = Counter()

for meta in json.loads(MANIFEST.read_text()):
    session = meta["session"]
    label = session.split("_", 2)[-1]

    acoustic = [
        json.loads(line)
        for line in (
            ACOUSTIC / f"{session}.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    thermal_rows = records(
        THERMAL / f"{label}_t60_tracks.csv"
    )
    pts = meta["thermal_frame_pts_sec"]
    offset = (
        meta["logged_thermal_minus_acoustic_ms"] / 1000
    )

    thermal = []
    for row in thermal_rows:
        frame = int(row["frame_index"])
        assert 0 <= frame < len(pts)

        thermal.append({
            "time": float(pts[frame]) + offset,
            "frame": frame,
            "track": int(row["track_id"]),
            "x": float(row["center_x"]),
            "y": float(row["center_y"]),
        })

    thermal.sort(key=lambda v: (v["time"], v["track"]))
    thermal_times = [v["time"] for v in thermal]

    original = records(
        Path("logs/multimodal_replay")
        / f"{session}.csv"
    )

    assert len(acoustic) == len(original) == 60

    rows = []
    counts = Counter()
    previous = Counter(r["mode"] for r in original)

    for event in acoustic:
        center = float(event["timestamp_sec"])
        duration = float(event["window_duration_sec"])
        evaluation_time = center + duration / 2

        # The audio result is available only when the
        # complete analysis window has been received.
        a_valid = bool(
            event["acoustic_cue_eligible"]
            and event["azimuth_deg"] is not None
            and event["track_state"] == "TRACKING"
        )

        index = bisect_right(
            thermal_times, evaluation_time
        ) - 1

        latest = (
            thermal[index] if index >= 0 else None
        )

        age = (
            evaluation_time - latest["time"]
            if latest is not None
            else None
        )

        t_valid = bool(
            latest is not None
            and 0 <= age <= MAX_THERMAL_AGE
        )

        mode = classify(a_valid, t_valid)
        counts[mode] += 1

        rows.append({
            "session": session,
            "window_center_sec": center,
            "decision_time_sec": evaluation_time,
            "mode": mode,
            "acoustic_valid": a_valid,
            "thermal_valid": t_valid,
            "thermal_observation_age_sec": (
                round(age, 6) if t_valid else ""
            ),
            "thermal_track_id": (
                latest["track"] if t_valid else ""
            ),
            "thermal_frame_index": (
                latest["frame"] if t_valid else ""
            ),
            "thermal_x_px": (
                latest["x"] if t_valid else ""
            ),
            "thermal_y_px": (
                latest["y"] if t_valid else ""
            ),
            "acoustic_probability": event[
                "drone_probability"
            ],
            "acoustic_track_state": event[
                "track_state"
            ],
            "acoustic_azimuth_array_deg": (
                event["azimuth_deg"]
                if a_valid else ""
            ),
            "thermal_background_causal": False,
            "same_target_verified": False,
            "ptz_command_authorized": False,
        })

    assert sum(counts.values()) == 60
    assert all(
        r["decision_time_sec"] >=
        r["window_center_sec"] + 0.25
        for r in rows
    )
    assert all(
        not r["ptz_command_authorized"]
        for r in rows
    )

    destination = OUT / f"{session}.csv"
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    totals.update(counts)
    previous_totals.update(previous)

    print(f"\n{label}")
    print(
        "Window-end decisions:",
        dict((mode, counts[mode]) for mode in MODES)
    )
    print("Saved:", destination)

print("\n===== TIMING COMPARISON =====")
print(
    f"{'Mode':<22} {'Midpoint':>10} {'Window end':>12}"
)
print("-" * 47)

for mode in MODES:
    print(
        f"{mode:<22} "
        f"{previous_totals[mode]:10d} "
        f"{totals[mode]:12d}"
    )

assert sum(totals.values()) == 300
assert sum(previous_totals.values()) == 300

print("\nPASS: All 300 window-end decisions generated")
print("PASS: Acoustic results not used before window completion")
print("NOTE: Thermal preprocessing still uses full-video look-ahead")
print("NOTE: Software capture synchronization remains provisional")
print("NOTE: No calibrated target association or PTZ commands")
