"""Compare midpoint and window-end acoustic/thermal availability replays.

The sensor synchronization is provisional. Thermal tracks were produced with
full-video look-ahead, so this is not a causal live-system evaluation.
Neither simultaneous availability nor this replay verifies target identity,
angular calibration, or permission to command a physical PTZ camera.
"""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path

MANIFEST = Path("logs/multimodal_sync_manifest.json")
ACOUSTIC = Path("logs/nov19_acoustic_events")
THERMAL = Path("logs/thermal_tracking_pts")
MIDPOINT_OUT = Path("logs/multimodal_replay")
WINDOW_END_OUT = Path("logs/multimodal_replay_window_end")
MAX_THERMAL_AGE = 0.25
MODES = ("BOTH_UNCALIBRATED", "ACOUSTIC_ONLY", "THERMAL_ONLY", "HOLD")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def classify(acoustic_valid, thermal_valid):
    if acoustic_valid and thermal_valid:
        return "BOTH_UNCALIBRATED"
    if acoustic_valid:
        return "ACOUSTIC_ONLY"
    if thermal_valid:
        return "THERMAL_ONLY"
    return "HOLD"


def read_session(meta):
    session = meta["session"]
    acoustic = read_jsonl(ACOUSTIC / f"{session}.jsonl")
    pts = meta["thermal_frame_pts_sec"]
    assert len(acoustic) == 60, session
    assert len(pts) == meta["thermal_frame_count"]
    assert all(a < b for a, b in zip(pts, pts[1:])), session
    offset = meta["logged_thermal_minus_acoustic_ms"] / 1000.0
    label = session.split("_", 2)[-1]
    thermal = []
    for row in read_csv(THERMAL / f"{label}_t60_tracks.csv"):
        frame = int(row["frame_index"])
        if not 0 <= frame < len(pts):
            raise ValueError(f"Thermal index {frame} outside PTS range for {session}")
        thermal.append({
            "timestamp_sec": float(pts[frame]) + offset,
            "frame_index": frame,
            "track_id": int(row["track_id"]),
            "x": float(row["center_x"]),
            "y": float(row["center_y"]),
        })
    thermal.sort(key=lambda row: (row["timestamp_sec"], row["track_id"]))
    return acoustic, pts, thermal


def replay_rows(acoustic, thermal, timing):
    """Return decisions with both original CSV schemas preserved."""
    times = [row["timestamp_sec"] for row in thermal]
    rows = []
    for event in acoustic:
        center = float(event["timestamp_sec"])
        evaluation_time = (
            center if timing == "midpoint"
            else center + float(event["window_duration_sec"]) / 2
        )
        acoustic_valid = bool(
            event["acoustic_cue_eligible"]
            and event["azimuth_deg"] is not None
            and event["track_state"] == "TRACKING"
        )
        index = bisect_right(times, evaluation_time) - 1
        latest = thermal[index] if index >= 0 else None
        age = evaluation_time - latest["timestamp_sec"] if latest is not None else None
        thermal_valid = bool(latest is not None and 0 <= age <= MAX_THERMAL_AGE)
        mode = classify(acoustic_valid, thermal_valid)
        if timing == "midpoint":
            rows.append({
                "session": event.get("_session"),
                "timestamp_sec": center,
                "mode": mode,
                "acoustic_valid": acoustic_valid,
                "thermal_valid": thermal_valid,
                "drone_probability": event["drone_probability"],
                "acoustic_state": event["track_state"],
                "acoustic_azimuth_array_deg": event["azimuth_deg"] if acoustic_valid else None,
                "thermal_track_id": latest["track_id"] if thermal_valid else None,
                "thermal_frame_index": latest["frame_index"] if thermal_valid else None,
                "thermal_age_sec": round(age, 4) if thermal_valid else None,
                "thermal_x_px": latest["x"] if thermal_valid else None,
                "thermal_y_px": latest["y"] if thermal_valid else None,
                "angularly_calibrated": False,
                "same_target_verified": False,
                "ptz_command_authorized": False,
            })
        else:
            rows.append({
                "session": event.get("_session"),
                "window_center_sec": center,
                "decision_time_sec": evaluation_time,
                "mode": mode,
                "acoustic_valid": acoustic_valid,
                "thermal_valid": thermal_valid,
                "thermal_observation_age_sec": round(age, 6) if thermal_valid else "",
                "thermal_track_id": latest["track_id"] if thermal_valid else "",
                "thermal_frame_index": latest["frame_index"] if thermal_valid else "",
                "thermal_x_px": latest["x"] if thermal_valid else "",
                "thermal_y_px": latest["y"] if thermal_valid else "",
                "acoustic_probability": event["drone_probability"],
                "acoustic_track_state": event["track_state"],
                "acoustic_azimuth_array_deg": event["azimuth_deg"] if acoustic_valid else "",
                "thermal_background_causal": False,
                "same_target_verified": False,
                "ptz_command_authorized": False,
            })
    assert len(rows) == 60
    assert all(not row["ptz_command_authorized"] for row in rows)
    if timing == "window-end":
        assert all(
            row["decision_time_sec"] >= row["window_center_sec"] + 0.25
            for row in rows
        )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay_session(meta, timing):
    session = meta["session"]
    acoustic, pts, thermal = read_session(meta)
    # Pass the filename's session ID explicitly without modifying source JSONL files.
    for event in acoustic:
        event["_session"] = session
    rows = replay_rows(acoustic, thermal, timing)
    counts = Counter(row["mode"] for row in rows)
    destination = (MIDPOINT_OUT if timing == "midpoint" else WINDOW_END_OUT) / f"{session}.csv"
    write_csv(destination, rows)
    if timing == "midpoint":
        summary = {
            "session": session,
            "acoustic_windows": len(acoustic),
            "thermal_timestamped_frames": len(pts),
            "thermal_confirmed_observations": len(thermal),
            "counts": {mode: counts[mode] for mode in MODES},
            "timeline_csv": destination.as_posix(),
            "synchronization_status": "provisional_software_timestamps",
            "angularly_calibrated": False,
            "same_target_verified": False,
        }
        (MIDPOINT_OUT / f"{session}_summary.json").write_text(json.dumps(summary, indent=2))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", choices=("midpoint", "window-end", "both"), default="both")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    assert len(manifest) == 5
    if args.timing in ("both", "midpoint"):
        midpoint = Counter()
        for meta in manifest:
            midpoint.update(replay_session(meta, "midpoint"))
        print("Midpoint replay:", {mode: midpoint[mode] for mode in MODES})
    if args.timing in ("both", "window-end"):
        window_end = Counter()
        for meta in manifest:
            window_end.update(replay_session(meta, "window-end"))
        print("Window-end replay:", {mode: window_end[mode] for mode in MODES})
    print("PASS: Five sessions processed per selected timing mode")
    print("NOTE: Thermal background look-ahead and provisional synchronization remain")
    print("NOTE: No verified same-target association or physical PTZ commands")


if __name__ == "__main__":
    main()
