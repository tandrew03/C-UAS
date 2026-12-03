"""Translate recorded sensor results into application events.

This adapter is intentionally offline. It does not submit database
records or issue gimbal commands.
"""

import argparse
import csv
import json
from pathlib import Path


FRAME_WIDTH = 160
FRAME_HEIGHT = 120


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def optional_float(value):
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def optional_int(value):
    if value is None or str(value).strip() == "":
        return None
    return int(value)


def as_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def build_event(fusion_row, acoustic_row):
    session = fusion_row["session"]

    center_time = float(fusion_row["window_center_sec"])
    decision_time = float(fusion_row["decision_time_sec"])

    if decision_time < center_time:
        raise ValueError("Decision occurs before window center")

    probability = optional_float(
        fusion_row["acoustic_probability"]
    )

    if acoustic_row is not None:
        acoustic_probability = optional_float(
            acoustic_row.get("drone_probability")
        )
        detected = as_bool(acoustic_row.get("drone_detected"))
        track_state = acoustic_row.get("track_state")
        raw_azimuth = optional_float(
            acoustic_row.get("raw_azimuth_deg")
        )
        bearing = optional_float(
            acoustic_row.get("azimuth_deg")
        )
        frame = acoustic_row.get("coordinate_frame")
        cue_eligible = as_bool(
            acoustic_row.get("acoustic_cue_eligible")
        )
        reason = acoustic_row.get("reason")
    else:
        acoustic_probability = probability
        detected = None
        track_state = fusion_row.get("acoustic_track_state")
        raw_azimuth = None
        bearing = optional_float(
            fusion_row.get("acoustic_azimuth_array_deg")
        )
        frame = "uma16_array_local"
        cue_eligible = as_bool(
            fusion_row.get("acoustic_valid")
        )
        reason = "Original acoustic event unavailable"

    if (
        acoustic_row is not None
        and probability is not None
        and acoustic_probability is not None
        and abs(probability - acoustic_probability) > 0.00001
    ):
        raise ValueError(
            f"Acoustic/fusion probability mismatch: {session}"
        )

    if acoustic_row is not None:
        if cue_eligible != as_bool(fusion_row["acoustic_valid"]):
            raise ValueError(
                f"Acoustic eligibility mismatch: {session}"
            )

    x = optional_float(fusion_row.get("thermal_x_px"))
    y = optional_float(fusion_row.get("thermal_y_px"))

    thermal_valid = as_bool(fusion_row["thermal_valid"])

    if thermal_valid and (x is None or y is None):
        raise ValueError(
            "Thermal observation is valid but has no coordinates"
        )

    if x is not None and not 0 <= x <= FRAME_WIDTH:
        raise ValueError("Thermal x outside image")

    if y is not None and not 0 <= y <= FRAME_HEIGHT:
        raise ValueError("Thermal y outside image")

    thermal = {
        "available": thermal_valid,
        "source": "thermal_motion",
        "verified_drone": False,
        "frame_index": optional_int(
            fusion_row.get("thermal_frame_index")
        ),
        "track_id": optional_int(
            fusion_row.get("thermal_track_id")
        ),
        "center_x_px": x,
        "center_y_px": y,
        "center_x_normalized": (
            round(x / FRAME_WIDTH, 6) if x is not None else None
        ),
        "center_y_normalized": (
            round(y / FRAME_HEIGHT, 6) if y is not None else None
        ),
        "image_width": FRAME_WIDTH,
        "image_height": FRAME_HEIGHT,
        "observation_age_sec": optional_float(
            fusion_row.get("thermal_observation_age_sec")
        ),
        "background_causal": as_bool(
            fusion_row.get("thermal_background_causal")
        ),
    }

    return {
        "schema_version": 1,
        "event_type": "multimodal_observation",
        "source": "recorded_replay",
        "session": session,
        "window_center_sec": center_time,
        "decision_time_sec": decision_time,
        "acoustic": {
            "drone_probability": acoustic_probability,
            "drone_detected": detected,
            "track_state": track_state,
            "raw_azimuth_deg": raw_azimuth,
            "accepted_azimuth_deg": bearing,
            "coordinate_frame": frame,
            "directional_cue_eligible": cue_eligible,
            "reason": reason,
        },
        "thermal": thermal,
        "fusion": {
            "mode": fusion_row["mode"],
            "acoustic_cue_valid": as_bool(
                fusion_row["acoustic_valid"]
            ),
            "thermal_observation_valid": thermal_valid,
            "same_target_verified": as_bool(
                fusion_row["same_target_verified"]
            ),
            "ptz_command_authorized": as_bool(
                fusion_row["ptz_command_authorized"]
            ),
            "fused_confidence": None,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--label", default="drone_hover_quiet"
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]

    replay_dir = root / "logs/multimodal_replay_window_end"
    acoustic_dir = root / "logs/nov19_acoustic_events"

    matches = sorted(
        replay_dir.glob(f"*_{args.label}.csv")
    )

    if len(matches) != 1:
        raise SystemExit(
            f"Expected one replay for {args.label}; "
            f"found {len(matches)}: {[p.name for p in matches]}"
        )

    fusion_path = matches[0]

    fusion_rows = read_csv(fusion_path)

    if not fusion_rows:
        raise SystemExit("Fusion replay is empty")

    session = fusion_rows[0]["session"]

    matches = list(acoustic_dir.glob(f"{session}.jsonl"))

    if len(matches) != 1:
        raise SystemExit(
            f"Expected one acoustic event file for {session}; "
            f"found {len(matches)}"
        )

    acoustic_rows = read_jsonl(matches[0])

    # Acoustic records are timestamped at window centers.
    acoustic_by_time = {
        round(float(row["timestamp_sec"]), 6): row
        for row in acoustic_rows
    }

    if len(acoustic_by_time) != len(acoustic_rows):
        raise SystemExit("Duplicate acoustic timestamps")

    events = []

    for row in fusion_rows:
        timestamp = round(float(row["window_center_sec"]), 6)

        acoustic = acoustic_by_time.get(timestamp)

        if acoustic is None:
            raise SystemExit(
                f"Missing acoustic record at {timestamp}s"
            )

        events.append(build_event(row, acoustic))

    out_dir = root / "logs/integration_preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    output = out_dir / f"{args.label}_events.jsonl"

    with output.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")

    from collections import Counter

    modes = Counter(e["fusion"]["mode"] for e in events)
    detected = sum(
        e["acoustic"]["drone_detected"] is True
        for e in events
    )
    cues = sum(
        e["acoustic"]["directional_cue_eligible"]
        for e in events
    )
    thermal = sum(
        e["thermal"]["available"]
        for e in events
    )

    print("===== CHECKPOINT 10.15 =====")
    print("Session:", session)
    print("Events:", len(events))
    print("Acoustic detections:", detected)
    print("Accepted acoustic cues:", cues)
    print("Thermal observations available:", thermal)
    print("Fusion modes:", dict(modes))
    print("Output:", output)

    print("\n===== FIRST NORMALIZED EVENT =====")
    print(json.dumps(events[0], indent=2))

    print("\nPASS: Offline event adapter complete")
    print("No backend or Supabase requests made")


if __name__ == "__main__":
    main()
