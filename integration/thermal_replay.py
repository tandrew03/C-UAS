"""Recorded PureThermal video -> causal motion observations.

No future-frame background information is used.
Motion candidates are not verified drone detections.
No gateway requests or hardware commands.
"""

import argparse
import json
from pathlib import Path

from thermal.causal_motion import CausalThermalTracker
from thermal.temporal_tracker import load_frames


def replay(video):
    tracker = CausalThermalTracker()
    frames = load_frames(Path(video))

    for frame in frames:
        result = tracker.update(frame)

        tracks = result["tracks"]
        representative = (
            max(tracks, key=lambda t: t["hits"])
            if tracks else None
        )

        observation = {
            "healthy": True,
            "detected": result["motion_detected"],
            "confirmed": False,
            "coordinate_frame": "thermal_pixel",
            "azimuth_deg": None,
            "elevation_deg": None,
        }

        if representative is not None:
            observation.update({
                "track_id": int(representative["track_id"]),
                "center_x_px": float(representative["x"]),
                "center_y_px": float(representative["y"]),
            })

        yield {
            "frame_index": result["frame_index"],
            "ready": result["ready"],
            "motion_detected": result["motion_detected"],
            "tracks": tracks,
            "observation": observation,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    args = parser.parse_args()

    frames = 0
    motion_frames = 0
    track_ids = set()
    first_motion = None

    for event in replay(args.video):
        frames += 1
        motion_frames += int(event["motion_detected"])

        if event["motion_detected"] and first_motion is None:
            first_motion = event

        for track in event["tracks"]:
            track_ids.add(track["track_id"])

        assert event["observation"]["confirmed"] is False
        assert event["observation"]["azimuth_deg"] is None

    summary = {
        "video": args.video,
        "frames": frames,
        "motion_frames": motion_frames,
        "confirmed_motion_track_ids": len(track_ids),
        "first_motion_frame": (
            first_motion["frame_index"]
            if first_motion else None
        ),
        "first_motion_observation": (
            first_motion["observation"]
            if first_motion else None
        ),
    }

    print(json.dumps(summary, indent=2))
    print("\nPASS: Thermal replay producer executed")
    print("NOTE: Motion candidates are not verified drones")
    print("NOTE: No gateway requests or PTZ commands")


if __name__ == "__main__":
    main()
