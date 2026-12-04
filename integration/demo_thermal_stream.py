"""Recorded thermal-motion producer for the C-UAS demo.

Processes actual recorded PureThermal frames.
Reports motion candidates, not verified drone detections.
"""

import argparse
import time
from pathlib import Path

import requests

from integration.thermal_replay import replay


DEFAULT_VIDEO = Path(
    "data/raw/Nov19_Multimodal/"
    "20261119_135543_drone_retreating/thermal.mkv"
)


def publish_event(client, event):
    observation = dict(event["observation"])

    # API arrival timestamp; not the original recording time.
    observation["timestamp_sec"] = time.time()
    observation["healthy"] = bool(event["ready"])

    response = client.post(
        "/api/v1/observations/thermal",
        json=observation,
    )
    response.raise_for_status()

    return observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gateway",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=DEFAULT_VIDEO,
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=9.0,
    )

    args = parser.parse_args()

    if args.cycles < 1 or args.fps <= 0:
        parser.error("cycles and fps must be positive")

    if not args.video.is_file():
        parser.error(f"Missing thermal video: {args.video}")

    events = list(replay(args.video))

    if not events:
        raise RuntimeError("Thermal replay returned no frames")

    print(
        f"Loaded {len(events)} recorded thermal frames",
        flush=True,
    )

    with requests.Session() as session:
        class Client:
            def post(self, path, **kwargs):
                return session.post(
                    args.gateway.rstrip("/") + path,
                    timeout=5,
                    **kwargs,
                )

            def get(self, path):
                return session.get(
                    args.gateway.rstrip("/") + path,
                    timeout=5,
                )

        client = Client()

        for cycle in range(args.cycles):
            motion_count = 0

            for event in events:
                observation = publish_event(client, event)

                if event["motion_detected"]:
                    motion_count += 1

                if event["frame_index"] % 30 == 0:
                    print(
                        f"Cycle {cycle + 1}/{args.cycles} | "
                        f"Frame {event['frame_index']} | "
                        f"Motion={event['motion_detected']} | "
                        f"Track={observation.get('track_id')}",
                        flush=True,
                    )

                time.sleep(1.0 / args.fps)

            summary = client.get(
                "/api/v1/dashboard/summary"
            ).json()

            if summary["same_target_verified"] is not False:
                raise RuntimeError(
                    "Unexpected cross-sensor verification"
                )

            if summary["ptz_command_authorized"] is not False:
                raise RuntimeError(
                    "Unexpected PTZ authorization"
                )

            print(
                f"Cycle {cycle + 1}: "
                f"{motion_count}/{len(events)} motion frames",
                flush=True,
            )

    print("PASS: Recorded thermal stream completed")


if __name__ == "__main__":
    main()
