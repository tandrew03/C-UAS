"""Publish measured acoustic replay observations to the local gateway."""

import argparse
import time
from pathlib import Path

import requests

from integration.acoustic_replay import replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gateway",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument("--cycles", type=int, default=10)
    args = parser.parse_args()

    if args.cycles < 1:
        parser.error("--cycles must be positive")

    recording = Path(
        "data/raw/Labeled_Distances/"
        "q9s_15deg_10ft_0height.wav"
    )
    checkpoint = Path("models/acoustic/best.pt")

    events = list(
        replay(recording, checkpoint, start_sec=10.0, windows=6)
    )

    print(
        f"Loaded {len(events)} measured acoustic windows",
        flush=True,
    )

    with requests.Session() as client:
        for cycle in range(args.cycles):
            for event in events:
                observation = dict(event["observation"])
                observation["probability"] = event["probability"]
                observation["timestamp_sec"] = time.time()

                response = client.post(
                    args.gateway.rstrip("/")
                    + "/api/v1/observations/acoustic",
                    json=observation,
                    timeout=5,
                )
                response.raise_for_status()

                bearing = observation["azimuth_deg"]
                bearing_text = (
                    f"{bearing:.2f} deg"
                    if bearing is not None else "unconfirmed"
                )

                print(
                    f"Cycle {cycle + 1}/{args.cycles} | "
                    f"Recording {event['recording_time_sec']:.1f}s | "
                    f"P={event['probability']:.3f} | "
                    f"{event['track_state']} | "
                    f"Bearing={bearing_text}",
                    flush=True,
                )

                time.sleep(0.5)

    print("PASS: Recorded acoustic replay completed")


if __name__ == "__main__":
    main()
