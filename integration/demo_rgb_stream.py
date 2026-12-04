"""Continuous synthetic RGB demonstration.

For dashboard verification only. No trained detector,
real camera, trajectory predictor, or hardware commands.
"""

import argparse
import time

import cv2
import numpy as np
import requests

from visual.rgb_gateway_publish import publish_rgb_result
from visual.basler_rgb_live import GatewayHTTPClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gateway",
        default="http://127.0.0.1:8000",
    )
    args = parser.parse_args()

    session = requests.Session()
    client = GatewayHTTPClient(
        session, args.gateway
    )

    frame_index = 0

    print("Synthetic RGB stream started", flush=True)

    try:
        while True:
            frame = np.zeros(
                (480, 640, 3), dtype=np.uint8
            )

            cv2.putText(
                frame,
                "SYNTHETIC RGB DEMONSTRATION",
                (32, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            x1 = 90 + (frame_index % 85) * 5
            y1 = 180
            x2 = x1 + 70
            y2 = y1 + 50

            cv2.circle(
                frame,
                ((x1 + x2) // 2, (y1 + y2) // 2),
                9,
                (255, 255, 255),
                -1,
            )

            try:
                publish_rgb_result(
                    client,
                    frame,
                    frame_index=frame_index,
                    class_name="drone",
                    confidence=0.92,
                    track_id=7,
                    xyxy=(x1, y1, x2, y2),
                )

                if frame_index % 10 == 0:
                    print(
                        f"Published frame {frame_index}",
                        flush=True,
                    )

            except requests.RequestException as exc:
                print(
                    f"Publish error: {exc}",
                    flush=True,
                )

            frame_index += 1
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("Synthetic stream stopped", flush=True)

    finally:
        session.close()


if __name__ == "__main__":
    main()
