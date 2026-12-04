"""Launch independent C-UAS sensor demonstrations together.

RGB: live webcam
Acoustic: recorded Q9S audio with trained model inference
Thermal: recorded PureThermal motion tracking

The recordings are from separate sessions.
Their simultaneous playback does not verify a common target.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from integration.demo_launcher import (
    commands,
    wait_for_gateway,
    stop_process,
)


ROOT = Path(__file__).resolve().parents[1]


def build_commands(port=8000, camera=0):
    result = commands("webcam", port, camera)

    gateway_url = f"http://127.0.0.1:{port}"

    result["acoustic"] = [
        sys.executable,
        "-m",
        "integration.demo_acoustic_stream",
        "--gateway",
        gateway_url,
        "--cycles",
        "100000",
    ]

    result["thermal"] = [
        sys.executable,
        "-m",
        "integration.demo_thermal_stream",
        "--gateway",
        gateway_url,
        "--cycles",
        "100000",
        "--fps",
        "9",
    ]

    return result


def main():
    parser = argparse.ArgumentParser(
        description="C-UAS independent sensor replay demonstration"
    )

    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--camera", type=int, default=0)

    args = parser.parse_args()

    specs = build_commands(args.port, args.camera)

    log_directory = ROOT / "logs"
    log_directory.mkdir(exist_ok=True)

    environment = os.environ.copy()
    environment["BACKEND_URL"] = (
        f"http://127.0.0.1:{args.port}"
    )

    processes = {}
    log_files = []

    def start(name):
        logfile = open(
            log_directory / f"multimodal_{name}.log",
            "w",
            encoding="utf-8",
        )
        log_files.append(logfile)

        process = subprocess.Popen(
            specs[name],
            cwd=ROOT,
            env=environment,
            stdout=logfile,
            stderr=subprocess.STDOUT,
        )

        processes[name] = process
        return process

    try:
        print("Starting gateway...", flush=True)

        gateway = start("gateway")
        wait_for_gateway(gateway, args.port)

        print("Starting real webcam...", flush=True)
        start("publisher")

        print("Starting recorded acoustic inference...", flush=True)
        start("acoustic")

        print("Starting recorded thermal motion...", flush=True)
        start("thermal")

        print("Opening C-UAS dashboard...", flush=True)
        dashboard = start("dashboard")

        print(
            "Sources: LIVE RGB + INDEPENDENT RECORDED "
            "ACOUSTIC/THERMAL",
            flush=True,
        )
        print(
            "Close the dashboard to terminate all processes.",
            flush=True,
        )

        while dashboard.poll() is None:
            for name, process in processes.items():
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{name} stopped unexpectedly. "
                        f"Check logs/multimodal_{name}.log"
                    )

            time.sleep(0.25)

        if dashboard.returncode != 0:
            raise RuntimeError(
                "Dashboard exited unexpectedly. "
                "Check logs/multimodal_dashboard.log"
            )

        print("PASS: Dashboard closed normally")

    finally:
        for name in (
            "acoustic",
            "thermal",
            "publisher",
            "dashboard",
            "gateway",
        ):
            stop_process(processes.get(name))

        for logfile in log_files:
            logfile.close()

        print("All multimodal processes stopped", flush=True)


if __name__ == "__main__":
    main()
