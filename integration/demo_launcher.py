"""Launch the C-UAS gateway and Tkinter dashboard together.

Examples:
    python -m integration.demo_launcher --mode synthetic
    python -m integration.demo_launcher --mode dashboard

The launcher does not start physical gimbal hardware.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def commands(mode, port, camera=0):
    if mode not in ("synthetic", "dashboard", "webcam"):
        raise ValueError("Unsupported demo mode")

    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")

    if not isinstance(camera, int) or isinstance(camera, bool) or camera < 0:
        raise ValueError("Invalid camera index")

    result = {
        "gateway": [
            sys.executable, "-m", "uvicorn",
            "integration.live_gateway:app",
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        "dashboard": [
            sys.executable, "-m", "dashboard.app",
        ],
    }

    if mode == "synthetic":
        result["publisher"] = [
            sys.executable, "-m",
            "integration.demo_rgb_stream",
            "--gateway",
            f"http://127.0.0.1:{port}",
        ]

    if mode == "webcam":
        result["publisher"] = [
            sys.executable, "-m", "visual.webcam_preview",
            "--camera", str(camera),
            "--gateway", f"http://127.0.0.1:{port}",
        ]

    return result


def wait_for_gateway(process, port, timeout=12.0):
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Gateway exited during startup")

        try:
            with urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError, OSError):
            pass

        time.sleep(0.2)

    raise RuntimeError("Gateway startup timed out")


def stop_process(process):
    if process is None or process.poll() is not None:
        return

    process.terminate()

    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser(
        description="Launch the C-UAS demonstration"
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "dashboard", "webcam"),
        default="synthetic",
    )
    parser.add_argument(
        "--port", type=int, default=8000
    )

    parser.add_argument("--camera", type=int, default=0)

    args = parser.parse_args()
    specs = commands(args.mode, args.port, args.camera)

    log_directory = ROOT / "logs"
    log_directory.mkdir(exist_ok=True)

    processes = {}
    log_files = []

    environment = os.environ.copy()
    environment["BACKEND_URL"] = (
        f"http://127.0.0.1:{args.port}"
    )

    def start(name):
        logfile = open(
            log_directory / f"demo_{name}.log",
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
        print("Starting C-UAS gateway...", flush=True)

        gateway = start("gateway")
        wait_for_gateway(gateway, args.port)

        print(
            f"Gateway: http://127.0.0.1:{args.port}",
            flush=True,
        )

        if "publisher" in specs:
            print(
                f"Starting {args.mode} RGB producer...",
                flush=True,
            )
            start("publisher")

        print("Opening Tkinter dashboard...", flush=True)
        dashboard = start("dashboard")

        print(
            "Close the dashboard window to stop the demo.",
            flush=True,
        )

        while dashboard.poll() is None:
            if gateway.poll() is not None:
                raise RuntimeError(
                    "Gateway stopped unexpectedly"
                )

            if (
                "publisher" in processes
                and processes["publisher"].poll() is not None
            ):
                raise RuntimeError(
                    "RGB publisher stopped unexpectedly; see logs/demo_publisher.log"
                )

            time.sleep(0.25)

        if dashboard.returncode != 0:
            raise RuntimeError(
                "Dashboard exited with an error"
            )

        print("PASS: Dashboard closed normally")

    finally:
        for name in ("publisher", "dashboard", "gateway"):
            stop_process(processes.get(name))

        for logfile in log_files:
            logfile.close()

        print("Demo processes stopped", flush=True)


if __name__ == "__main__":
    main()
