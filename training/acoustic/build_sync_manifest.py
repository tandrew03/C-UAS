"""Inspect and export Nov19 acoustic/thermal synchronization metadata."""

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import soundfile as sf

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/multimodal_sync_manifest.json")


def read_time(session, filename):
    raw = (session / filename).read_text().strip()
    return datetime.fromisoformat(raw.replace(",", "."))


def frame_timestamps(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of", "csv=p=0",
            str(path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    timestamps = []

    for line in result.stdout.splitlines():
        value = line.strip().split(",")[0]
        try:
            timestamps.append(float(value))
        except ValueError:
            continue

    return timestamps


def main():
    sessions = sorted(
        p for p in ROOT.iterdir() if p.is_dir()
    )

    manifest = []

    print("===== CHECKPOINT 8.6.4: SYNC MANIFEST =====")

    for session in sessions:
        acoustic = session / "uma16.wav"
        thermal = session / "thermal.mkv"

        if not acoustic.exists() or not thermal.exists():
            raise FileNotFoundError(
                f"Missing sensor file in {session}"
            )

        audio_start = read_time(
            session, "acoustic_start.txt"
        )
        video_start = read_time(
            session, "thermal_start.txt"
        )

        # Difference between software start timestamps.
        offset_ms = (
            video_start - audio_start
        ).total_seconds() * 1000

        info = sf.info(str(acoustic))
        pts = frame_timestamps(thermal)

        if not pts:
            raise RuntimeError(
                f"No readable video frames: {thermal}"
            )

        spacing = [
            b - a for a, b in zip(pts, pts[1:])
        ]

        entry = {
            "session": session.name,
            "acoustic_path": str(acoustic),
            "thermal_path": str(thermal),
            "acoustic_start": audio_start.isoformat(),
            "thermal_start": video_start.isoformat(),
            "logged_thermal_minus_acoustic_ms": round(
                offset_ms, 4
            ),
            "acoustic_channels": info.channels,
            "acoustic_sample_rate": info.samplerate,
            "acoustic_duration_sec": info.duration,
            "thermal_frame_count": len(pts),
            "thermal_first_pts_sec": pts[0],
            "thermal_last_pts_sec": pts[-1],
            "thermal_median_spacing_sec": (
                sorted(spacing)[len(spacing)//2]
                if spacing else None
            ),
            "thermal_frame_pts_sec": pts,
            "sync_status": "provisional_software_timestamps",
        }

        manifest.append(entry)

        print(f"\n===== {session.name} =====")
        print("Audio duration:", round(info.duration, 3), "s")
        print("Audio format:", info.channels, "ch,", info.samplerate, "Hz")
        print("Thermal frames:", len(pts))
        print("First frame PTS:", pts[0], "s")
        print("Last frame PTS:", pts[-1], "s")
        print(
            "Median frame spacing:",
            round(entry["thermal_median_spacing_sec"], 4),
            "s"
        )
        print(
            "Logged thermal - acoustic start:",
            f"{offset_ms:+.3f} ms"
        )

        log_path = session / "thermal.log"

        if log_path.exists():
            print("Thermal log preview:")
            lines = log_path.read_text(
                errors="replace"
            ).splitlines()
            for line in lines[:6]:
                print(" ", line[:180])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n===== SUMMARY =====")
    print("Sessions:", len(manifest))
    print(
        "Total thermal frames:",
        sum(x["thermal_frame_count"] for x in manifest)
    )
    print("Manifest saved:", OUT)
    print(
        "Synchronization status:",
        "PROVISIONAL (hardware timing not verified)"
    )
    print("\nPASS: Sync manifest created")


if __name__ == "__main__":
    main()
