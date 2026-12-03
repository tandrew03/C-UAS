import numpy as np
import soundfile as sf

from acoustic.evaluate_doa import (
    ROOT, FS, estimate_azimuth
)

FILE = ROOT / "q9s_45deg_15ft_3height.wav"
MAX_JUMP = 25.0
ACQUIRE_SPREAD = 12.0
ACQUIRE_WINDOWS = 3

def difference(a, b):
    return (a - b + 180) % 360 - 180

def circular_mean(angles):
    radians = np.deg2rad(angles)
    return float(np.rad2deg(np.arctan2(
        np.mean(np.sin(radians)),
        np.mean(np.cos(radians))
    )))

state = "ACQUIRING"
initial = []
accepted_bearing = None
rejected_count = 0

print("===== CHECKPOINT 8.4.1: TEMPORAL BEARING GATE =====")
print("Time | Raw angle | Norm | RMS dBFS | Status | PTZ bearing")

with sf.SoundFile(FILE) as wav:
    for start in np.arange(15.0, 23.0, 0.5):
        if (start + 0.5) * FS > wav.frames:
            continue

        wav.seek(int(start * FS))
        audio = wav.read(
            FS // 2,
            dtype="float64",
            always_2d=True
        )

        angle, norm, residual = estimate_azimuth(audio)
        rms = np.sqrt(np.mean(audio ** 2))
        rms_db = 20 * np.log10(max(rms, 1e-12))

        if state == "ACQUIRING":
            initial.append(angle)

            if len(initial) >= ACQUIRE_WINDOWS:
                candidate = circular_mean(initial[-3:])
                spread = max(
                    abs(difference(x, candidate))
                    for x in initial[-3:]
                )

                if spread <= ACQUIRE_SPREAD:
                    accepted_bearing = candidate
                    state = "TRACKING"
                    status = "ACQUIRED"
                else:
                    status = "ACQUIRING"
            else:
                status = "ACQUIRING"

        else:
            jump = abs(difference(angle, accepted_bearing))

            if jump <= MAX_JUMP:
                accepted_bearing = (
                    accepted_bearing
                    + 0.3 * difference(angle, accepted_bearing)
                ) % 360

                rejected_count = 0
                status = "TRACKING"
            else:
                rejected_count += 1
                status = (
                    "REACQUIRE"
                    if rejected_count >= 3
                    else "REJECTED"
                )

        # Only issue a NEW PTZ command while tracking.
        issue_command = status in ("ACQUIRED", "TRACKING")
        ptz = (
            f"{accepted_bearing:.2f}"
            if issue_command else "HOLD"
        )

        print(
            f"{start:4.1f} | "
            f"{angle:9.2f} | "
            f"{norm:4.2f} | "
            f"{rms_db:8.1f} | "
            f"{status:10} | "
            f"{ptz}"
        )

print("\nPASS: Temporal gate replay complete")
