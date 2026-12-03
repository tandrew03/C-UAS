"""Offline sensor-failure injection using actual Nov19 replay CSVs.

Sensor outages are simulated; sensor observations are recorded.
No bearings are combined and no PTZ commands are issued.
"""

from pathlib import Path
from collections import Counter
import csv

ROOT = Path("logs/multimodal_replay")

files = sorted(ROOT.glob("20261119_*.csv"))
assert len(files) == 5, f"Expected 5 sessions, found {len(files)}"


def flag(value):
    return value.strip().lower() == "true"


def classify(a, t):
    if a and t:
        return "BOTH_UNCALIBRATED"
    if a:
        return "ACOUSTIC_ONLY"
    if t:
        return "THERMAL_ONLY"
    return "HOLD"


def available(a, t):
    return a or t


scenarios = {
    "NORMAL": lambda sec, a, t: (a, t),
    "ACOUSTIC_FAILED": lambda sec, a, t: (False, t),
    "THERMAL_FAILED": lambda sec, a, t: (a, False),
    "BOTH_FAILED": lambda sec, a, t: (False, False),
    "ACOUSTIC_OUT_10_20S": (
        lambda sec, a, t: (False if 10 <= sec < 20 else a, t)
    ),
    "THERMAL_OUT_10_20S": (
        lambda sec, a, t: (a, False if 10 <= sec < 20 else t)
    ),
}

print("===== CHECKPOINT 9.4.9: SENSOR FAILOVER REPLAY =====")
print("Outages: SYNTHETIC")
print("Observations: REAL RECORDINGS")
print("PTZ commands: DISABLED")

all_rows = []

for path in files:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 60, path.name

    for r in rows:
        r["_time"] = float(r["timestamp_sec"])
        r["_a"] = flag(r["acoustic_valid"])
        r["_t"] = flag(r["thermal_valid"])

        # Check that the original replay mode matches its flags.
        assert r["mode"] == classify(r["_a"], r["_t"])

        # Never accept fabricated camera calibration or commands.
        assert not flag(r["angularly_calibrated"])
        assert not flag(r["same_target_verified"])
        assert not flag(r["ptz_command_authorized"])

    all_rows.extend(rows)

assert len(all_rows) == 300

print("\n===== OVERALL SENSOR FAILOVER =====")
print(
    f"{'Scenario':<24} "
    f"{'Active':>7} {'Hold':>7} {'Coverage':>10}"
)

for name, transform in scenarios.items():
    active = 0

    for row in all_rows:
        a, t = transform(
            row["_time"], row["_a"], row["_t"]
        )
        active += int(available(a, t))

    print(
        f"{name:<24} "
        f"{active:7d} "
        f"{300-active:7d} "
        f"{100*active/300:9.1f}%"
    )

print("\n===== PER-SESSION TEMPORARY OUTAGES =====")
print(
    f"{'Session':<24} "
    f"{'Normal':>7} "
    f"{'A out':>7} "
    f"{'T out':>7}"
)

for path in files:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    counts = {}

    for name in (
        "NORMAL",
        "ACOUSTIC_OUT_10_20S",
        "THERMAL_OUT_10_20S",
    ):
        transform = scenarios[name]
        counts[name] = sum(
            available(*transform(
                float(r["timestamp_sec"]),
                flag(r["acoustic_valid"]),
                flag(r["thermal_valid"]),
            ))
            for r in rows
        )

    print(
        f"{path.stem.split('_', 2)[-1]:<24} "
        f"{counts['NORMAL']:7d} "
        f"{counts['ACOUSTIC_OUT_10_20S']:7d} "
        f"{counts['THERMAL_OUT_10_20S']:7d}"
    )

print("\n===== INVARIANT TESTS =====")

for row in all_rows:
    a, t = row["_a"], row["_t"]

    assert classify(False, t) in (
        "THERMAL_ONLY", "HOLD"
    )
    assert classify(a, False) in (
        "ACOUSTIC_ONLY", "HOLD"
    )
    assert classify(False, False) == "HOLD"

    # A temporary outage must not alter observations
    # outside its specified time interval.
    sec = row["_time"]
    if sec < 10 or sec >= 20:
        for name in (
            "ACOUSTIC_OUT_10_20S",
            "THERMAL_OUT_10_20S",
        ):
            assert scenarios[name](sec, a, t) == (a, t)

print("PASS: 300 original replay decisions validated")
print("PASS: Independent sensor failure preserves surviving modality")
print("PASS: Simultaneous failure results in HOLD")
print("PASS: Temporary outages preserve observations outside failure window")
print("PASS: No calibration or PTZ authorization fabricated")
