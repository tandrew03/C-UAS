"""Create a presentation-ready multimodal availability timeline.

Uses real replay outputs. Does not claim same-target fusion.
"""

from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path("logs/multimodal_replay")
OUT = Path("logs/multimodal_demo")
OUT.mkdir(parents=True, exist_ok=True)

def boolean(value):
    return str(value).strip().lower() == "true"

files = sorted(SOURCE.glob("20261119_*.csv"))
assert len(files) == 5

fig, axes = plt.subplots(
    5, 1, figsize=(13, 9), sharex=True
)

summaries = []

for ax, path in zip(axes, files):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 60

    times = np.array([
        float(r["timestamp_sec"]) for r in rows
    ])

    acoustic = np.array([
        boolean(r["acoustic_valid"]) for r in rows
    ])

    thermal = np.array([
        boolean(r["thermal_valid"]) for r in rows
    ])

    either = acoustic | thermal

    # Each column corresponds to one 0.5-second checkpoint.
    data = np.vstack([
        acoustic.astype(int),
        thermal.astype(int),
        either.astype(int),
    ])

    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["#e5e7eb", "#2563eb"])

    ax.imshow(
        data,
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
        extent=[0, 30, 3, 0],
    )

    ax.set_yticks([0.5, 1.5, 2.5])
    ax.set_yticklabels([
        "Acoustic",
        "Thermal",
        "Either",
    ])
    ax.set_xticks(np.arange(0, 31, 5))
    ax.grid(
        axis="x", alpha=0.3, linestyle=":"
    )

    name = path.stem.split("_", 2)[-1]
    ax.set_title(
        name.replace("_", " ").title(),
        fontsize=11,
        loc="left",
        pad=7,
    )

    summaries.append({
        "session": name,
        "acoustic_active": int(acoustic.sum()),
        "thermal_active": int(thermal.sum()),
        "either_active": int(either.sum()),
        "hold": int((~either).sum()),
        "total": len(rows),
    })

axes[-1].set_xlabel(
    "Time since acoustic recording start (seconds)"
)

fig.suptitle(
    "C-UAS: Real Acoustic and Thermal Observation Availability",
    fontsize=16,
    fontweight="bold",
)

fig.text(
    0.5, 0.015,
    "November 19 recordings | Provisional software sync | "
    "Thermal tracks unverified | No angular fusion or PTZ commands",
    ha="center",
    fontsize=9,
)

plt.tight_layout(rect=[0, 0.035, 1, 0.95])

image_path = OUT / "nov19_fusion_timeline.png"
fig.savefig(image_path, dpi=180)
plt.close(fig)

summary_path = OUT / "availability_summary.json"
summary_path.write_text(
    json.dumps(summaries, indent=2)
)

print("===== CHECKPOINT 9.5.1: DEMO TIMELINE =====")
print("Image:", image_path)
print("Summary:", summary_path)

print("\nSession | Acoustic | Thermal | Either | Hold")
print("-" * 65)

for row in summaries:
    print(
        f"{row['session']:<25} "
        f"{row['acoustic_active']:>4} "
        f"{row['thermal_active']:>8} "
        f"{row['either_active']:>8} "
        f"{row['hold']:>6}"
    )

total_either = sum(
    r["either_active"] for r in summaries
)
assert total_either == 172, (
    f"Unexpected replay total: {total_either}"
)

print("\nPASS: Presentation timeline and summary generated")
