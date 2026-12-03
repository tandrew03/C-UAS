"""UMA-16 GCC-PHAT direction-of-arrival estimation."""

import numpy as np
from scipy.signal import butter, sosfilt

FS = 48000
C = 343.0
SPACING = 0.042

# Front row first. Mirrored horizontal assignment established
# from the 0, +15, and +45 degree calibration trials.
LAYOUT = [
    [8, 7, 10, 9],
    [6, 5, 12, 11],
    [4, 3, 14, 13],
    [2, 1, 16, 15],
]

coords = np.zeros((16, 2), dtype=np.float64)

for row, channels in enumerate(LAYOUT):
    for col, channel in enumerate(channels):
        x = -(col - 1.5) * SPACING
        y = (1.5 - row) * SPACING
        coords[channel - 1] = [x, y]

relative = coords - coords[0]
max_tau = 3 * SPACING * np.sqrt(2) / C

sos = butter(
    4, [300, 3500],
    btype="bandpass",
    fs=FS,
    output="sos"
)


def estimate_delays(audio):
    interp = 8
    n = len(audio)
    nfft = 1 << (2 * n - 1).bit_length()

    windowed = audio * np.hanning(n)[:, None]

    spectra = np.fft.rfft(
        windowed, n=nfft, axis=0
    )

    cross = spectra * np.conj(spectra[:, :1])
    cross /= np.maximum(np.abs(cross), 1e-12)

    correlation = np.fft.irfft(
        cross, n=nfft * interp, axis=0
    )

    max_shift = int(interp * FS * max_tau)

    search = np.concatenate(
        [
            correlation[-max_shift:, :],
            correlation[:max_shift + 1, :],
        ],
        axis=0,
    )

    peaks = np.argmax(np.abs(search), axis=0)
    shifts = peaks - max_shift

    return shifts / (interp * FS)


def estimate_azimuth(audio):
    filtered = sosfilt(sos, audio, axis=0)
    tau = estimate_delays(filtered)

    direction, *_ = np.linalg.lstsq(
        relative, -C * tau, rcond=None
    )

    azimuth = np.degrees(
        np.arctan2(direction[0], direction[1])
    )

    predicted = -(relative @ direction) / C

    residual_us = (
        np.sqrt(np.mean((tau - predicted) ** 2))
        * 1e6
    )

    return (
        float(azimuth),
        float(np.linalg.norm(direction)),
        float(residual_us),
    )


def angular_error(estimate, expected):
    return (estimate - expected + 180) % 360 - 180
