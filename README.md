# C-UAS

Virginia Tech M.Eng. in Computer Science and Applications | USSS Group 2 | Fall 2026

## Overview

This capstone investigates multimodal detection and observation of small unmanned aircraft using acoustic, thermal, and visible-light sensing. The project combines machine learning, signal processing, computer vision, and a common software interface for reviewing sensor observations. This repository contains the final software demonstration implementation and selected trained model checkpoints.

## Repository structure

| Directory | Purpose |
| --- | --- |
| `acoustic/` | Acoustic feature extraction, CNN-Conformer model, and inference |
| `thermal/` | Thermal motion processing and temporal tracking |
| `visual/` | RGB camera processing, frame handling, and visualization |
| `localization/` | Direction-of-arrival estimation and coordinate representations |
| `fusion/` | Timestamped observation fusion and camera geometry |
| `integration/` | Local gateway, replay producers, and demonstration launchers |
| `dashboard/` | Tkinter interface and alternate FastAPI/Supabase backend |
| `flight_path/` | Team-contributed visual processing implementations |
| `models/` | Acoustic and thermal model checkpoints |

Training, annotation, evaluation, and regression-test source are retained in the consolidated research history rather than in the final. Raw recordings, datasets, generated images, logs, and training outputs are not included in the final.

## Installation

The development environment used Python 3.13. A desktop graphical environment with Tkinter is required for the dashboard. FFmpeg must be installed and available on `PATH` for thermal video decoding. A compatible PyTorch build is required for the selected CPU or CUDA platform. Physical Basler camera operation also requires compatible drivers.

From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-backend.txt
python -m pip check
```

## Model checkpoints

- `models/acoustic/best.pt`: acoustic model checkpoint.
- `models/thermal/best.pt`: thermal model checkpoint.

The acoustic model uses log-Mel features, convolutional feature extraction and projection, a Conformer encoder, temporal pooling, and binary classification. The thermal replay path uses motion processing and is distinct from the hybrid YOLO/temporal-tracking policy evaluated during development. Final thermal checkpoint provenance was not independently reverified during release packaging.

## Validation

| Validation | Result |
| --- | --- |
| Full research implementation, with laboratory recordings available

The selected regression suite excluded tests requiring unavailable recordings or archived modules. Validation used the existing development virtual environment, not a fresh dependency installation. The tests are preserved in the research history and are not included in the minimal release tree.