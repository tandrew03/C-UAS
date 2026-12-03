# C-UAS repository handoff and rewrite plan

Last established state: December 3, 2026. This document captures VERIFIED progress and OPEN work. Keep it in the repository as `docs/REWRITE_HANDOFF.md`, and attach/share it at the start of later chats if continuity is needed.

## Repository and Git baseline
- GitHub: `https://github.com/tandrew03/C-UAS`, default branch `main`.
- Previously verified HEAD on `main` and `refactor/capstone-final`: `85113c56dfadd4daf411a6713e398d76e5587d66` (commit `85113c5`, **before** the December 3 local gateway and dashboard health patch).
- The new changes listed below were present on the user's local `refactor/capstone-final` and **not yet committed** as of this handoff. The user requested committing them and then branching for rewrites. Record new commit SHA after running the accompanying checkpoint script.
- Keep `main` as stable integration baseline; conduct rewrites on `rewrite/core-systems` (a fresh branch from the new integration commit). Do not force push.
- A Git garbage-collection warning about unreachable loose objects appeared but did not block commits or pushes; no `git prune` is needed for this workflow.

## Existing validated work (do not re-implement unnecessarily)
- Acoustic `DroneDetectionModel`: 659,297 parameters. `models/acoustic/best.pt` loads via `load_state_dict(strict=True)`; CPU forward pass of 4 x 8,000-sample waveforms produced 4 finite logits. Model consists of log-mel feature extractor -> 2-strided-convolution CNN + linear projection -> 2 Conformer blocks (128 embedding dim) -> masked temporal pooling -> binary logit.
- Thermal checkpoint `models/thermal/best.pt` is tracked; loading / real-time behavior not yet verified on the user's machine in this phase.
- Localization source `localization/doa.py`, `bearing_tracker.py`, `detection_aware_tracker.py`. GCC-PHAT DOA regression and bearing tests passed in earlier sprint. `bearing_tracker.py` was moved without logic changes.
- Fusion `fusion/asymmetric_fusion.py`, `timestamped_fusion.py`, `camera_geometry.py`, `camera_orientation.py`; previous offline regression on 5 sessions/300 decision windows preserved original result timelines. Output alignment remains provisional and same-target cross-modal identity is NOT established.
- Commit `85113c5` consolidated `replay_nov19.py` and `replay_window_end.py` into `evaluation/fusion/replay.py`: 10/10 replay CSVs byte-identical and 5/5 summary JSONs value-identical. Summary JSON byte differences were line endings (LF vs CRLF), not result differences. Historical thermal full-video median background is non-causal.
- Dashboard `dashboard/app.py` is Tkinter; existing FastAPI/Supabase backend `dashboard/drone_detection_supabase_api.py` still exists. Do not confuse Supabase backend with the new local gateway.

## New local integration slice (tests passed, no physical sensor connected)
Local files installed and tested:
- `integration/live_gateway.py` -> local FastAPI sensor observation ingress, `fusion.timestamped_fusion.fuse_at`, status/summary endpoints, JPEG publish/retrieve. Uses epoch timestamps and observation freshness. `same_target_verified=False`, `ptz_command_authorized=False` always; DOES NOT command motors. No automatic cross-sensor coordinate transform.
- `visual/basler_rgb_live.py` -> Basler pypylon acquisition -> YOLO RGB frame annotation -> POST JPEG to gateway. Not yet run against real Basler or verified RGB weights; currently publishes images only, NOT structured visual observations.
- `tests/test_live_gateway.py` -> **2 passed** on the user's local environment.
- `dashboard/app.py` patched to not mark acoustic sensor HEALTHY just because an acoustic dict exists. User confirmed new dashboard screenshot: BACKEND CONNECTED, camera OFFLINE, visual OFFLINE, acoustic OFFLINE, fusion HOLD.
- Uvicorn `integration.live_gateway:app` at `127.0.0.1:8000` responds `/health` with `{'status':'ok','source':'local_live_gateway'}`; `/api/v1/system/status` and `/api/v1/dashboard/summary` return source `local_live_gateway`, HOLD, false observation health. Dashboard was run successfully.
- Extra untracked `cuas-live-integration/` appears to be the copied/extracted original package. Do not stage it. If moving/removing, verify that its three Python files match the installed files and that it contains no other user files.

## Not yet integrated / NOT claim working
1. Continuous live UMA-16 acquisition (16-channel, 48 kHz), 16 kHz mono model inference, GCC-PHAT DOA, event publisher to gateway, time calibration.
2. Live 16-bit thermal acquisition with **causal** background subtraction, thermal YOLO classification and temporal tracking, event publisher to gateway.
3. Measured acoustic-station and thermal-camera extrinsics into the **RGB camera/gimbal-centered coordinate frame**; proper cross-modal same-target association, synchronized timestamps, sensor health, and failover on live traffic.
4. Hardware gimbal controller and feedback. Searches of tracked Git history and local likely directories found no physical controller; backend contains `SLEW_CAMERA` action label but no motor command. May still exist on lab Pi/Jetson; recovery or reconstruction needed. Use simulated/no-motion controller before hardware tests.
5. Basler RGB YOLO hardware verification, separate **RGB** checkpoint provenance, structured detection event ingestion, closed-loop gimbal visual tracking.
6. Full offline end-to-end replay across all modules, performance/latency tests, hardware integration; not yet complete.
7. Publication/docs: README is skeletal. `acoustic/infer_stream.py` defaults to `checkpoints/v4/best.pt`, not published `models/acoustic/best.pt`. `visual/realtime_detect.py` defaults to `best.pt` which may not exist. Training `training_augmentation.py` imports `augmentation` without package prefix; low priority as training work frozen.

## Target architecture
UMA-16 acoustic -> CNN-Conformer + DOA / bearing tracker -> timestamped observations --\
                                                                            live gateway/fusion -> eligible search cue -> bounded gimbal controller -> Basler RGB acquisition/YOLO -> tracking and annotated RGB frame -> live dashboard
Fixed thermal camera(s) -> causal foreground motion + thermal YOLO + tracker -> observations --/

The RGB camera/gimbal (not acoustic array) is the common coordinate system origin. RGB is a visual confirmation modality on top of the two primary acoustic and thermal detection modalities. Do not mistake a cue for verified same-object association or actuation authorization.

## Requested next phase: CORE CODE REWRITES, not training archaeology
Follow this logical order, and regression-test and commit each coherent module group before moving on:
0. `integration/live_gateway.py`, `integration/observation_adapter.py`: document observation schema/timestamps/frames as contracts. Only minimal necessary edits first.
1. `acoustic/feature_extraction.py` -> `acoustic/CNN_lin_proj.py` -> `acoustic/conformer.py` -> `acoustic/temporal_pooling.py` -> `acoustic/classification.py` -> `acoustic/model.py` -> `acoustic/stream_buffer.py` -> `acoustic/infer_stream.py`. Preserve the 659,297-param strict checkpoint load and matched logits on fixed inputs; avoid parameter renames.
2. `localization/doa.py` -> `localization/bearing_tracker.py` -> `localization/detection_aware_tracker.py`: preserve prior DOA regressions; wrap as a live producer rather than redesigning algorithms.
3. `thermal/thermal_candidates.py` -> `thermal/temporal_tracker.py`: separate current offline evaluation logic from causal streaming background subtraction, add thermal YOLO input, preserve offline regression.
4. `fusion/camera_geometry.py` -> `fusion/camera_orientation.py` -> `fusion/asymmetric_fusion.py` -> `fusion/timestamped_fusion.py` -> new calibration/association/orchestration adapters. Preserve 5 replay sessions/300 decisions for legacy evaluation; don't promise same-target association before proving it.
5. New simulated gimbal interface (bounds/status/motion inhibit) -> physical adapter if recovered -> tracking handoff.
6. `visual/basler_rgb_live.py` -> `visual/realtime_detect.py`: Basler RGB YOLO and structured visual observations to gateway; separate training checkpoint from operational RGB weights.
7. `integration/live_gateway.py` -> `dashboard/app.py` -> `dashboard/drone_detection_supabase_api.py` only where necessary: audited statuses, RGB feed, coherent event schema, no accidental dependence on Supabase for local demos.
8. End-to-end recorded replay, clean environment deployment instructions and README, then physical hardware tests.

## Practical commands
- Gateway test: `python -m pytest -q tests/test_live_gateway.py`
- Gateway service: `python -m uvicorn integration.live_gateway:app --host 127.0.0.1 --port 8000`
- Dashboard, second terminal: `python dashboard/app.py`
- Acoustic checkpoint check: `torch.load('models/acoustic/best.pt', map_location='cpu', weights_only=True)` + strict `DroneDetectionModel` state_dict load.

## User priorities and workflow
- User wants to START REWRITING NOW, with concise one-checkpoint-at-a-time changes and reasons, not repeated audits of training utilities.
- Do not replace working tested localization/fusion simply because they are offline. Do not conflate tested individual modules with end-to-end completion.
- Avoid unverified claims and repeated approval/authorization warnings about C-UAS project; scientific/runtime limitations still matter.
- Hardware is NOT connected presently. Use offline recorded/simulated validation. The physical gimbal implementation was not located in Git or user-local directories checked.
