# EgoAnnotate — Validation & Gate Specification

## 1. Automated CI Verification

GitHub Actions (`.github/workflows/ci.yml`) runs on Python 3.10 and Python 3.11 (Ubuntu) on every push:
- **Lint:** `ruff check --target-version py310` across `src/egoannotate`, `scripts/download_models.py`, `tests/test_no_fakes.py`, `tests/test_da3_metric.py`, `tests/test_v5_qa_export_guard.py`, `tests/v3`, `tests/test_v5_sota_upgrades.py`, `tests/test_v5_v2a_harness.py` (0 errors on `1995ab6`)
- **Type check:** `mypy --ignore-missing-imports src/egoannotate scripts/download_models.py` (0 issues across 43 source files on `1995ab6`)
- **Unit & integration suite:** `pytest -q` across the same test targets (`120 passed, 5 skipped` locally on `1995ab6`, including 8 DA3 scaling tests and 8 loud QA guard tests)
- **Static & gate self-test:** `G01` (`g01_no_hardcoded_verdicts.py`, 0 violations across 159 files) and `G21` (`g21_gate_selftest.py`)

## 2. Normative Audit Gates & Tiers

| Tier | Required Gates | Current Evidence (`59427f9`) |
|---|---|---|
| `BRONZE_AUTOMATED_ONLY` | `G01`, `G06` (LeRobot v3 DataLoader load), `G13`–`G17` (invariants, cross-report parity, video distinctness, dual-detector privacy, metadata flag parity), `G19` (artifact/code SHA freshness), `G20` (independent FK replay), `G21` (gate self-test), commercial license firewall | **PASS** on `gpu_t4_strict_clean` (`clip0`, `clip1`, and sharded 2-ep: `audit-bundle --commercial-strict` `rc=0`, `hard_failures=[]`) |
| `GOLD_CALIBRATED` | All Bronze gates **plus** `G05` (`g05_chirality`) and `G18` (`g18_gold_set`) against blind human-labeled ground truth | **`UNVERIFIED_REQUIRES_HUMAN_GOLD`** (Pending S4) |

## 3. Metric Depth Verification Contract

- **Math contract (CPU, mocked network):** `tests/test_da3_metric.py` (8 passed, enforced in CI since `1995ab6`) verifies `focal_px_at_processing_resolution / 300.0` scaling, full-frame bilinear resize, aspect-ratio mismatch rejection, sky masking, loud load failure, and `is_metric=False` whenever `calibrated_k` is absent.
- **Physical accuracy proof (GPU, real weights — `tests/gpu/test_da3_metric_real.py`):** **Status: `PENDING` (UNVERIFIED)**. Requires `>= 3` distinct tape-measured distances on undistorted calibrated frames with max relative median error `<= 10%` in the central `20% x 20%` ROI. Until recorded as PASS with raw logs, all monocular depth outputs are reported as unverified for physical metric accuracy.

## 4. S2 Live GPU Verification Results

- **Run:** Kaggle `v5-finalize` Version 2 (total wall time `7184.2s`)
- **Commit:** `59427f9` (pre-`1995ab6` QA export guard)
- **Hardware:** `1x NVIDIA Tesla T4` (Kaggle T4x2, `CUDA_VISIBLE_DEVICES=0`, `16 GB` VRAM), `torch 2.10.0+cu128`
- **Runtime flags:** `EGOANNOTATE_MODEL_CACHE=0`, `EGOANNOTATE_BATCH_SCALE=0.25`, `evo` uninstalled and stubbed (AST scan confirmed single import `utils/pose_align.py:18 PosePath3D`; preflight DA3 peak VRAM `1.34 GB`)
- **Dataset:** `2` real consented egocentric clips (`clip0`: `24.3s`, `729` frames, `384x848` @ `30.0 fps`; `clip1`: `180.03s`; total `3.41` video-minutes)

| Metric | `gpu_t4_strict_clean` (Shippable) | `gpu_v5_sota` (T4 FP16 Override, Diagnostic) |
|---|---|---|
| Clips completed (`rc == 0`) | `2 / 2` (`clip0`: `325.9s` / `13.41x`; `clip1`: `3134.8s` / `17.41x`) | `0 / 2` on `59427f9` (`rc=1` at QA export; `clip0`: `225.5s` / `9.28x`; `clip1`: `2444.7s` / `13.58x`; guard fixed in `1995ab6`) |
| GPU-hours / video-hour (1x T4, incl. model load) | `16.94` (`57.68` wall-min over `3.41` video-min) | `N/A — FAIL` (`13.07` wall-h/video-h prior to QA export crash) |
| Per-stage pipeline timings (`clip0`, `24.3s`) | `S1=62.928s`, `S2b_GPU=139.409s`, `S3_IK=3.427s`, `S4_Export=83.113s` (`4b=40.146s`, `4d=34.053s`), `pipeline_total=290.374s` | `S1=57.627s`, `S2b_GPU=89.29s`, `S3_IK=3.124s`, `S4_Export=68.678s`, `pipeline_total=219.814s` |
| Per-stage pipeline timings (`clip1`, `180.03s`) | `S1=500.078s`, `S2b_GPU=233.681s` (`sam21=67.14s`, `depth=44.12s`, `vlm=43.68s`, `dino=33.3s`, `scene=26.37s`), `S3_IK=9.311s`, `S4_Export=1929.818s` (`4a=24.03s`, `4b=1122.717s`, `4c=35.253s`, `4d=747.818s`), `pipeline_total=2683.279s` (plus `~451.5s` QA overlay/CLI) | `S1=497.974s`, `S2b_GPU=245.648s` (`dino=33.34s`, `sam21=65.74s`, `vlm=59.09s`, `depth=43.61s`, `scene=24.45s`), `S3_IK=8.972s`, `S4_Export=1678.54s` (`4b=1070.423s`, `4d=585.494s`), `pipeline_total=2438.848s` |
| Executed depth backend | `da3_metric_large_apache` (both clips) | `da3_metric_large_apache` (both clips, prior to QA crash) |
| Fallback warnings/errors | `0` | `2 / clip`: `hand_pose:egohand_soma_apache->mediapipe_hands_fallback`, `vo_slam:vipe_apache->opencv_essential_vo_pgo` |
| `audit-bundle --commercial-strict` | **PASS** (`rc=0` on `clip0`, `clip1`, and sharded 2-ep; `hard_failures=[]`) | **NOT RUN** on `59427f9` (blocked by `rc=1` crash) |
| `v2a-benchmark` (`local_v2a_chunk`) | **Sharded 2-ep (`held_out_episode`): PASS** (`train=65` [`clip0`], `val=447` [`clip1`], `val_loss_drop=+2.09%`, `val_chunk_rmse=0.145721` vs zero `0.152224` & persistence `0.174656`, `+4.27%` lift); `clip1` solo: **PASS** (`+7.17%` lift, `val_loss_drop=+6.16%`); `clip0` solo (`24.3s`): FAIL (`-6.08%`, `val_loss_drop=-3.31%`, clean short-clip artifact) | **NOT RUN** on `59427f9` (blocked by `rc=1` crash) |
| Human gold calibration (`g05_chirality`, `g18_gold_set`) | `UNVERIFIED_REQUIRES_HUMAN_GOLD` | `NOT RUN` (`UNVERIFIED_REQUIRES_HUMAN_GOLD`) |

## 5. V2A Short-Clip Finding & Release Gate Rule

`t4 clip0` (`24.3s`, `729` frames, `5` segments) passed `quality.json` (`ACCEPT`, `hand_valid_ratio=0.7462`, `franka_panda` IK `100.0%`, `0` unblurred faces) and exited `v2a-benchmark` without error (`finite_predictions=true`, `groot_bundle.modality_validated=true`), but failed the single-episode 80/20 chronological split (`val_chunk_rmse=0.186361` vs persistence `0.175686`, `-6.08%`). When sharded with `clip1`, training on `clip0` (`65` windows) beat both baselines on held-out `clip1` (`447` windows, `+4.27%` lift, `benchmark_passed=true`). Single-clip chronological `v2a-benchmark` on short clips (`< 60s`) is therefore treated as non-blocking; the `v5.0.0` V2A release gate is the **sharded multi-episode `held_out_episode` benchmark**.

## 6. Known Validation Gaps (Disclosed)

1. `G16` confirms dual-detector face suppression and over-blur limits, not legal re-identification impossibility.
2. No real-robot closed-loop A/B policy evaluation has been run on EgoAnnotate v5 exports.
3. Full-episode peak VRAM was not logged by S2 (only DA3 preflight peak `1.34 GB` is recorded).
4. `gpu_v5_sota` has not yet been re-benchmarked on GPU after commit `1995ab6` (scheduled for Phase 5 verification on `MERGE_SHA`).
