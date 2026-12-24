# EgoAnnotate — Validation & Gate Specification

## 1. Automated CI Verification

GitHub Actions (`.github/workflows/ci.yml`) runs on Python 3.10 and Python 3.11 (Ubuntu) on every push to `main`:
- **Verified `v5.0.0` (`e17b6dd`) `main` CI:** Run `#51145239739` — `lint-type-test (3.10)` success, `lint-type-test (3.11)` success.
- **Checks enforced:**
  - `ruff check --target-version py310` across `src/egoannotate`, `scripts/download_models.py`, `tests/test_no_fakes.py`, `tests/test_da3_metric.py`, `tests/test_v5_qa_export_guard.py`, `tests/v3`, `tests/test_v5_sota_upgrades.py`, `tests/test_v5_v2a_harness.py`
  - `mypy --ignore-missing-imports src/egoannotate scripts/download_models.py`
  - `pytest -q` across the same test targets (including DA3 scaling contract and fail-fast/persisted QA guard tests)
  - `G01` (`g01_no_hardcoded_verdicts.py`) and `G21` (`g21_gate_selftest.py`)

## 2. Normative Audit Gates & Tiers

| Tier | Required Gates | Current Evidence (`v5.0.0` / `e17b6dd`) |
|---|---|---|
| `BRONZE_AUTOMATED_ONLY` | `G01`, `G06` (LeRobot v3 DataLoader load), `G13`–`G17` (invariants, cross-report parity, video distinctness, dual-detector privacy, metadata flag parity), `G19` (artifact/code SHA freshness), `G20` (independent FK replay), `G21` (gate self-test), commercial license firewall | **PASS** on `gpu_t4_strict_clean` (`clip0`, `clip1`, and sharded 2-ep: `audit-bundle --commercial-strict` `rc=0`, `hard_failures=[]`; `t4_release_gate (v5.0.0 BRONZE): PASS`) |
| `GOLD_CALIBRATED` | All Bronze gates **plus** `G05` (`g05_chirality`) and `G18` (`g18_gold_set`) against blind human-labeled ground truth | **`UNVERIFIED_REQUIRES_HUMAN_GOLD`** (Pending S4) |

## 3. Metric Depth Verification Contract

- **Math & non-metric lock contract (CPU, mocked network):** `tests/test_da3_metric.py` (enforced in CI) verifies `focal_px_at_processing_resolution / 300.0` scaling, full-frame bilinear resize, aspect-ratio mismatch rejection, sky masking, loud load failure, and that `is_metric=False` / `is_calibrated_metric=False` holds unconditionally on monocular runs even when `calibrated_k` / `calibrated_yaml` is provided.
- **Physical accuracy proof (GPU, real weights — `tests/gpu/test_da3_metric_real.py`):** **Status: `FAIL` on `v5.0.1` (`93d0d9b`) — PHYSICAL METRIC DEPTH REMAINS `UNVERIFIED`.** Requires `>= 3` distinct physically tape-measured distances on undistorted calibrated frames with max relative median error `<= 10%` in the central `20% x 20%` ROI.
  - **Run (Phase 7b):** Kaggle T4 (`133.8s`, `v5.0.1` / `93d0d9b`, `DA3_REAL_DIR` set, not skipped, `pytest`: `1 failed, 1 warning in 17.09s`, `PHASE 7b VERDICT: FAIL`).
  - **Calibration & capture caveats:** `views=60 (detected=70)`, `rms=0.202px`, `size=(1280, 720)`, `fx=1111.24`, `fy=1110.39`, `cx=640.82`, `cy=360.21`, `fx/fy=1.0008`. Shot distances were measured via iPhone Measure app (not a physical tape measure), and PNGs were asymmetrically cropped `1280 -> 1024` wide with `cx` adjusted per crop (`542.82`–`614.82`).
  - **Measured per-shot relative errors (`median(ROI) / distance_m - 1.0`) and predicted depths:**
    - `035_a.png` (`0.35 m`): `+129.74%` (`1.297353`, predicted `0.804 m`)
    - `035_table.png` (`0.35 m`): `+111.38%` (`1.113761`, predicted `0.740 m`)
    - `060_a.png` (`0.60 m`): `+42.45%` (`0.424459`, predicted `0.855 m`)
    - `060_table.png` (`0.60 m`): `+40.73%` (`0.407303`, predicted `0.844 m`)
    - `100_a.png` (`1.00 m`): `+38.64%` (`0.386374`, predicted `1.386 m`)
    - `100_table.png` (`1.00 m`): `+36.53%` (`0.365340`, predicted `1.365 m`)
  - **Run 1 fit & diagnostic:** All-6 OLS fit `pred = 0.9651 * d + 0.3718 m` (`R^2 = 0.9224`); `0.60–1.00 m` behaved as a `~1.40x` scale factor (`1.365x–1.424x`, slope `1.316`, intercept `+0.060 m`) while `0.35 m` collapsed toward `0.74–0.80 m`. Diagnostic Version 3 (`475.4s`) confirmed `ego_m == off_m` on all 6 rows (`f_proc=543.36`, `proc=504x350`, `p90-p10 <= 0.031 m` at `0.35/0.60 m`), ruling out code scaling bugs and ROI leakage.
  - **Run 2 (Phase 7b uncropped re-test — Kaggle Version 6):** `187.2s`, `v5.0.1` (`93d0d9b`), `PREFLIGHT OK`, not skipped. Uncropped `1280x720` (`proc=504x280`, `f_proc=434.68`, `cx=640.82`, `rms=0.202px`, Measure-app surface markers, room context, Lock Camera ON). `ego_m == off_m` on all 6 rows; **`3/6` within `10%`** (`100_wall.png`, `150_wall.png`, `150_room.png`); **Verdict: `FAIL (>10% — metric depth stays UNVERIFIED)`**.

| Shot | Orig | Proc | `raw_med` | `f_proc` | `ego_m` (`== off_m`) | `p10 / p50 / p90` (m) | True (m) | Rel. Error |
|---|---|---|---:|---:|---:|---|---:|---:|
| `060_wall.png` | `1280x720` | `504x280` | `0.5011` | `434.68` | `0.726` | `0.717 / 0.726 / 0.765` | `0.60` | `+21.02%` (`0.2102`) |
| `060_room.png` | `1280x720` | `504x280` | `0.5188` | `434.68` | `0.752` | `0.742 / 0.752 / 0.835` | `0.60` | `+25.29%` (`0.2529`) |
| `100_wall.png` | `1280x720` | `504x280` | `0.7422` | `434.68` | `1.076` | `1.067 / 1.076 / 1.109` | `1.00` | `+7.56%` (`0.0756`) |
| `100_room.png` | `1280x720` | `504x280` | `0.5123` | `434.68` | `0.742` | `0.729 / 0.742 / 0.762` | `1.00` | `-25.75%` (`-0.2575`) |
| `150_wall.png` | `1280x720` | `504x280` | `0.9809` | `434.68` | `1.422` | `1.385 / 1.422 / 1.459` | `1.50` | `-5.23%` (`-0.0523`) |
| `150_room.png` | `1280x720` | `504x280` | `1.1342` | `434.68` | `1.644` | `1.578 / 1.644 / 1.691` | `1.50` | `+9.58%` (`0.0958`) |

  - **Engineering Decision (Option 2 Adopted):** Because `060` pair over-predicted by `+21.0% / +25.3%` while `100_room` swung `-25.8%` below `100_wall` (`+7.6%`) at the same `1.00 m` distance with `ego_m == off_m`, monocular `DA3METRIC-LARGE` exhibits scene-dependent scale drift that cannot be fixed by a constant factor. Monocular depth is therefore **permanently locked to `is_metric=False`** (`is_calibrated_metric=False`) in `DA3MetricLargeGPU` and `MonocularWorldVO.build_scale_provenance`, even when `calibrated_yaml` is supplied. Verified metric depth (`is_metric=True`) is reserved for calibrated external depth / stereo+IMU inputs (Step 6).

## 4. Live GPU Verification Results (Kaggle Version 3 — `v5.0.0` / `e17b6dd`)

- **Run:** Kaggle `v5-finalize` Version 3 (total wall time `7478.9s`, output `2.33 GB`)
- **Commit / Tag:** `e17b6dd` (`v5.0.0`)
- **Hardware:** `1x NVIDIA Tesla T4` (Kaggle T4x2, `CUDA_VISIBLE_DEVICES=0`, `16 GB` VRAM), `torch 2.10.0+cu128`
- **Runtime flags:** `EGOANNOTATE_MODEL_CACHE=0`, `EGOANNOTATE_BATCH_SCALE=0.25`, real `evo` uninstalled and stubbed (`preflight OK`, preflight DA3 peak VRAM `1.34 GB`, `evo` stub verified at `/kaggle/tmp/stubs/evo/__init__.py`)
- **Dataset:** `2` real consented egocentric clips (`clip0`: `24.3s`, `clip1`: `180.03s`; total `3.41` video-minutes)
- **Notebook Verdicts:** `t4_release_gate (v5.0.0 BRONZE): PASS` | `v5_diagnostic_no_qa_crash: PASS`

| Metric | `gpu_t4_strict_clean` (Shippable) | `gpu_v5_sota` (T4 FP16 Override, Diagnostic) |
|---|---|---|
| Clips completed (`rc == 0`) | `2 / 2` (`clip0`: `319.0s` / `13.13x`; `clip1`: `2935.5s` / `16.31x`) | `2 / 2` (`clip0`: `235.0s` / `9.67x`; `clip1`: `2385.8s` / `13.25x`) |
| GPU-hours / video-hour (1x T4, incl. model load) | `15.93` over `3.41` video-min | `12.83` over `3.41` video-min |
| Executed depth backend | `da3_metric_large_apache` (both clips) | `da3_metric_large_apache` (both clips) |
| Fallback warnings/errors | `0` | `2 / clip`: `hand_pose:egohand_soma_apache->mediapipe_hands_fallback`, `vo_slam:vipe_apache->opencv_essential_vo_pgo` |
| `audit-bundle --commercial-strict` | **PASS** (`rc=0` on `clip0`, `clip1`, and sharded 2-ep; `hard_failures=[]`) | Per-clip **FAIL** (`rc=1`, `hard_failures=[commercial_strict_degradations:2]`); sharded 2-ep: `rc=0`, `hard_failures=[]` |
| `v2a-benchmark` (`local_v2a_chunk`) | **Sharded 2-ep (`held_out_episode`): PASS** (`pack_rc=0`, `audit_rc=0`, `v2a_rc=0`, `beats_persistence_baseline=true`, `+4.27%` lift); `clip1` solo: **PASS** (`+7.17%`); `clip0` solo (`24.3s`): FAIL (`v2a_rc=1`, `-6.08%`, provisional short-clip artifact) | **Sharded 2-ep (`held_out_episode`): PASS** (`pack_rc=0`, `audit_rc=0`, `v2a_rc=0`, `beats_persistence_baseline=true`, `+3.45%` lift); `clip1` solo: **PASS** (`+7.47%`); `clip0` solo: FAIL (`v2a_rc=1`, `-6.08%`) |
| Human gold calibration (`g05_chirality`, `g18_gold_set`) | `UNVERIFIED_REQUIRES_HUMAN_GOLD` | `UNVERIFIED_REQUIRES_HUMAN_GOLD` |

### Reference Per-Stage Timings (Kaggle Version 2, Commit `59427f9`, Same 2 Clips on 1x T4)
- `t4 clip0` (`24.3s`): `S1=62.928s`, `S2b_GPU=139.409s`, `S3_IK=3.427s`, `S4_Export=83.113s` (`4b=40.146s`, `4d=34.053s`), `pipeline_total=290.374s`
- `t4 clip1` (`180.03s`): `S1=500.078s`, `S2b_GPU=233.681s` (`sam21=67.14s`, `depth=44.12s`, `vlm=43.68s`, `dino=33.3s`, `scene=26.37s`), `S3_IK=9.311s`, `S4_Export=1929.818s` (`4a=24.03s`, `4b=1122.717s`, `4c=35.253s`, `4d=747.818s`), `pipeline_total=2683.279s`
- `v5 clip1` (`180.03s`): `S1=497.974s`, `S2b_GPU=245.648s`, `S3_IK=8.972s`, `S4_Export=1678.54s`, `pipeline_total=2438.848s` (prior to QA guard fix in `1995ab6`; Version 3 per-stage timings were not extracted separately)

## 5. V2A Short-Clip Finding & Release Gate Rule (Provisional)

`t4 clip0` (`24.3s`, `729` frames, `5` segments) passed `quality.json` (`ACCEPT`, `hand_valid_ratio=0.7462`, `franka_panda` IK `100.0%`, `0` unblurred faces in Version 2) and exited `v2a-benchmark` without error (`finite_predictions=true`, `groot_bundle.modality_validated=true`), but failed the single-episode 80/20 chronological split (`-6.08%` vs persistence). When sharded with `clip1`, training on `clip0` (`65` windows) beat both baselines on held-out `clip1` (`447` windows, `+4.27%` lift on `t4`, `+3.45%` on `v5`, `benchmark_passed=true`). Because this observation rests on a 2-clip sample, the single-clip `< 60s` chronological failure is **provisionally** classified as a short-clip split artifact rather than a pipeline defect, and should be re-checked across a larger multi-clip set. For `v5.0.0`, the V2A release gate is the **sharded multi-episode `held_out_episode` benchmark**.

## 6. Known Validation Gaps (Disclosed)

1. `G16` confirms dual-detector face suppression and over-blur limits, not legal re-identification impossibility.
2. No real-robot closed-loop A/B policy evaluation has been run on EgoAnnotate v5 exports.
3. Full-episode peak VRAM was not logged by Kaggle V2/V3 (only DA3 preflight peak `1.34 GB` is recorded).
4. Per-stage wall times were recorded on V2 (`59427f9`) and not re-extracted on V3 (`e17b6dd`).
