# EgoAnnotate — Engineering Status (v5.0.0 Release Candidate)

**Release target:** `v5.0.0` (BRONZE automated tier)
**Branch:** `feat/v5-sota-video-to-action`
**Latest S2 GPU Benchmark Commit:** `59427f9`
**Latest Code Patch Commit:** `1995ab6` (loud QA export guard + CI coverage for DA3 & QA guard tests)
**Shippable Production Stack:** `gpu_t4_strict_clean`
**Diagnostic Stack (Not Shippable Yet):** `gpu_v5_sota`
**Last updated:** 2026-12-23

## Component Readiness Matrix

| Subsystem | Live In-Process? | Default Backend (`gpu_t4_strict_clean`) | Current Status | Known Limits / Fallbacks |
|---|---|---|---|---|
| Commercial IP Firewall | Yes | `registry.py` (`CommercialLicenseError`) | Verified in CI & S2 (`59427f9`) | Blocks MoGe-2, Unik3D, DA-V2-Large, MANO in strict mode |
| Depth Estimation | Yes | `da3_metric_large_apache` | Verified in CI (`test_da3_metric.py`) & S2 (0 fallbacks, 1.34 GB preflight peak VRAM) | `is_metric=True` requires `calibrated_yaml` pinhole/wide-FOV intrinsics; tape-measured physical proof (`tests/gpu/test_da3_metric_real.py`) is **PENDING** |
| Hand Pose (2D/3D) | Yes (`mediapipe_hands`) / Sidecar (`egohand_soma_apache`) | `mediapipe_hands` (`0.10.21`) | Verified in CI & S2 (`gpu_t4_strict_clean`: 0 fallbacks; `clip0` `hand_valid_ratio=0.7462`) | `gpu_v5_sota` degrades `egohand_soma_apache -> mediapipe_hands_fallback` when no live checkpoint/sidecar is supplied |
| Camera Pose / VO | Yes (`opencv_essential_vo`) / Sidecar (`vipe_apache`) | `opencv_essential_vo` | Verified in CI & S2 (`gpu_t4_strict_clean`: 0 fallbacks) | `gpu_v5_sota` degrades `vipe_apache -> opencv_essential_vo_pgo` when no clean-IP ViPE sidecar is supplied |
| Object Detection & Mask Tracking | Yes | `grounding_dino_apache` + `sam21_apache` | Verified in CI & S2 (`gpu_t4_strict_clean`: `rc=0`, 0 fallbacks) | T4 16 GB requires `EGOANNOTATE_MODEL_CACHE=0` and `EGOANNOTATE_BATCH_SCALE=0.25` |
| Semantic Captioning | Yes | `qwen3_vl_local` (`Qwen/Qwen3-VL-4B-Instruct`) | Verified in S2 (`gpu_t4_strict_clean`: `rc=0`, FP16 on T4) | `gpu_v5_sota` defaults to `bf16` (24 GB+ GPUs only) |
| Multi-Embodiment IK & Replay | Yes | Batched IK + PyBullet replay (`G20`) | Verified in CI & S2 (`S3_IK=9.311s` on 180.03s `t4` clip; `clip0` Franka IK `100.0%`) | Kinematic replay verification only; no physical robot transfer claim |
| Privacy Redaction | Yes | Dual-detector face blur (`G16`) | Verified in CI & S2 (`audit-bundle --commercial-strict` `rc=0`; `clip0`: 115 faces blurred, 0 remaining) | Pseudonymized (`redacted_pseudonymised_not_anonymous`), not legally anonymous |
| LeRobot v3 + GR00T Bridge | Yes | `lerobot==0.4.4` (`video_backend="pyav"`) | Verified in CI (`G06`) & S2 (single-clip + 2-ep sharded `pack_rc=0`, `audit_rc=0`) | `S4_Export` dominates runtime (`1929.818s` on 180.03s `t4` clip, `71.9%` of pipeline time) |
| QA Export (`export_qa_artifacts`) | Yes | Reads `parquet_json/episode_ir.json` | **PASS** on `gpu_t4_strict_clean`; loud guard fixed in `1995ab6` (8 unit tests) | `59427f9` crashed on `gpu_v5_sota` (omits `parquet_json`); `1995ab6` skips cleanly when all profile QA flags are `false` and fails loudly if any QA flag is `true` without `parquet_json`. Kaggle rerun pending in Phase 5 |
| V2A Benchmark Harness | Yes | `v2a_groot_harness.py` (`local_v2a_chunk`) | **PASS** on sharded 2-ep (`held_out_episode`, `+4.27%`) & `clip1` (`180.03s`, `+7.17%`) | `clip0` (`24.3s`) solo chronological split failed (`-6.08%`, no crash) — confirmed short-clip artifact because training on `clip0` generalized to held-out `clip1` |
| Human Gold Calibration (`G05`/`G18`) | Tooling ready | `scaffold-gold` + `g18_gold_set_thresholds.py` | **`UNVERIFIED_REQUIRES_HUMAN_GOLD`** | All current bundles cap at `BRONZE_AUTOMATED_ONLY` |

## Active Post-BRONZE / On-Prem Blockers

1. **Physical Metric-Depth Proof (Phase 7):** `tests/gpu/test_da3_metric_real.py` (`<= 10%` error across `>= 3` tape-measured distances) has not yet been executed on real hardware. No dataset may claim verified metric depth until it passes.
2. **Human Gold Set (S4):** `g05_chirality` and `g18_gold_set` are `UNVERIFIED_REQUIRES_HUMAN_GOLD`. Blind human annotations on real clips are required before awarding `GOLD_CALIBRATED`.
3. **On-Prem GPL-3.0 Hygiene (`evo` and `plyfile`):** S2 AST scan confirmed `depth_anything_3/utils/pose_align.py:18` imports `evo.core.trajectory.PosePath3D` at module import time (`evo` is GPL-3.0; stubbed in S2, real package absent). Upstream `depth_anything_3/utils/export` also imports `plyfile` (GPL-3.0). Both must be stripped via a trimmed Apache-2.0 internal wheel or direct weight loader before shipping containers/environments to customer on-prem GPUs.
4. **Export Throughput Optimization:** `gpu_t4_strict_clean` measured `16.94 GPU-h/video-h` on 1x T4 (`S4_Export=1929.8s` + `S1=500.1s` + QA export `~451.5s` vs `S2b_GPU=233.7s` on `clip1`). Export/CPU optimization is the primary post-`v5.0.0` cost lever.
5. **`gpu_v5_sota` Sidecar Fallbacks:** Remains diagnostic-only until live commercial-clean `egohand_soma_apache` and `vipe_apache` runtimes (or sidecar workflows) replace the current fallbacks.
