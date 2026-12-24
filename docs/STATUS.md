# EgoAnnotate — Engineering Status (`v5.0.1` Housekeeping)

**Released Tag:** `v5.0.0` (`e17b6dd`, BRONZE automated tier, `t4_release_gate: PASS`)
**Next Patch Tag:** `v5.0.1` (fail-fast QA config check + persisted `qa_artifacts` in `run_report.json` + Version 3 doc refresh)
**Branch:** `main`
**Shippable Production Stack:** `gpu_t4_strict_clean`
**Diagnostic Stack (Not Shippable Yet):** `gpu_v5_sota`
**Last updated:** 2026-12-23

## Component Readiness Matrix

| Subsystem | Live In-Process? | Default Backend (`gpu_t4_strict_clean`) | Current Status | Known Limits / Fallbacks |
|---|---|---|---|---|
| Commercial IP Firewall | Yes | `registry.py` (`CommercialLicenseError`) | Verified in CI & Kaggle V3 (`e17b6dd`) | Blocks MoGe-2, Unik3D, DA-V2-Large, MANO in strict mode |
| Depth Estimation | Yes | `da3_metric_large_apache` | Verified in CI (`test_da3_metric.py`) & Kaggle V3 (0 fallbacks, `1.34 GB` preflight peak VRAM); Phase 7b physical check **FAIL** | **Strictly relative (`is_metric=False`)** even with `calibrated_yaml` (uncropped drift `-25.8%` to `+25.3%`); metric tier deferred to calibrated stereo+IMU (Step 6) |
| Hand Pose (2D/3D) | Yes (`mediapipe_hands`) / Sidecar (`egohand_soma_apache`) | `mediapipe_hands` (`0.10.21`) | Verified in CI & Kaggle V3 (`gpu_t4_strict_clean`: 0 fallbacks) | `gpu_v5_sota` degrades `egohand_soma_apache -> mediapipe_hands_fallback` when no live checkpoint/sidecar is supplied |
| Camera Pose / VO | Yes (`opencv_essential_vo`) / Sidecar (`vipe_apache`) | `opencv_essential_vo` | Verified in CI & Kaggle V3 (`gpu_t4_strict_clean`: 0 fallbacks) | `gpu_v5_sota` degrades `vipe_apache -> opencv_essential_vo_pgo` when no clean-IP ViPE sidecar is supplied |
| Object Detection & Mask Tracking | Yes | `grounding_dino_apache` + `sam21_apache` | Verified in CI & Kaggle V3 (`gpu_t4_strict_clean`: `rc=0`, 0 fallbacks) | T4 16 GB requires `EGOANNOTATE_MODEL_CACHE=0` and `EGOANNOTATE_BATCH_SCALE=0.25` |
| Semantic Captioning | Yes | `qwen3_vl_local` (`Qwen/Qwen3-VL-4B-Instruct`) | Verified in Kaggle V3 (`gpu_t4_strict_clean`: `rc=0`, FP16 on T4) | `gpu_v5_sota` defaults to `bf16` (24 GB+ GPUs only) |
| Multi-Embodiment IK & Replay | Yes | Batched IK + PyBullet replay (`G20`) | Verified in CI & Kaggle V3 (`gpu_t4_strict_clean`: `audit_rc=0`) | Kinematic replay verification only; no physical robot transfer claim |
| Privacy Redaction | Yes | Dual-detector face blur (`G16`) | Verified in CI & Kaggle V3 (`audit-bundle --commercial-strict` `rc=0`) | Pseudonymized (`redacted_pseudonymised_not_anonymous`), not legally anonymous |
| LeRobot v3 + GR00T Bridge | Yes | `lerobot==0.4.4` (`video_backend="pyav"`) | Verified in CI (`G06`) & Kaggle V3 (single-clip + 2-ep sharded `pack_rc=0`, `audit_rc=0`) | `S4_Export` dominates runtime (`1929.818s` on 180.03s `t4` clip in V2 `59427f9`, `71.9%` of pipeline time) |
| QA Export (`export_qa_artifacts`) | Yes | Reads `parquet_json/episode_ir.json` | **PASS** on `gpu_t4_strict_clean` & `gpu_v5_sota` (`v5_diagnostic_no_qa_crash: PASS` in Kaggle V3); `v5.0.1` adds fail-fast pre-pipeline check and `run_report.json` persistence | Fails fast before `pipe.run_video()` if any profile QA flag is `true` without `parquet_json`; skips cleanly and persists `{"skipped": "qa_disabled_in_profile"}` when all profile QA flags are `false` |
| V2A Benchmark Harness | Yes | `v2a_groot_harness.py` (`local_v2a_chunk`) | **PASS** on sharded 2-ep (`held_out_episode`, `t4` `+4.27%`, `v5` `+3.45%`) & `clip1` (`t4` `+7.17%`, `v5` `+7.47%`) | `clip0` (`24.3s`) solo chronological split failed (`-6.08%`, no crash) — provisional short-clip artifact (2-clip sample) |
| Human Gold Calibration (`G05`/`G18`) | Tooling ready | `scaffold-gold` + `g18_gold_set_thresholds.py` | **`UNVERIFIED_REQUIRES_HUMAN_GOLD`** | All current bundles cap at `BRONZE_AUTOMATED_ONLY` |

## Active Post-BRONZE / On-Prem Blockers

1. **Metric Depth Policy (Phase 7b FAIL -> Option 2 Adopted):** Real-weight `tests/gpu/test_da3_metric_real.py` failed on both cropped (`+36.5%` to `+129.7%`) and uncropped `1280x720` frames (`-25.8%` to `+25.3%`, `3/6` within `10%`, `ego_m == off_m`). Monocular DA3 is permanently locked to `is_metric=False` even with `calibrated_yaml`; calibrated stereo+IMU is the designated metric tier (Step 6). No monocular run may claim physical metric depth.
2. **Human Gold Set (S4):** `g05_chirality` and `g18_gold_set` are `UNVERIFIED_REQUIRES_HUMAN_GOLD`. Blind human annotations on real clips are required before awarding `GOLD_CALIBRATED`.
3. **On-Prem GPL-3.0 Hygiene (`evo` and `plyfile`):** S2 AST scan confirmed `depth_anything_3/utils/pose_align.py:18` imports `evo.core.trajectory.PosePath3D` at module import time (`evo` is GPL-3.0; stubbed in Kaggle V2/V3, real package absent). Upstream `depth_anything_3/utils/export` also imports `plyfile` (GPL-3.0). Both must be stripped via a trimmed Apache-2.0 internal wheel or direct weight loader before shipping containers/environments to customer on-prem GPUs.
4. **Export Throughput Optimization:** `gpu_t4_strict_clean` measured `15.93 GPU-h/video-h` on 1x T4 in Kaggle V3 (`v5` measured `12.83 GPU-h/video-h`; V2 per-stage telemetry showed `S4_Export=1929.8s` + `S1=500.1s` vs `S2b_GPU=233.7s` on `clip1`). Export/CPU optimization is the primary compute cost lever.
5. **`gpu_v5_sota` Sidecar Fallbacks:** Remains diagnostic-only (`hard_failures=[commercial_strict_degradations:2]` per clip in Kaggle V3) until live commercial-clean `egohand_soma_apache` and `vipe_apache` runtimes (or sidecar workflows) replace the current fallbacks.
