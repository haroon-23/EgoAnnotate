# EgoAnnotate

Commercial egocentric video processing pipeline for converting first-person manipulation videos into LeRobot v3.0 datasets, multi-embodiment retargeted trajectories, and auditable QA bundles.

## Scope & Bounded Claims

- **Commercial IP default:** Default profiles use Apache-2.0 / MIT / BSD components and block non-commercial weights (including MoGe-2, Unik3D, Depth Anything V2 Large, and MANO) via a runtime license firewall (`CommercialLicenseError`). See `docs/STATUS.md` regarding `depth-anything-3` transitive GPL-3.0 dependencies (`evo`, `plyfile`) before any on-prem distribution.
- **Depth & scale honesty:** Monocular depth (`depth-anything/DA3METRIC-LARGE`, Apache-2.0) is **strictly relative (`is_metric=False`)**, even when `calibrated_yaml` camera intrinsics are provided. Real-weight Phase 7b validation failed on uncropped `1280x720` frames (`-25.8%` to `+25.3%`, see `docs/VALIDATION.md`). Monocular runs make **no physical metric-depth claim**; verified metric depth (`is_metric=True`) is reserved for calibrated external depth / stereo+IMU inputs (roadmap Step 6).
- **Embodiment coverage:** Kinematic retargeting and independent forward-kinematics verification (`G20`) are implemented for the bundled URDF/YAML embodiments (`franka_panda`, `dual_arm_franka`, `unitree_g1_upper`, `unitree_h1_upper`, `allegro_hand_right`, `teleop_glove`) plus custom URDFs onboarded via `egoannotate onboard-urdf`. Retargeting is kinematic with workspace clamping and PyBullet replay verification; it does not claim zero-shot physical deployment on arbitrary robots.
- **Privacy posture:** Video redaction produces **pseudonymized** training clips (`redacted_pseudonymised_not_anonymous`) with dual-detector face verification (`G16`). It does not claim legal anonymization under GDPR/CCPA.
- **Audit tiers:** Automated pipeline runs earn at most **`BRONZE_AUTOMATED_ONLY`**. **`GOLD_CALIBRATED`** requires blind human-labeled ground truth passing `G05` and `G18` (currently `UNVERIFIED_REQUIRES_HUMAN_GOLD`).
- **Downstream V2A harness:** `egoannotate v2a-benchmark` (`local_v2a_chunk`, `trainability_smoke_policy_not_production_vla`) verifies LeRobot v3 DataLoader compatibility and tests whether a small video-to-action chunk policy beats zero and persistence baselines on exported data. It is a dataset sanity check, not a claim of downstream physical robot performance.

## Architecture (v5 Commercial Stack)

| Stage | Shippable Default (`gpu_t4_strict_clean`) | Diagnostic Profile (`gpu_v5_sota`, 24 GB+ bf16) | License Posture |
|---|---|---|---|
| Video ingest & orientation | FFmpeg / PyAV / OpenCV | FFmpeg / PyAV / OpenCV | LGPL/BSD/Apache |
| Camera pose / VO | `opencv_essential_vo` | `vipe_apache` (falls back to `opencv_essential_vo_pgo` without sidecar) | Apache-2.0 / BSD |
| Hand tracking | `mediapipe_hands` (`0.10.21`) | `egohand_soma_apache` (falls back to `mediapipe_hands_fallback` without sidecar) | Apache-2.0 |
| Depth | `da3_metric_large_apache` (fails loudly if absent) | `da3_metric_large_apache` (fails loudly if absent) | Apache-2.0 weights & code (install `--no-deps`; strip `evo`/`plyfile` before on-prem) |
| Detection & segmentation | `grounding_dino_apache` + `sam21_apache` | `grounding_dino_apache` + `sam21_apache` | Apache-2.0 |
| Semantic captioning | `qwen3_vl_local` (`Qwen/Qwen3-VL-4B-Instruct`) | `qwen3_vl_local` (`Qwen/Qwen3-VL-4B-Instruct`) | Apache-2.0 |
| Export & validation | LeRobot v3.0, RLDS, HDF5, Parquet/JSON, GR00T bridge, FK replay, QA artifacts, automated gates | LeRobot v3.0 only (QA export skipped via profile guard, persisted to `run_report.json`) | Apache-2.0 / MIT |

## Measured GPU Benchmark (v5.0.0 Verification — Kaggle Version 3)

Measured on Kaggle (`v5-finalize` Version 3), commit `e17b6dd` (`v5.0.0`), `1x NVIDIA Tesla T4` (16 GB VRAM, `torch 2.10.0+cu128`, `EGOANNOTATE_MODEL_CACHE=0`, `EGOANNOTATE_BATCH_SCALE=0.25`, real `evo` uninstalled and stubbed) across `2` real consented egocentric clips (`clip0`: `24.3s`, `clip1`: `180.03s`, total `3.41` video-minutes; total notebook runtime `7478.9s`):

| Profile | GPU-hours / Video-hour | Wall-time / Video-time | Peak VRAM (GB) | Fallbacks (`warn`/`error`) | `audit-bundle --commercial-strict` | `v2a-benchmark` (`local_v2a_chunk`) | Release Verdict |
|---|---:|---:|---:|---:|---|---|---|
| `gpu_t4_strict_clean` | `15.93` (1x T4, incl. model load & QA export) | `15.93x` (`clip0`: `13.13x`, `clip1`: `16.31x`; both `rc=0`) | Full-run `UNVERIFIED` (preflight DA3 peak `1.34 GB`) | `0` | **PASS** (`rc=0` on `clip0`, `clip1`, and sharded 2-ep; `hard_failures=[]`) | **Sharded 2-ep (`held_out_episode`): PASS** (`+4.27%` lift); `clip1` (`180.03s`): **PASS** (`+7.17%`); `clip0` (`24.3s` solo chronological): FAIL (`-6.08%`, provisional short-clip artifact) | **`t4_release_gate (v5.0.0 BRONZE): PASS`** |
| `gpu_v5_sota` (T4 FP16 override, diagnostic) | `12.83` (1x T4, incl. model load) | `12.83x` (`clip0`: `9.67x`, `clip1`: `13.25x`; both `rc=0`) | Full-run `UNVERIFIED` (preflight DA3 peak `1.34 GB`) | `2 / clip` (`hand_pose` -> `mediapipe_hands_fallback`; `vo_slam` -> `opencv_essential_vo_pgo`) | Per-clip **FAIL** (`rc=1`, `hard_failures=[commercial_strict_degradations:2]`); sharded 2-ep: `rc=0`, `hard_failures=[]` | **Sharded 2-ep (`held_out_episode`): PASS** (`+3.45%` lift); `clip1`: **PASS** (`+7.47%`); `clip0` solo: FAIL (`-6.08%`) | **`v5_diagnostic_no_qa_crash: PASS`** (non-shippable diagnostic due to 2 sidecar fallbacks) |

## Installation

### CPU / Development (CI & Audits)
```bash
pip install -e ".[dev]"
```

### GPU Runtime
Install CUDA-matched PyTorch and Torchvision first, then EgoAnnotate GPU dependencies. Install `lerobot==0.4.4` and `depth-anything-3` with `--no-deps` so `pip` does not backtrack or pull GPL-3.0 `evo`.
```bash
pip install -e ".[gpu]"
pip install --no-deps "lerobot==0.4.4" \
  "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

## Quickstart

```bash
# 1. Check local environment, URDFs, and commercial license firewall
egoannotate doctor

# 2. Run a single clip (shippable T4 16GB stack)
egoannotate run /path/to/clip.mp4 --out ./out/ep_001 --episode-id ep_001 --profile gpu_t4_strict_clean

# 3. Audit deliverables (strict commercial IP + automated gate suite)
egoannotate audit-bundle ./out/ep_001 --commercial-strict

# 4. Run dataset-only V2A loadability & persistence-baseline check
egoannotate v2a-benchmark ./out/ep_001/lerobot_v3 --out ./out/ep_001_v2a
```

## Documentation

- `docs/STATUS.md` — Component readiness, live vs. sidecar boundaries, and open blockers.
- `docs/VALIDATION.md` — Gate specification (`G01`–`G21`), CI status, GPU benchmark measurements, and human gold calibration requirements.
- `LICENSES.md` — 4-layer Bill of Materials (code, weights, runtime dependencies, quarantined non-commercial modules).
