# EgoAnnotate v5.0 Commercial License & Model-BOM Audit (December 2026)

**Four-Layer IP Policy:** Every default commercial component must be audited across **code license**, **weights license**, **training-data lineage**, and **codec/patent obligations**. Checkpoint license is governed strictly by the `LICENSE` file inside the exact pinned checkpoint hash — never by secondary summaries. Non-commercial (`CC-BY-NC*`), `AGPL`, and `MANO/SMPL`-gated components are blocked by the commercial firewall unless `runtime.allow_non_commercial_plugins: true` is explicitly set for R&D only.

## 1. Default Commercial Stack (Apache-2.0 / MIT / BSD / zlib)

| Component | Default Checkpoint / Package | Code License | Weights License | Commercial Default | Source / Notes |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **EgoAnnotate Core** | v5.0.0 (`LICENSE` in repo) | MIT (current public repo) | N/A | **YES** | Commercial enterprise/VPC licensing terms require separate counsel-drafted agreement. |
| **MediaPipe Hands & Pose** | `mediapipe` 0.10.21 | Apache-2.0 | Apache-2.0 (model cards) | **YES** | CPU-runnable default hand (21-pt) & pose tracker; no MANO dependency. |
| **Grounding DINO** | `IDEA-Research/grounding-dino-base` | Apache-2.0 | Apache-2.0 | **YES** | Open-vocab object detection on keyframes. |
| **Meta SAM 2.1** | `facebook/sam2.1-hiera-small/large` | Apache-2.0 | Apache-2.0 | **YES** | Video mask propagation (SAM 3 excluded due to custom Meta terms). |
| **Depth Anything 3 Metric-Large** | `depth-anything/DA3METRIC-LARGE` | Apache-2.0 | Apache-2.0 | **YES** | Default commercial GPU depth backend; surface normals derived mathematically from depth/point maps. |
| **Depth Anything V2 Small** | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 | Apache-2.0 | **YES** | **Small ONLY** is Apache-2.0 (Base/Large/Giant are CC-BY-NC and blocked). |
| **Qwen3-VL-4B-Instruct** | `Qwen/Qwen3-VL-4B-Instruct` | Apache-2.0 | Apache-2.0 (verify pinned hash) | **YES** | Local GPU VLM. (`Qwen2.5-VL-3B` research-only and `72B` custom license are excluded.) |
| **NVIDIA ViPE (Sidecar / Optional Live CLI)** | `nv-tlabs/vipe` | Apache-2.0 (excluding Unik3D) | Per depth-prior checkpoint | **CONDITIONAL** | Commercial firewall blocks bundled `unik3d` and `moge2`; audit `THIRD_PARTY_LICENSES.md` per pinned config before deployment. |
| **EgoHand + SOMA-X (Sidecar / Optional Adapter)** | Sidecar `.egohand.npz` / optional external runtime | Apache-2.0 (verify upstream) | Verify pinned checkpoint LICENSE | **CONDITIONAL** | Falls back cleanly to MediaPipe when absent; checkpoint hash must be archived per customer job. |
| **NVIDIA Isaac GR00T N1.7 Harness** | `nvidia/GR00T-N1.7-3B` (config + bundle) | Apache-2.0 | NVIDIA Open Model License | **YES (N1.7 ONLY)** | GR00T N1 / N1.5 / N1.6 weights are non-commercial and excluded; verify checkpoint `LICENSE` file in exact N1.7 revision. |
| **SmolVLA (Proof Baseline)** | `lerobot/smolvla_base` | Apache-2.0 | Apache-2.0 | **YES** | Recommended Apache-2.0 visuomotor proof baseline. |
| **MuJoCo & PyBullet** | MuJoCo 3.x / PyBullet 3.2+ | Apache-2.0 / zlib | N/A | **YES** | Independent kinematic FK and non-welded dynamic physics verification. |
| **FFmpeg (External CLI Subprocess)** | System binary | LGPL-2.1+ / GPL (build-dependent) | N/A | **CONDITIONAL** | Invoked strictly as external subprocess, never linked in-process. Verify codec patent obligations (H.264/x264 vs AV1/VP9/NVENC) per customer territory. |

## 2. Quarantined / Blocked Non-Commercial & Copyleft Components (OFF by Default)

| Component | License Restriction | Firewall Status |
| :--- | :--- | :--- |
| **Microsoft MoGe-2** (`microsoft/moge-2-vit*`) | MIT code, **CC-BY-NC-SA-4.0 non-commercial weights** (clarified Dec 2026) | **BLOCKED** in commercial profiles & `audit-bundle --commercial-strict` |
| **Unik3D / DUSt3R / MASt3R** | `CC-BY-NC-SA-4.0` | **BLOCKED** |
| **MANO / HaMeR / WiLoR / HaWoR** | Non-commercial MANO / `CC-BY-NC-ND` weights | **BLOCKED** |
| **Depth Anything V2 Base / Large / Giant & UniDepth** | `CC-BY-NC-4.0` weights | **BLOCKED** |
| **Ultralytics YOLO / YOLO-World** | `AGPL-3.0` (network clause) | **BLOCKED** |
| **NVIDIA GR00T N1 / N1.5 / N1.6 & cuRobo v1 (<=0.7.8)** | NVIDIA Non-Commercial License | **EXCLUDED** (use GR00T N1.7 / cuRobo V2 >=0.8.0 only) |
| **Meta SAM 3 / VGGT-1B** | Custom / gated non-commercial terms | **BLOCKED** |
| **RTMW-133 (`rtmw_133_apache` / Cocktail14)** | Upstream mixed dataset lineage | **BLOCKED** under `audit-bundle --commercial-strict` |
