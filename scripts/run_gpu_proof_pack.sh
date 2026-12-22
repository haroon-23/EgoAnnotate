#!/usr/bin/env bash
# Screu EgoAnnotate v4.1.0-enterprise — Live GPU Proof Pack & Container Validation Runner
# Usage:
#   bash scripts/run_gpu_proof_pack.sh /path/to/real_ego_clips /path/to/proof_pack_out
# Optional env:
#   PROFILE=gpu_t4_strict_clean     (or gpu_prod_strict_clean / gpu_prod)
#   STRICT_FLAG=--strict-no-fallback
#   SKIP_PYTEST=1                   (skip Step 2 if pytest already ran in an earlier cell)
#   RUN_DOCKER_BUILD=1              (set to 1 on Linux host with Docker + NVIDIA Container Toolkit)
set -euo pipefail

RAW_DIR="${1:?Usage: bash scripts/run_gpu_proof_pack.sh <raw_videos_dir> <out_dir>}"
OUT_DIR="${2:?Usage: bash scripts/run_gpu_proof_pack.sh <raw_videos_dir> <out_dir>}"
PROFILE="${PROFILE:-gpu_t4_strict_clean}"
STRICT_FLAG="${STRICT_FLAG:---strict-no-fallback}"
PY="${PY:-$(command -v python || command -v python3)}"

mkdir -p "$OUT_DIR"
echo "=== 1. GPU & RUNTIME ENVIRONMENT ==="
nvidia-smi
"$PY" -m src.egoannotate.cli doctor | tee "$OUT_DIR/doctor_gpu.json"
"$PY" -m src.egoannotate.cli audit-licenses | tee "$OUT_DIR/license_audit.json"

if [ "${SKIP_PYTEST:-0}" != "1" ]; then
  echo "=== 2. FULL PYTEST SUITE ON LIVE CUDA ==="
  "$PY" -m pytest -q | tee "$OUT_DIR/pytest_cuda.log"
fi

echo "=== 3. PRODUCTION MULTI-CLIP GPU BATCH ($PROFILE) ==="
"$PY" -m src.egoannotate.cli batch-gpu "$RAW_DIR" \
  --out "$OUT_DIR/episodes" \
  --profile "$PROFILE" \
  --stage-major \
  $STRICT_FLAG --shard-lerobot

SHARD_DIR="$OUT_DIR/episodes/lerobot_v3_sharded"
if [ ! -d "$SHARD_DIR" ]; then
  echo "[FAIL] Expected sharded dataset missing at $SHARD_DIR" >&2
  exit 1
fi

echo "=== 4. LOSSLESS GROOT N1.7 (v2.1) BRIDGE ==="
"$PY" -m src.egoannotate.cli export-groot-v2 "$SHARD_DIR" --out "$OUT_DIR/groot_v2_dataset"

echo "=== 5. TAMPER-EVIDENT AUDIT BUNDLE (SHARDED + SMOKE TRAIN) ==="
"$PY" -m src.egoannotate.cli audit-bundle "$SHARD_DIR" --commercial-strict --smoke-train

FIRST_EP="$(find "$OUT_DIR/episodes" -maxdepth 2 -name run_report.json -print -quit | xargs -r dirname || true)"
if [ -z "$FIRST_EP" ]; then
  echo "[FAIL] No completed episode directory found under $OUT_DIR/episodes" >&2
  exit 1
fi

echo "=== 6. EPISODE AUDIT BUNDLE ($FIRST_EP) ==="
"$PY" -m src.egoannotate.cli audit-bundle "$FIRST_EP" --commercial-strict --smoke-train

if [ "${RUN_DOCKER_BUILD:-0}" = "1" ] && command -v docker >/dev/null 2>&1; then
  echo "=== 7. DOCKERFILE.GPU BUILD & SMOKE CHECK ==="
  docker build -f Dockerfile.gpu -t screudata/egoannotate:v4.1.0-gpu .
  docker run --rm --gpus all screudata/egoannotate:v4.1.0-gpu doctor | tee "$OUT_DIR/docker_gpu_doctor.json"
fi

echo "[OK] GPU PROOF PACK COMPLETE -> $OUT_DIR"
