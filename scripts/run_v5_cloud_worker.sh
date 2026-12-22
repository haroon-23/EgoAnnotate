#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${1:?Usage: bash scripts/run_v5_cloud_worker.sh <input_clips_dir> <output_dir>}"
OUT_DIR="${2:?Usage: bash scripts/run_v5_cloud_worker.sh <input_clips_dir> <output_dir>}"
PROFILE="${PROFILE:-gpu_v5_sota}"
QA_SAMPLE_EVERY="${QA_SAMPLE_EVERY:-20}"
STRICT_FLAG="${STRICT_FLAG:---strict-no-fallback}"
PY="${PY:-$(command -v python3 || command -v python)}"

mkdir -p "$OUT_DIR/episodes" "$OUT_DIR/v2a_benchmark"

echo "=== [1/5] PRE-FLIGHT DIAGNOSTICS & COMMERCIAL IP AUDIT ==="
"$PY" gates/g01_no_hardcoded_verdicts.py
"$PY" -m src.egoannotate.cli doctor > "$OUT_DIR/doctor.json"
"$PY" -m src.egoannotate.cli audit-licenses > "$OUT_DIR/license_audit.json"

echo "=== [2/5] RUNNING v5.0 BATCH (train_only + 1-in-${QA_SAMPLE_EVERY} qa_sample) ==="
IDX=0
for CLIP in "$INPUT_DIR"/*.mp4 "$INPUT_DIR"/*.MP4 "$INPUT_DIR"/*.mov "$INPUT_DIR"/*.MOV; do
  [ -f "$CLIP" ] || continue
  STEM="$(basename "${CLIP%.*}")"
  EP_OUT="$OUT_DIR/episodes/$STEM"
  if [ $((IDX % QA_SAMPLE_EVERY)) -eq 0 ]; then
    TIER="qa_sample"
  else
    TIER="train_only"
  fi
  echo "  -> [$IDX] $STEM (profile=$PROFILE, tier=$TIER)"
  "$PY" -m src.egoannotate.cli run "$CLIP" \
    --out "$EP_OUT" \
    --profile "$PROFILE" \
    --export-tier "$TIER" \
    $STRICT_FLAG
  IDX=$((IDX + 1))
done

echo "=== [3/5] 100% EPISODE G16 PRIVACY VERIFICATION ==="
for EP_DIR in "$OUT_DIR/episodes"/*; do
  [ -f "$EP_DIR/run_report.json" ] || continue
  EP_NAME="$(basename "$EP_DIR")"
  SRC_MP4="$INPUT_DIR/${EP_NAME}.mp4"
  if [ -f "$SRC_MP4" ]; then
    "$PY" gates/g16_privacy_dual_detector.py "$EP_DIR" --source "$SRC_MP4" --json-out "$EP_DIR/g16_privacy_report.json"
  else
    "$PY" gates/g16_privacy_dual_detector.py "$EP_DIR" --json-out "$EP_DIR/g16_privacy_report.json"
  fi
done

echo "=== [4/5] SHARDING LEROBOT v3.0 & AUDIT CERTIFICATE ==="
"$PY" -m src.egoannotate.cli shard-lerobot "$OUT_DIR/episodes" --out "$OUT_DIR/lerobot_v3_sharded"
"$PY" -m src.egoannotate.cli audit-bundle "$OUT_DIR/lerobot_v3_sharded" --commercial-strict --smoke-train

echo "=== [5/5] VIDEO-TO-ACTION BENCHMARK & GR00T N1.7 BUNDLE ==="
"$PY" -m src.egoannotate.cli v2a-benchmark "$OUT_DIR/lerobot_v3_sharded" \
  --out "$OUT_DIR/v2a_benchmark" \
  --backend local_v2a_chunk \
  --epochs 12 \
  --horizon 16

echo "[OK] EgoAnnotate v5.0 cloud worker batch complete -> $OUT_DIR"
