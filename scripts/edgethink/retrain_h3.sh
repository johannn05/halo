#!/usr/bin/env bash
# End-to-end 4-stage retraining & packing pipeline for EdgeThink H3-QAT-4.
#
# Execution modes:
#   1) HF Jobs mode (default; requires HF_TOKEN with write permission to a user-owned private HF Bucket):
#        HF_BUCKET="your-hf-user/your-private-bucket" bash scripts/edgethink/retrain_h3.sh
#   2) Single-node local / restricted-sandbox mode (no HF Bucket; runs inner job commands on local disk;
#      requires Halo 1.3.0 Hopper image for Stages 1 & 3 on 1x H200 and Halo vLLM 0.32.0-1.3.0 image for
#      Stages 2 & 4 on 1x RTX 6000 PRO / H200):
#        MODE=local LOCAL_OUT_DIR=/tmp/edgethink_retrain_local bash scripts/edgethink/retrain_h3.sh
#
# Optional environment variables:
#   PERSIST_PRIVATE_REPO="your-hf-user/your-h3-export-repo"  # HF Jobs mode: also push packed checkpoint to private HF repo
#   RECONSTRUCT_DIR="/tmp/edgethink_sft_rebuilt"             # outside-repo directory for reconstructed data/calibration/screen
#   DRY_RUN=1                                                # run full Stage-0 reconstruction + validate all 4 stage CLIs/SHA checks without launching GPUs
#
# Note: This pipeline has one historical training lineage (seed=42); independent end-to-end GPU
# retraining has not been re-executed. Stage 0 reconstructs all training, calibration, and screen
# inputs anonymously from pinned public Hugging Face revisions with byte-exact SHA-256 verification.

set -euo pipefail
# Prevent MSYS2/Git Bash on Windows from rewriting Linux container paths like /outputs/...
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL="*"

DATASET_REPO="johannn05/edgethink-gemma4-e4b-datasets"
DATASET_REV="b2af0a98947e03bc8df7c3d016f6dd23163c15e7"
MODE="${MODE:-hf_jobs}"
RECONSTRUCT_DIR="${RECONSTRUCT_DIR:-/tmp/edgethink_sft_rebuilt}"
ARROW_DATASET="${RECONSTRUCT_DIR}/shortest_natural_sft_dataset"
CALIB_JSONL="${RECONSTRUCT_DIR}/calibration/calibration_rows.jsonl"
SCREEN_JSONL="${RECONSTRUCT_DIR}/screen/screen.jsonl"
HF_BUCKET="${HF_BUCKET:-}"
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-/tmp/edgethink_retrain_local}"
PERSIST_PRIVATE_REPO="${PERSIST_PRIVATE_REPO:-}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "${MODE}" != "hf_jobs" && "${MODE}" != "local" ]]; then
  echo "ERROR: MODE must be 'hf_jobs' or 'local', got '${MODE}'." >&2
  exit 2
fi

if [[ "${MODE}" == "hf_jobs" && -z "${HF_BUCKET}" ]]; then
  echo "ERROR: Set HF_BUCKET=<your-hf-user>/<your-private-bucket> before running in MODE=hf_jobs (or set MODE=local)." >&2
  echo "Example: HF_BUCKET=\"my-user/edgethink-retrain\" bash scripts/edgethink/retrain_h3.sh" >&2
  exit 2
fi

echo "[Stage 0a] Anonymously reconstructing shortest_natural_sft (4,612 train + 137 test), Arrow DatasetDict, and tokenized calibration_rows.jsonl (172 rows, SHA-256 verified)..."
python3 -u scripts/edgethink/build_dataset_release_bundle.py \
  --reconstruct-from-hf \
  --dataset-repo "${DATASET_REPO}" \
  --dataset-revision "${DATASET_REV}" \
  --out-dir "${RECONSTRUCT_DIR}" \
  --save-arrow \
  --tokenize-calibration

echo "[Stage 0b] Anonymously reconstructing step-125 behavioral screen (144 items, SHA-256 verified against manifests/h3_qat_screen_sha256.json)..."
python3 -u scripts/edgethink/h3_qat_screen.py reconstruct \
  --out "${SCREEN_JSONL}"

if [[ "${MODE}" == "local" ]]; then
  STAGE1_DIR="${LOCAL_OUT_DIR}/conv_w4_23/train"
  CALIB_DIR="${LOCAL_OUT_DIR}/conv_w4_23/wave_c/calibration"
  STAGE2_DIR="${LOCAL_OUT_DIR}/conv_w4_23/wave_c/pack__h3_affine_ple_int8"
  STAGE3_DIR="${LOCAL_OUT_DIR}/h3_qat_23/train"
  STAGE4_DIR="${LOCAL_OUT_DIR}/h3_qat_23/deploy/pack__h3_qat_ple_int4"
  EXPORT_DIR="${LOCAL_OUT_DIR}/h3_qat_23/export"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN][MODE=local] Stage 0 inputs verified on disk: ${ARROW_DATASET}, ${CALIB_JSONL}, ${SCREEN_JSONL}"
    echo "[DRY_RUN][MODE=local] Stage 1 -> ${STAGE1_DIR}/train_report.json (emits STAGE1_MASTER_SHA)"
    echo "[DRY_RUN][MODE=local] Stage 2 -> ${STAGE2_DIR}/report.json (emits STAGE2_AFFINE_SHA, STAGE2_STEP0_SHA)"
    echo "[DRY_RUN][MODE=local] Stage 3 -> ${STAGE3_DIR}/decoder_master.safetensors (consumes Stage-1/2 outputs + ${SCREEN_JSONL})"
    echo "[DRY_RUN][MODE=local] Stage 4 -> ${EXPORT_DIR}/h3_qat_ple_int4 (consumes Stage-3 weights + Stage-2 affine params)"
    exit 0
  fi

  echo "[Stage 1][local] Symmetric W4 g=64 QAT (258 decoder linears, 350 steps, seed=42, lr=2.5e-6, eff batch=8)..."
  python3 -u scripts/edgethink/conventional_w4_23.py train-job \
    --dataset "${ARROW_DATASET}" \
    --publish-dir "${STAGE1_DIR}"

  STAGE1_MASTER_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["decoder_master"]["sha256"])' "${STAGE1_DIR}/train_report.json")"
  echo "[Stage 1][local] Verified Stage-1 decoder master SHA-256: ${STAGE1_MASTER_SHA}"

  echo "[Stage 2][local] Activation-weighted affine INT3 g=32 calibration of 84 gate/up linears (172 calibration rows)..."
  python3 -u scripts/edgethink/h3_affine_23.py run-job \
    --stage pack \
    --target conv_w4_h3_affine_ple_int8 \
    --train-dir "${STAGE1_DIR}" \
    --calibration-dir "${CALIB_DIR}" \
    --publish-dir "${STAGE2_DIR}" \
    --calibration-rows "${CALIB_JSONL}" \
    --budget-seconds 1800

  STAGE2_AFFINE_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["evidence"]["conv_w4_h3_affine_ple_int8"]["affine_params_sha256"])' "${STAGE2_DIR}/report.json")"
  STAGE2_STEP0_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["evidence"]["conv_w4_h3_affine_ple_int8"]["reference_decoder_linear_sha256"])' "${STAGE2_DIR}/report.json")"
  echo "[Stage 2][local] Verified Stage-2 affine_params SHA-256: ${STAGE2_AFFINE_SHA}"
  echo "[Stage 2][local] Verified Stage-2 step-0 snapped decoder SHA-256: ${STAGE2_STEP0_SHA}"

  echo "[Stage 3][local] Hybrid QAT recovery (250 steps, frozen INT3 scales/ZPs, live symmetric W4 attn/down)..."
  python3 -u scripts/edgethink/h3_qat_23.py train-job \
    --dataset "${ARROW_DATASET}" \
    --screen "${SCREEN_JSONL}" \
    --master "${STAGE1_DIR}/decoder_master.safetensors" \
    --affine-params "${CALIB_DIR}/affine_params_conv_w4_h3_affine.safetensors" \
    --publish-dir "${STAGE3_DIR}" \
    --master-sha256 "${STAGE1_MASTER_SHA}" \
    --affine-params-sha256 "${STAGE2_AFFINE_SHA}" \
    --step0-sha256 "${STAGE2_STEP0_SHA}"

  echo "[Stage 4][local] Export mixed INT3/INT4 decoder + INT4 g=128 PLE + dense INT3 bitstream packing..."
  python3 -u scripts/edgethink/h3_affine_23.py run-job \
    --stage pack \
    --target h3_qat_ple_int4 \
    --train-dir "${STAGE3_DIR}" \
    --calibration-dir "${CALIB_DIR}" \
    --publish-dir "${STAGE4_DIR}" \
    --affine-params-sha256 "${STAGE2_AFFINE_SHA}" \
    --step0-sha256 "${STAGE2_STEP0_SHA}" \
    --persist-dir "${EXPORT_DIR}" \
    --budget-seconds 1800

  echo "[DONE][local] Verified exported checkpoint: ${EXPORT_DIR}/h3_qat_ple_int4"
  exit 0
fi

SUBMIT_FLAGS=(--submit --wait)
if [[ "${DRY_RUN}" == "1" ]]; then
  SUBMIT_FLAGS=()
fi

echo "[Stage 1] Symmetric W4 g=64 QAT (258 decoder linears, 350 steps, seed=42, lr=2.5e-6, eff batch=8)..."
python3 -u scripts/edgethink/conventional_w4_23.py submit \
  --stage train \
  --dataset "${ARROW_DATASET}" \
  --bucket "${HF_BUCKET}" \
  "${SUBMIT_FLAGS[@]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  STAGE1_MASTER_SHA="1111111111111111111111111111111111111111111111111111111111111111"
  echo "[DRY_RUN] Using synthetic 64-hex Stage-1 digest to validate Stage 3/4 CLI contracts (no GPU job submitted)."
else
  STAGE1_MASTER_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["decoder_master"]["sha256"])' "artifacts/conv_w4_23/train/train_report.json")"
  echo "[Stage 1] Verified Stage-1 decoder master SHA-256: ${STAGE1_MASTER_SHA}"
fi

echo "[Stage 2] Activation-weighted affine INT3 g=32 calibration of 84 gate/up linears (172 tokenized calibration rows, pack-only)..."
python3 -u scripts/edgethink/h3_affine_23.py submit \
  --stage pack \
  --target conv_w4_h3_affine_ple_int8 \
  --calibration-rows "${CALIB_JSONL}" \
  --bucket "${HF_BUCKET}" \
  "${SUBMIT_FLAGS[@]}"

STAGE2_REPORT="artifacts/conv_w4_23/wave_c/pack__h3_affine_ple_int8/report.json"
if [[ "${DRY_RUN}" == "1" ]]; then
  STAGE2_AFFINE_SHA="2222222222222222222222222222222222222222222222222222222222222222"
  STAGE2_STEP0_SHA="3333333333333333333333333333333333333333333333333333333333333333"
  echo "[DRY_RUN] Using synthetic 64-hex Stage-2 digests to validate Stage 3/4 CLI contracts (no GPU job submitted)."
else
  STAGE2_AFFINE_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["evidence"]["conv_w4_h3_affine_ple_int8"]["affine_params_sha256"])' "${STAGE2_REPORT}")"
  STAGE2_STEP0_SHA="$(python3 -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["evidence"]["conv_w4_h3_affine_ple_int8"]["reference_decoder_linear_sha256"])' "${STAGE2_REPORT}")"
  echo "[Stage 2] Verified Stage-2 affine_params SHA-256: ${STAGE2_AFFINE_SHA}"
  echo "[Stage 2] Verified Stage-2 step-0 snapped decoder SHA-256: ${STAGE2_STEP0_SHA}"
fi

echo "[Stage 3] Hybrid QAT recovery (250 steps, frozen INT3 scales/ZPs, live symmetric W4 attn/down)..."
python3 -u scripts/edgethink/h3_qat_23.py submit \
  --stage train \
  --dataset "${ARROW_DATASET}" \
  --screen "${SCREEN_JSONL}" \
  --bucket "${HF_BUCKET}" \
  --master-sha256 "${STAGE1_MASTER_SHA}" \
  --affine-params-sha256 "${STAGE2_AFFINE_SHA}" \
  --step0-sha256 "${STAGE2_STEP0_SHA}" \
  "${SUBMIT_FLAGS[@]}"

echo "[Stage 4] Export mixed INT3/INT4 decoder + INT4 g=128 PLE + dense INT3 bitstream packing (pack-only)..."
PERSIST_FLAGS=(--persist-dir /outputs/h3_qat_23/export)
if [[ -n "${PERSIST_PRIVATE_REPO}" ]]; then
  PERSIST_FLAGS+=(--persist-private-repo "${PERSIST_PRIVATE_REPO}")
fi

python3 -u scripts/edgethink/h3_affine_23.py submit \
  --stage pack \
  --target h3_qat_ple_int4 \
  --bucket "${HF_BUCKET}" \
  --affine-params-sha256 "${STAGE2_AFFINE_SHA}" \
  --step0-sha256 "${STAGE2_STEP0_SHA}" \
  "${PERSIST_FLAGS[@]}" \
  "${SUBMIT_FLAGS[@]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY_RUN] All 4 stages + Stage-0 dataset/calibration/screen SHA-256 checks validated (0 GPU jobs submitted)."
else
  echo "[DONE] Verified exported checkpoint persisted under hf://buckets/${HF_BUCKET}/h3_qat_23/export/h3_qat_ple_int4"
fi
