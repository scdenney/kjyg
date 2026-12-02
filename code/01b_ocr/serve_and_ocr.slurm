#!/bin/bash
# kjyg OCR: start vLLM, run ocr_client.py over a manifest, stop vLLM.
# Adapted from textbook_kr-ocr/02_ocr/qwen36/serve_and_ocr.slurm (commit 9951359).
#
# One A100 80GB on gpu-short (4 h cap): the whole supplement is ~324 pages, about
# 20 min at the textbook_kr smoke-test rate, and gpu-short leaves the gpu_lucdh
# A40s to textbook_kr. MODEL_KEY picks the model and its flags from models.sh.
#
#   sbatch --export=ALL,MODE=pilot,MODEL_KEY=qwen36 serve_and_ocr.slurm
#   sbatch --export=ALL,MODE=full,MODEL_KEY=qwen36  serve_and_ocr.slurm
# Output goes to output/<MODE>_<MODEL_KEY>/ (override with RUN=...).
#
#SBATCH --job-name=kjyg-ocr
#SBATCH --account=humanities
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsstore/user/denneysc/kjyg_ocr/logs/%j.out
#SBATCH --error=/zfsstore/user/denneysc/kjyg_ocr/logs/%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.c.denney@hum.leidenuniv.nl

set -uo pipefail

ROOT=/zfsstore/user/denneysc/kjyg_ocr
CODE="${ROOT}/code"
VENV=/zfsstore/user/denneysc/gei_textbooks/ocr_pipeline/.venv_vllm   # shared; do not reinstall: breaks torch
MODE="${MODE:-pilot}"
MODEL_KEY="${MODEL_KEY:-qwen36}"
source "${CODE}/models.sh"
RUN="${RUN:-${MODE}_${MODEL_KEY}}"
OUT="${ROOT}/output/${RUN}"
PORT=$((8000 + SLURM_JOB_ID % 1000))   # unique per job: two jobs on one node once shared 8000

export HF_HOME=/zfsstore/user/denneysc/.hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Per-job compile caches: a shared cache once pointed at another job's node-local
# /scratchdata directory and vLLM failed with PermissionError (job 5088307).
CACHE="${TMPDIR:-/tmp/kjyg_${SLURM_JOB_ID}}/cache"
export VLLM_CACHE_ROOT="${CACHE}/vllm" TORCHINDUCTOR_CACHE_DIR="${CACHE}/inductor" TRITON_CACHE_DIR="${CACHE}/triton"
mkdir -p "${CACHE}"

echo "Job ${SLURM_JOB_ID} on ${SLURMD_NODENAME} (${SLURM_JOB_PARTITION}) | $(date)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd';')"
echo "MODE=${MODE} RUN=${RUN} MODEL_KEY=${MODEL_KEY} MODEL=${MODEL} VLLM_ARGS=${VLLM_ARGS} CLIENT_ARGS=${CLIENT_ARGS}"
mkdir -p "${OUT}"

"${VENV}/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --dtype bfloat16 \
    --max-model-len "${MAXLEN}" \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.92 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --host 127.0.0.1 --port ${PORT} ${VLLM_ARGS} \
    > "${ROOT}/logs/vllm_${SLURM_JOB_ID}_${RUN}.log" 2>&1 &
PID=$!

for i in $(seq 1 1200); do
    curl -s "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { echo "server ready after ${i}s"; break; }
    kill -0 ${PID} 2>/dev/null || { echo "server died during startup:"; tail -40 "${ROOT}/logs/vllm_${SLURM_JOB_ID}_${RUN}.log"; exit 1; }
    sleep 1
done
curl -s "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || { echo "server not ready after 1200s"; kill ${PID}; exit 1; }
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

cd "${CODE}"
"${VENV}/bin/python" ocr_client.py \
    --manifest "manifest_${MODE}.csv" \
    --pdf-dir "${ROOT}/pdfs" \
    --output "${OUT}" \
    --model "${MODEL}" \
    --api-url "http://127.0.0.1:${PORT}/v1" \
    --concurrency 32 ${CLIENT_ARGS}
EXIT_CODE=$?

kill ${PID} 2>/dev/null; wait ${PID} 2>/dev/null
echo "Finished $(date) | exit ${EXIT_CODE} | output ${OUT}"
exit ${EXIT_CODE}
