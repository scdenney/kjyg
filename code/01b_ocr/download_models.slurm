#!/bin/bash
# Download the OCR-pilot models into the shared HF cache inside SLURM, not on the login node.
# Adapted from textbook_kr-ocr/02_ocr/qwen36/download_model.slurm.
#
#   sbatch download_models.slurm
#
#SBATCH --job-name=kjyg-dl
#SBATCH --partition=cpu-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsstore/user/denneysc/kjyg_ocr/logs/dl_%j.out
#SBATCH --error=/zfsstore/user/denneysc/kjyg_ocr/logs/dl_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.c.denney@hum.leidenuniv.nl

set -uo pipefail
export HF_HOME=/zfsstore/user/denneysc/.hf_cache
VENV=/zfsstore/user/denneysc/gei_textbooks/ocr_pipeline/.venv_vllm
REPOS="${REPOS:-PaddlePaddle/PaddleOCR-VL-1.6 rednote-hilab/dots.mocr zai-org/GLM-OCR datalab-to/chandra-ocr-2}"

STATUS=0
for REPO in ${REPOS}; do
    echo "Downloading ${REPO} | $(date)"
    "${VENV}/bin/hf" download "${REPO}" || { echo "FAILED ${REPO}"; STATUS=1; continue; }
    du -sh "${HF_HOME}/hub/models--${REPO//\//--}"
done
echo "Done $(date)"
exit ${STATUS}
