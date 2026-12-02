# Model settings for serve_and_ocr.slurm, selected by MODEL_KEY. Sourced by the job script.
# Serve flags and task prompts come from each model's card / vLLM recipe (checked 2026-09-23):
#   PaddleOCR-VL-1.6  https://recipes.vllm.ai/PaddlePaddle/PaddleOCR-VL-1.6
#   dots.mocr         https://github.com/rednote-hilab/dots.mocr (prompt_ocr)
#   GLM-OCR           https://huggingface.co/zai-org/GLM-OCR ("Text Recognition:")
#   Chandra 2         https://github.com/datalab-to/chandra (chandra/prompts.py OCR_PROMPT);
#                     modified OpenRAIL-M licence, free for research use
# General VLMs (qwen36, gemma4) get the journal prompt with per-page context; the OCR
# specialists get their fixed task prompt and rely on postcorrect.py.

VLLM_ARGS=""; CLIENT_ARGS=""; MAXLEN=16384
case "${MODEL_KEY}" in
  qwen36)   MODEL="Qwen/Qwen3.6-35B-A3B-FP8" ;;
  gemma4)   MODEL="google/gemma-4-31B-it"                 # BF16, 59 GB on one A100 80GB
            MAXLEN=12288 ;;
  paddle)   MODEL="PaddlePaddle/PaddleOCR-VL-1.6"
            VLLM_ARGS="--trust-remote-code --max-num-batched-tokens 16384 --no-enable-prefix-caching --mm-processor-cache-gb 0"
            CLIENT_ARGS="--fixed-prompt-file fixed_prompts/paddleocr_vl.txt --image-first" ;;
  dots)     MODEL="rednote-hilab/dots.mocr"
            VLLM_ARGS="--trust-remote-code --chat-template-content-format string"
            CLIENT_ARGS="--fixed-prompt-file fixed_prompts/dots_mocr.txt --image-first" ;;
  glm)      MODEL="zai-org/GLM-OCR"
            CLIENT_ARGS="--fixed-prompt-file fixed_prompts/glm_ocr.txt --image-first" ;;
  chandra2) MODEL="datalab-to/chandra-ocr-2"
            CLIENT_ARGS="--fixed-prompt-file fixed_prompts/chandra2.txt --image-first" ;;
  *) echo "unknown MODEL_KEY=${MODEL_KEY}"; exit 2 ;;
esac
