#!/usr/bin/env bash
# start_server.sh — Launch the FastDeploy QWEN3-0.6B OpenAI-compatible API server
set -euo pipefail

# ── Configuration (override via environment variables) ────────────────────────
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
PORT="${PORT:-8180}"
METRICS_PORT="${METRICS_PORT:-8181}"
WORKER_QUEUE_PORT="${WORKER_QUEUE_PORT:-8182}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"

# ── Enable V1 KV cache scheduler (required for QWEN3) ────────────────────────
export ENABLE_V1_KVCACHE_SCHEDULER=1

echo "======================================================"
echo " FastDeploy — QWEN3-0.6B LLM Server"
echo "======================================================"
echo "  Model            : ${MODEL}"
echo "  Chat endpoint    : http://0.0.0.0:${PORT}/v1/chat/completions"
echo "  Metrics endpoint : http://0.0.0.0:${METRICS_PORT}/metrics"
echo "  Max context len  : ${MAX_MODEL_LEN} tokens"
echo "  Max concurrency  : ${MAX_NUM_SEQS} sequences"
echo "======================================================"
echo ""
echo "Model will be downloaded automatically if not present locally."
echo "Press CTRL+C to stop the server."
echo ""

python3 -m fastdeploy.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port "${PORT}" \
    --metrics-port "${METRICS_PORT}" \
    --engine-worker-queue-port "${WORKER_QUEUE_PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}"
