#!/usr/bin/env bash
# test_service.sh — Health check and smoke test for the FastDeploy server
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8180}"
BASE_URL="http://${HOST}:${PORT}"

# ── 1. Health check ───────────────────────────────────────────────────────────
echo "==> Health check: ${BASE_URL}/health"
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" "${BASE_URL}/health")
if [[ "${HTTP_STATUS}" == "200" ]]; then
    echo "    Service is healthy (HTTP ${HTTP_STATUS})"
else
    echo "    ERROR: Health check returned HTTP ${HTTP_STATUS}" >&2
    echo "    Make sure start_server.sh is running before running this script." >&2
    exit 1
fi
echo ""

# ── 2. Streaming chat completion (cURL) ──────────────────────────────────────
echo "==> Sending streaming chat request..."
echo "--------------------------------------------"
curl -s -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "null",
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "Write a short poem about large language models."}
        ],
        "stream": true,
        "max_tokens": 256
    }'
echo ""
echo "--------------------------------------------"
echo ""
echo "Test complete."
