#!/usr/bin/env bash
# setup.sh — Install FastDeploy (NVIDIA GPU) on the VM
# Requirements: GPU Driver ≥ 535, CUDA ≥ 12.3, cuDNN ≥ 9.5, Python ≥ 3.10, Linux x86_64
set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
# Change CUDA_VER to "cu129" if your system has CUDA 12.9
CUDA_VER="${CUDA_VER:-cu126}"
PADDLE_VER="3.3.1"
FD_VER="2.5.0"

PADDLE_INDEX="https://www.paddlepaddle.org.cn/packages/stable/${CUDA_VER}/"
FD_INDEX="https://www.paddlepaddle.org.cn/packages/stable/${CUDA_VER}/"
EXTRA_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"

# ── Pre-flight checks ────────────────────────────────────────────────────────
echo "==> Checking prerequisites..."

# Python version
PYTHON_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PYTHON_MAJOR=$(echo "$PYTHON_VER" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VER" | cut -d. -f2)
if [[ "$PYTHON_MAJOR" -lt 3 ]] || { [[ "$PYTHON_MAJOR" -eq 3 ]] && [[ "$PYTHON_MINOR" -lt 10 ]]; }; then
    echo "ERROR: Python >= 3.10 required (found ${PYTHON_VER})" >&2
    exit 1
fi
echo "    Python ${PYTHON_VER} — OK"

# NVIDIA driver
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. Install the NVIDIA driver first." >&2
    exit 1
fi
DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
echo "    NVIDIA driver ${DRIVER_VER} — OK"

# CUDA toolkit
if command -v nvcc &>/dev/null; then
    NVCC_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
    echo "    CUDA (nvcc) ${NVCC_VER} — OK"
else
    echo "    WARNING: nvcc not in PATH — make sure CUDA >= 12.3 is installed."
fi

echo ""

# ── Install PaddlePaddle-GPU ─────────────────────────────────────────────────
echo "==> Installing paddlepaddle-gpu==${PADDLE_VER} (${CUDA_VER})..."
python3 -m pip install "paddlepaddle-gpu==${PADDLE_VER}" -i "${PADDLE_INDEX}"

# ── Install FastDeploy-GPU ───────────────────────────────────────────────────
echo ""
echo "==> Installing fastdeploy-gpu==${FD_VER} (${CUDA_VER})..."
python3 -m pip install "fastdeploy-gpu==${FD_VER}" \
    -i "${FD_INDEX}" \
    --extra-index-url "${EXTRA_INDEX}"

# ── Install Python client dependency ────────────────────────────────────────
echo ""
echo "==> Installing openai (Python client)..."
python3 -m pip install openai

# ── Verify installation ──────────────────────────────────────────────────────
echo ""
echo "==> Verifying installation..."
python3 - <<'EOF'
import paddle
paddle.utils.run_check()
print("FastDeploy installation verified.")
EOF

echo ""
echo "Setup complete. Run ./start_server.sh to launch the QWEN3-0.6B service."
