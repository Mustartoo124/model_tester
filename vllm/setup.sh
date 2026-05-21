#!/bin/bash
# Setup script for vLLM Model Tester
# Tested on Ubuntu 22.04+ with NVIDIA RTX 4000+ GPU

set -e

echo "============================================"
echo "  vLLM Model Tester - Setup"
echo "============================================"

# Check for NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "[ERROR] nvidia-smi not found. Please install NVIDIA drivers."
    exit 1
fi

echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
REQUIRED_VERSION="3.10"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "[ERROR] Python 3.10+ required. Found: $PYTHON_VERSION"
    exit 1
fi

echo "Python version: $PYTHON_VERSION ✓"

# Create virtual environment
VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip

# Install uv for faster package management (optional but recommended)
if ! command -v uv &> /dev/null; then
    echo "Installing uv package manager..."
    pip install uv
fi

# Install dependencies
echo ""
echo "Installing dependencies..."
uv pip install -r requirements.txt --torch-backend=auto 2>/dev/null || pip install -r requirements.txt

# Create necessary directories
mkdir -p models results

echo ""
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "Activate environment:  source .venv/bin/activate"
echo ""
echo "Quick start:"
echo "  python cli.py info                           # Check system info"
echo "  python cli.py models list                    # List available models"
echo "  python cli.py download Qwen/Qwen2.5-1.5B-Instruct  # Download a model"
echo "  python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct  # Test inference"
echo "  python cli.py quantize --list-methods        # See quantization options"
echo ""
