# vLLM Model Tester Setup Guide

This guide captures the fixes we needed so you can repeat the setup on a new VM.

## Quick setup

```bash
cd /root/github/model_tester/vllm
./setup.sh
source .venv/bin/activate
python cli.py info
python cli.py models list
```

## Download and run inference

```bash
python cli.py download Qwen/Qwen2.5-1.5B-Instruct
python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct
```

If you see an error about FlashInfer or nvcc, run inference with:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct
```

## Common issues and fixes

### nvidia-smi fails or shows driver/library mismatch

- Reboot the VM.
- If it still fails, reinstall the driver package and reboot:

```bash
sudo apt-get install --reinstall nvidia-driver-580
sudo reboot
```

### Missing libcudart.so.12

Option A (system-wide):

```bash
sudo apt-get update
sudo apt-get install -y cuda-runtime-12-4
```

Option B (inside the venv):

```bash
source .venv/bin/activate
pip install nvidia-cuda-runtime-cu12
```

### Model architecture not supported (Qwen2)

Ensure vLLM is new enough:

```bash
source .venv/bin/activate
pip install -U vllm==0.22.0
```

### FlashInfer error: nvcc not found

Either disable FlashInfer sampling:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct
```

Or install the CUDA toolkit (provides nvcc):

```bash
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-4
```

### apt is locked by unattended-upgrades

If you see a lock error, wait for the process to finish and rerun the command:

```bash
ps -ef | grep unattended-upgrade
```


VLLM_USE_FLASHINFER_SAMPLER=0 python cli.py evaluate ./models/Qwen--Qwen2.5-1.5B-Instruct --tasks mmlu --limit 100 --batch-size 1 --max-model-len 4096 --gpu-memory-utilization 0.7 --apply-chat-template