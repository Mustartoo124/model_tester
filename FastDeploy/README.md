# model_tester

Scripts for serving **QWEN3-0.6B** locally via [FastDeploy](https://github.com/PaddlePaddle/FastDeploy) (PaddlePaddle) with an OpenAI-compatible API.

## Requirements

| Component    | Minimum |
|--------------|---------|
| GPU Driver   | ≥ 535   |
| CUDA         | ≥ 12.3  |
| cuDNN        | ≥ 9.5   |
| Python       | ≥ 3.10  |
| OS           | Linux x86_64 |

## File overview

| File | Purpose |
|------|---------|
| `setup.sh` | Install PaddlePaddle-GPU and FastDeploy-GPU via pip |
| `start_server.sh` | Launch the QWEN3-0.6B OpenAI-compatible API server |
| `test_service.sh` | Health check + streaming curl smoke test |
| `client.py` | Interactive multi-turn Python client (OpenAI SDK) |

## Quick start

### 1. Install FastDeploy

```bash
chmod +x setup.sh start_server.sh test_service.sh
./setup.sh
```

By default, the CUDA 12.6 wheels are used. For CUDA 12.9:

```bash
CUDA_VER=cu129 ./setup.sh
```

### 2. Start the server

```bash
./start_server.sh
```

The server will automatically download `Qwen/Qwen3-0.6B` on first run.
Wait for this output before sending requests:

```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8180 (Press CTRL+C to quit)
```

Override defaults with environment variables:

```bash
MODEL=Qwen/Qwen3-0.6B PORT=8180 MAX_NUM_SEQS=16 ./start_server.sh
```

### 3. Test the service

In a second terminal:

```bash
./test_service.sh
```

### 4. Use the Python client

```bash
# Interactive multi-turn chat
python3 client.py

# Single one-shot query
python3 client.py "Explain transformers in one paragraph."
```

Override the server address if needed:

```bash
LLM_HOST=192.168.1.100 LLM_PORT=8180 python3 client.py
```

## API endpoints

| Endpoint | Description |
|----------|-------------|
| `GET  /health` | Service health check |
| `POST /v1/chat/completions` | Chat completions (OpenAI-compatible) |
| `POST /v1/completions` | Text completions |
| `GET  /metrics` (port 8181) | Prometheus metrics |

## Docker alternative

For an isolated environment, FastDeploy provides pre-built Docker images (supports SM 80/86/89/90 GPUs: A800, H800, L20, L40, RTX 4090):

```bash
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/fastdeploy-cuda-12.6:2.5.0

docker run --gpus all -it --rm \
  -p 8180:8180 -p 8181:8181 -p 8182:8182 \
  ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/fastdeploy-cuda-12.6:2.5.0 \
  bash -c "ENABLE_V1_KVCACHE_SCHEDULER=1 python -m fastdeploy.entrypoints.openai.api_server \
    --model Qwen/Qwen3-0.6B --port 8180 --metrics-port 8181 \
    --engine-worker-queue-port 8182 --max-model-len 32768 --max-num-seqs 32"
```
