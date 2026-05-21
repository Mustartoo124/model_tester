# vLLM Model Tester

A CLI tool to **download**, **quantize**, **evaluate**, and **deploy** LLM models using vLLM and LLM Compressor. Designed for RTX 4000+ GPUs.

## Features

| Feature | Description |
|---------|-------------|
| **Download** | Pull models from HuggingFace (public, no auth needed) |
| **Inference Test** | Measure load time, latency, throughput (tok/s) |
| **Quantization** | FP8, INT8, GPTQ W4, AWQ W4 — with compatibility checks |
| **Evaluation** | MMLU, ARC, HellaSwag, HumanEval, MBPP via lm-evaluation-harness |
| **Deploy** | OpenAI-compatible API server via vLLM |
| **Compare** | Side-by-side comparison of results across models |

## Quick Start

```bash
# 1. Setup environment
./setup.sh
source .venv/bin/activate

# 2. Check system
python cli.py info

# 3. Download a model
python cli.py download Qwen/Qwen2.5-1.5B-Instruct

# 4. Run inference test
python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct

# 5. Quantize
python cli.py quantize Qwen/Qwen2.5-1.5B-Instruct FP8_DYNAMIC

# 6. Test quantized model
python cli.py infer ./models/Qwen--Qwen2.5-1.5B-Instruct-FP8_DYNAMIC

# 7. Evaluate
python cli.py evaluate ./models/Qwen--Qwen2.5-1.5B-Instruct --tasks mmlu --limit 100

# 8. Deploy as server
python cli.py deploy ./models/Qwen--Qwen2.5-7B-Instruct-FP8_DYNAMIC --port 8000
```

## CLI Reference

### Model Management

```bash
python cli.py models list              # Show available models from registry
python cli.py models local             # Show downloaded models
python cli.py download <model_id>      # Download from HuggingFace
```

### Inference Testing

```bash
python cli.py infer <model_path> [OPTIONS]

Options:
  -n, --num-prompts INTEGER    Number of test prompts (default: 5)
  -t, --max-tokens INTEGER     Max tokens to generate (default: 256)
  --temperature FLOAT          Sampling temperature (default: 0.7)
```

### Quantization

```bash
python cli.py quantize --list-methods                    # List methods
python cli.py quantize <model_id> <method>               # Quantize
python cli.py quantize <model_id> <method> --check       # Check compatibility

Methods:
  FP8_DYNAMIC  - FP8 dynamic (no calibration needed, RTX 4000+)
  W8A8_INT8    - INT8 weight+activation (needs calibration)
  W4A16_GPTQ   - 4-bit GPTQ (needs calibration, best compression)
  W4A16_AWQ    - 4-bit AWQ (needs calibration)

Options:
  --check                      Only check compatibility
  -o, --output-dir TEXT        Override output directory
  --calibration-samples INT    Number of calibration samples
  --max-seq-length INT         Max sequence length for calibration
```

### Evaluation

```bash
python cli.py evaluate <model_path> [OPTIONS]
python cli.py evaluate --list-benchmarks

Options:
  -t, --tasks TEXT             Benchmark tasks (repeatable)
  -l, --limit INTEGER          Limit examples per task (for quick testing)
  --batch-size TEXT            Batch size (default: auto)

Benchmarks:
  General:  mmlu, arc_challenge, hellaswag
  Code:     humaneval, mbpp
```

### Deployment

```bash
python cli.py deploy <model_path> [OPTIONS]   # Start server
python cli.py deploy --test --port 8000       # Test running server
python cli.py deploy --example                # Show client code

Options:
  --host TEXT                  Host to bind (default: 0.0.0.0)
  -p, --port INTEGER           Port (default: 8000)
  --max-model-len INTEGER      Max context length
  --gpu-memory-utilization FLOAT  GPU memory fraction (default: 0.9)
```

### Comparison

```bash
python cli.py compare inference [MODEL_IDS...]    # Compare speed
python cli.py compare evaluation [MODEL_IDS...]   # Compare accuracy
```

### System Info

```bash
python cli.py info    # GPU, RAM, disk, FP8 support
```

## Workflow Example

Full workflow for evaluating and deploying a quantized model:

```bash
# Download original and quantize
python cli.py download Qwen/Qwen2.5-7B-Instruct
python cli.py quantize Qwen/Qwen2.5-7B-Instruct FP8_DYNAMIC
python cli.py quantize Qwen/Qwen2.5-7B-Instruct W4A16_GPTQ

# Compare inference speed (original vs quantized)
python cli.py infer ./models/Qwen--Qwen2.5-7B-Instruct
python cli.py infer ./models/Qwen--Qwen2.5-7B-Instruct-FP8_DYNAMIC
python cli.py infer ./models/Qwen--Qwen2.5-7B-Instruct-W4A16_GPTQ
python cli.py compare inference

# Evaluate accuracy
python cli.py evaluate ./models/Qwen--Qwen2.5-7B-Instruct --tasks mmlu arc_challenge --limit 250
python cli.py evaluate ./models/Qwen--Qwen2.5-7B-Instruct-FP8_DYNAMIC --tasks mmlu arc_challenge --limit 250
python cli.py compare evaluation

# Deploy the best model
python cli.py deploy ./models/Qwen--Qwen2.5-7B-Instruct-FP8_DYNAMIC --port 8000
```

## Project Structure

```
vllm/
├── cli.py                  # Main CLI entry point
├── setup.sh                # Environment setup
├── requirements.txt        # Python dependencies
├── config/
│   ├── models.yaml         # Available models registry
│   └── quantization.yaml   # Quantization methods & benchmarks
├── src/
│   ├── model_manager.py    # Download & manage models
│   ├── inference.py        # Inference benchmarking
│   ├── quantizer.py        # Quantization with llm-compressor
│   ├── evaluator.py        # Benchmark evaluation (lm-eval)
│   ├── deployer.py         # vLLM server deployment
│   ├── compare.py          # Results comparison
│   └── utils.py            # Shared utilities
├── models/                 # Downloaded & quantized models (gitignored)
└── results/                # Test & evaluation results (JSON)
```

## Hardware Requirements

- **GPU**: NVIDIA RTX 4000+ (Ada Lovelace or newer recommended)
- **VRAM**: 16GB+ for medium models (7B), 8GB+ for small models (1B-3B)
- **RAM**: 32GB+ recommended for quantization
- **Disk**: 50GB+ free for model storage
- **OS**: Linux (Ubuntu 22.04+)
- **Python**: 3.10+

## Notes

- **FP8 quantization** requires compute capability >= 8.9 (RTX 4000+, H100, etc.)
- **INT8/INT4** works on any modern NVIDIA GPU (compute >= 7.0)
- Quantized models are saved locally and can be served directly by vLLM
- All results are stored as JSON in `results/` for later comparison
- The vLLM server provides an OpenAI-compatible API (works with any OpenAI client)
