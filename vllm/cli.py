#!/usr/bin/env python3
"""CLI entry point for the vLLM Model Tester project.

Usage:
    python cli.py models list          - List available models from registry
    python cli.py models local         - List locally downloaded models
    python cli.py download <model_id>  - Download a model from HuggingFace

    python cli.py infer <model_path>   - Run inference test
    python cli.py quantize <model_id> <method>  - Quantize a model
    python cli.py quantize --list-methods       - List quantization methods

    python cli.py evaluate <model_path> [--tasks ...] [--limit N]
    python cli.py evaluate --list-benchmarks

    python cli.py deploy <model_path> [--port 8000]
    python cli.py deploy --test [--port 8000]
    python cli.py deploy --example

    python cli.py compare inference    - Compare inference results
    python cli.py compare evaluation   - Compare evaluation scores
"""

import sys
from pathlib import Path

import click
from rich.console import Console

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

console = Console()


@click.group()
def cli():
    """vLLM Model Tester - Download, quantize, evaluate, and deploy LLM models."""
    pass


# =============================================================================
# Models commands
# =============================================================================
@cli.group()
def models():
    """Manage models (list, download, check local)."""
    pass


@models.command("list")
def models_list():
    """List all available models from the registry."""
    from src.model_manager import list_available_models
    list_available_models()


@models.command("local")
def models_local():
    """Show locally downloaded models."""
    from src.model_manager import display_local_models
    display_local_models()


# =============================================================================
# Download command
# =============================================================================
@cli.command()
@click.argument("model_id")
def download(model_id: str):
    """Download a model from HuggingFace.

    MODEL_ID: HuggingFace model identifier (e.g., 'Qwen/Qwen2.5-7B-Instruct')
    """
    from src.model_manager import download_model
    download_model(model_id)


# =============================================================================
# Inference command
# =============================================================================
@cli.command()
@click.argument("model_path")
@click.option("--num-prompts", "-n", default=5, help="Number of test prompts")
@click.option("--max-tokens", "-t", default=256, help="Max tokens to generate")
@click.option("--temperature", default=0.7, help="Sampling temperature")
def infer(model_path: str, num_prompts: int, max_tokens: int, temperature: float):
    """Run inference benchmark on a model.

    MODEL_PATH: Local model path or HuggingFace model ID.
    """
    from src.inference import run_inference_test
    run_inference_test(
        model_path=model_path,
        num_prompts=num_prompts,
        max_tokens=max_tokens,
        temperature=temperature,
    )


# =============================================================================
# Quantize command
# =============================================================================
@cli.command()
@click.argument("model_id", required=False)
@click.argument("method", required=False)
@click.option("--list-methods", is_flag=True, help="List available quantization methods")
@click.option("--check", is_flag=True, help="Check compatibility without quantizing")
@click.option("--output-dir", "-o", help="Override output directory")
@click.option("--calibration-samples", type=int, help="Number of calibration samples")
@click.option("--max-seq-length", type=int, help="Max sequence length for calibration")
def quantize(
    model_id: str | None,
    method: str | None,
    list_methods: bool,
    check: bool,
    output_dir: str | None,
    calibration_samples: int | None,
    max_seq_length: int | None,
):
    """Quantize a model with a specified method.

    MODEL_ID: HuggingFace model ID (e.g., 'Qwen/Qwen2.5-7B-Instruct')
    METHOD: Quantization method (FP8_DYNAMIC, W8A8_INT8, W4A16_GPTQ, W4A16_AWQ)
    """
    from src.quantizer import list_quantization_methods, check_quantization_compatibility, quantize_model
    from src.model_manager import get_model_path

    if list_methods:
        list_quantization_methods(model_id)
        return

    if not model_id:
        console.print("[red]Error: MODEL_ID is required[/red]")
        console.print("[dim]Use --list-methods to see available methods[/dim]")
        return

    if not method:
        console.print("[red]Error: METHOD is required[/red]")
        list_quantization_methods(model_id)
        return

    if check:
        compat = check_quantization_compatibility(model_id, method)
        if compat["compatible"]:
            console.print(f"[green]✓ {model_id} is compatible with {method}[/green]")
        else:
            console.print(f"[red]✗ {compat['reason']}[/red]")
        return

    # Download model if not local
    model_path = get_model_path(model_id)

    quantize_model(
        model_path=str(model_path),
        model_id=model_id,
        method=method,
        output_dir=output_dir,
        num_calibration_samples=calibration_samples,
        max_seq_length=max_seq_length,
    )


# =============================================================================
# Evaluate command
# =============================================================================
@cli.command()
@click.argument("model_path", required=False)
@click.option("--tasks", "-t", multiple=True, help="Benchmark tasks to run")
@click.option("--limit", "-l", type=int, help="Limit examples per task (quick test)")
@click.option("--batch-size", default="auto", help="Batch size for evaluation")
@click.option("--max-model-len", type=int, help="Max context length for vLLM backend")
@click.option("--gpu-memory-utilization", type=float, help="GPU memory fraction for vLLM backend")
@click.option("--apply-chat-template", is_flag=True, help="Apply chat template for instruct/chat models")
@click.option("--list-benchmarks", is_flag=True, help="List available benchmarks")
def evaluate(
    model_path: str | None,
    tasks: tuple,
    limit: int | None,
    batch_size: str,
    max_model_len: int | None,
    gpu_memory_utilization: float | None,
    apply_chat_template: bool,
    list_benchmarks: bool,
):
    """Evaluate a model on standard benchmarks.

    MODEL_PATH: Local model path or HuggingFace model ID.
    """
    from src.evaluator import evaluate_model, list_benchmarks as show_benchmarks

    if list_benchmarks:
        show_benchmarks()
        return

    if not model_path:
        console.print("[red]Error: MODEL_PATH is required[/red]")
        console.print("[dim]Use --list-benchmarks to see available benchmarks[/dim]")
        return

    task_list = list(tasks) if tasks else None
    evaluate_model(
        model_path=model_path,
        tasks=task_list,
        limit=limit,
        batch_size=batch_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        apply_chat_template=apply_chat_template,
    )


# =============================================================================
# Deploy command
# =============================================================================
@cli.command()
@click.argument("model_path", required=False)
@click.option("--host", default="0.0.0.0", help="Host to bind")
@click.option("--port", "-p", default=8000, type=int, help="Port to listen on")
@click.option("--max-model-len", type=int, help="Max context length")
@click.option("--gpu-memory-utilization", default=0.9, type=float, help="GPU memory fraction")
@click.option("--test", is_flag=True, help="Test if server is running")
@click.option("--example", is_flag=True, help="Print client usage examples")
def deploy(
    model_path: str | None,
    host: str,
    port: int,
    max_model_len: int | None,
    gpu_memory_utilization: float,
    test: bool,
    example: bool,
):
    """Deploy a model as an OpenAI-compatible API server.

    MODEL_PATH: Local model path or HuggingFace model ID.
    """
    from src.deployer import deploy_model, test_server, print_client_example

    if test:
        test_server(host="localhost", port=port)
        return

    if example:
        print_client_example(host="localhost", port=port)
        return

    if not model_path:
        console.print("[red]Error: MODEL_PATH is required[/red]")
        console.print("[dim]Use --test to check if a server is already running[/dim]")
        return

    deploy_model(
        model_path=model_path,
        host=host,
        port=port,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )


# =============================================================================
# Compare command
# =============================================================================
@cli.group()
def compare():
    """Compare results across models."""
    pass


@compare.command("inference")
@click.argument("model_ids", nargs=-1)
def compare_inference_cmd(model_ids: tuple):
    """Compare inference performance across models."""
    from src.compare import compare_inference
    compare_inference(list(model_ids) if model_ids else None)


@compare.command("evaluation")
@click.argument("model_ids", nargs=-1)
def compare_evaluation_cmd(model_ids: tuple):
    """Compare evaluation scores across models."""
    from src.compare import compare_evaluations
    compare_evaluations(list(model_ids) if model_ids else None)


# =============================================================================
# Info command
# =============================================================================
@cli.command()
def info():
    """Display system information (GPU, disk, memory)."""
    from src.utils import get_gpu_info, get_available_memory_gb, MODELS_DIR, RESULTS_DIR

    import psutil

    gpu_info = get_gpu_info()

    console.print("[bold]System Information[/bold]\n")

    # GPU
    if gpu_info["available"]:
        console.print(f"  GPU: {gpu_info['name']}")
        console.print(f"  VRAM: {gpu_info['total_memory_gb']} GB (Available: {get_available_memory_gb()} GB)")
        console.print(f"  Compute Capability: {gpu_info['compute_capability']}")
        fp8_support = "✓ Yes" if gpu_info["compute_capability_numeric"] >= 8.9 else "✗ No"
        console.print(f"  FP8 Support: {fp8_support}")
    else:
        console.print("  [red]No GPU available[/red]")

    # System memory
    mem = psutil.virtual_memory()
    console.print(f"\n  RAM: {mem.total / (1024**3):.1f} GB (Available: {mem.available / (1024**3):.1f} GB)")

    # Disk
    disk = psutil.disk_usage("/")
    console.print(f"  Disk: {disk.total / (1024**3):.1f} GB (Free: {disk.free / (1024**3):.1f} GB)")

    # Project paths
    console.print(f"\n  Models directory: {MODELS_DIR}")
    console.print(f"  Results directory: {RESULTS_DIR}")

    if MODELS_DIR.exists():
        model_count = sum(1 for d in MODELS_DIR.iterdir() if d.is_dir())
        console.print(f"  Local models: {model_count}")


if __name__ == "__main__":
    cli()
