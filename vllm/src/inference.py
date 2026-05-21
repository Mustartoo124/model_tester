"""Inference testing - measure latency, throughput, and output quality."""

import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.utils import (
    get_gpu_info,
    get_results_path,
    save_results,
)

console = Console()

# Standard prompts for testing inference
TEST_PROMPTS = [
    "Explain quantum computing in simple terms.",
    "Write a Python function that finds the nth Fibonacci number using dynamic programming.",
    "What are the main differences between TCP and UDP?",
    "Summarize the key principles of object-oriented programming.",
    "Write a haiku about artificial intelligence.",
]


def run_inference_test(
    model_path: str,
    num_prompts: int = 5,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> dict:
    """Run inference test on a model and measure performance.

    Args:
        model_path: Path to model or HuggingFace model ID.
        num_prompts: Number of prompts to test.
        max_tokens: Maximum tokens to generate per prompt.
        temperature: Sampling temperature.

    Returns:
        Dictionary with timing and output results.
    """
    from vllm import LLM, SamplingParams

    gpu_info = get_gpu_info()
    prompts = TEST_PROMPTS[:num_prompts]

    console.print(f"[blue]Loading model:[/blue] {model_path}")
    load_start = time.time()
    llm = LLM(model=model_path, trust_remote_code=True)
    load_time = time.time() - load_start
    console.print(f"[green]Model loaded in {load_time:.2f}s[/green]")

    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Warmup run
    console.print("[dim]Running warmup...[/dim]")
    _ = llm.generate(prompts[:1], sampling_params)

    # Timed inference
    console.print(f"[blue]Running inference on {len(prompts)} prompts...[/blue]")
    infer_start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    infer_time = time.time() - infer_start

    # Collect results
    results_data = []
    total_output_tokens = 0
    for output in outputs:
        generated = output.outputs[0]
        token_count = len(generated.token_ids)
        total_output_tokens += token_count
        results_data.append({
            "prompt": output.prompt,
            "response": generated.text,
            "tokens_generated": token_count,
        })

    # Calculate metrics
    tokens_per_second = total_output_tokens / infer_time if infer_time > 0 else 0
    avg_latency = infer_time / len(prompts)

    results = {
        "model_path": str(model_path),
        "gpu": gpu_info,
        "config": {
            "num_prompts": len(prompts),
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        "metrics": {
            "load_time_seconds": round(load_time, 3),
            "total_inference_time_seconds": round(infer_time, 3),
            "avg_latency_per_prompt_seconds": round(avg_latency, 3),
            "total_output_tokens": total_output_tokens,
            "tokens_per_second": round(tokens_per_second, 2),
        },
        "outputs": results_data,
    }

    # Display summary
    _display_inference_results(results)

    # Save results
    model_id = Path(model_path).name.replace("--", "/")
    results_path = get_results_path(model_id, "inference")
    save_results(results, results_path)
    console.print(f"[dim]Results saved: {results_path}[/dim]")

    # Cleanup
    del llm

    return results


def _display_inference_results(results: dict):
    """Pretty-print inference results."""
    metrics = results["metrics"]

    table = Table(title="Inference Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Model Load Time", f"{metrics['load_time_seconds']:.2f}s")
    table.add_row("Total Inference Time", f"{metrics['total_inference_time_seconds']:.2f}s")
    table.add_row("Avg Latency/Prompt", f"{metrics['avg_latency_per_prompt_seconds']:.3f}s")
    table.add_row("Total Output Tokens", str(metrics["total_output_tokens"]))
    table.add_row("Throughput", f"{metrics['tokens_per_second']:.1f} tok/s")

    console.print(table)

    # Show first output as sample
    if results["outputs"]:
        first = results["outputs"][0]
        console.print(f"\n[bold]Sample Output:[/bold]")
        console.print(f"[dim]Prompt:[/dim] {first['prompt'][:80]}...")
        console.print(f"[dim]Response:[/dim] {first['response'][:200]}...")
