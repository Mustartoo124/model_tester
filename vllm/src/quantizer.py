"""Quantization module - compress models using llm-compressor."""

import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.utils import (
    get_quantization_config,
    get_gpu_info,
    get_quantized_model_dir,
    get_results_path,
    save_results,
    find_model_in_config,
)

console = Console()


def check_quantization_compatibility(model_id: str, method: str) -> dict:
    """Check if a model can be quantized with a given method.

    Returns:
        Dict with 'compatible' bool and 'reason' string.
    """
    config = get_quantization_config()
    gpu_info = get_gpu_info()

    if method not in config["methods"]:
        return {
            "compatible": False,
            "reason": f"Unknown method '{method}'. Available: {list(config['methods'].keys())}",
        }

    method_config = config["methods"][method]

    # Check GPU compute capability
    if gpu_info["available"]:
        cc = gpu_info["compute_capability_numeric"]
        required_cc = method_config["min_compute_capability"]
        if cc < required_cc:
            return {
                "compatible": False,
                "reason": (
                    f"GPU compute capability {gpu_info['compute_capability']} "
                    f"< required {required_cc} for {method}"
                ),
            }
    else:
        return {"compatible": False, "reason": "No GPU available"}

    # Check architecture support
    model_info = find_model_in_config(model_id)
    if model_info:
        arch = model_info.get("architecture", "")
        if arch and arch not in method_config["supported_architectures"]:
            return {
                "compatible": False,
                "reason": f"Architecture '{arch}' not supported for {method}",
            }

    return {"compatible": True, "reason": "All checks passed"}


def list_quantization_methods(model_id: str | None = None):
    """Display available quantization methods and compatibility."""
    config = get_quantization_config()
    gpu_info = get_gpu_info()

    table = Table(title="Quantization Methods")
    table.add_column("Method", style="cyan")
    table.add_column("Description", style="white")
    table.add_column("Needs Data?", style="yellow")
    table.add_column("Memory Savings", style="green")
    if model_id:
        table.add_column("Compatible?", style="bold")

    for method_key, method_cfg in config["methods"].items():
        row = [
            method_key,
            method_cfg["description"][:60],
            "Yes" if method_cfg["requires_calibration"] else "No",
            method_cfg["memory_reduction"],
        ]
        if model_id:
            compat = check_quantization_compatibility(model_id, method_key)
            row.append("✓" if compat["compatible"] else f"✗ ({compat['reason'][:30]})")

        table.add_row(*row)

    console.print(table)

    if gpu_info["available"]:
        console.print(
            f"\n[dim]GPU: {gpu_info['name']} | "
            f"Compute Capability: {gpu_info['compute_capability']}[/dim]"
        )


def quantize_model(
    model_path: str,
    model_id: str,
    method: str,
    output_dir: str | None = None,
    num_calibration_samples: int | None = None,
    max_seq_length: int | None = None,
) -> Path:
    """Quantize a model with the specified method.

    Args:
        model_path: Local path to the model.
        model_id: HuggingFace model ID (for naming).
        method: Quantization method key.
        output_dir: Override output directory.
        num_calibration_samples: Override calibration samples count.
        max_seq_length: Override max sequence length.

    Returns:
        Path to the quantized model.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llmcompressor import oneshot

    config = get_quantization_config()
    method_config = config["methods"][method]

    # Check compatibility first
    compat = check_quantization_compatibility(model_id, method)
    if not compat["compatible"]:
        console.print(f"[red]Error: {compat['reason']}[/red]")
        raise RuntimeError(compat["reason"])

    # Determine output directory
    if output_dir:
        save_dir = Path(output_dir)
    else:
        save_dir = get_quantized_model_dir(model_id, method)

    console.print(f"[blue]Quantizing {model_id} with {method}...[/blue]")
    console.print(f"[dim]Method: {method_config['name']}[/dim]")
    console.print(f"[dim]Output: {save_dir}[/dim]")

    # Load model
    console.print("[blue]Loading model...[/blue]")
    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    load_time = time.time() - load_start
    console.print(f"[green]Model loaded in {load_time:.1f}s[/green]")

    # Build recipe based on method
    recipe = _build_recipe(method, method_config)

    # Build oneshot kwargs
    oneshot_kwargs = {
        "model": model,
        "recipe": recipe,
        "output_dir": str(save_dir),
    }

    # Add calibration data if needed
    if method_config["requires_calibration"]:
        cal_config = config["calibration"]
        oneshot_kwargs["dataset"] = cal_config["dataset"]
        oneshot_kwargs["num_calibration_samples"] = (
            num_calibration_samples or method_config.get("calibration_samples", cal_config["num_samples"])
        )
        oneshot_kwargs["max_seq_length"] = max_seq_length or cal_config["max_seq_length"]

    # Run quantization
    console.print("[blue]Running quantization (this may take a while)...[/blue]")
    quant_start = time.time()
    oneshot(**oneshot_kwargs)
    quant_time = time.time() - quant_start

    # Save tokenizer
    tokenizer.save_pretrained(str(save_dir))

    console.print(f"[green]Quantization complete in {quant_time:.1f}s[/green]")
    console.print(f"[green]Saved to: {save_dir}[/green]")

    # Save metadata
    results = {
        "model_id": model_id,
        "method": method,
        "method_name": method_config["name"],
        "output_dir": str(save_dir),
        "load_time_seconds": round(load_time, 2),
        "quantization_time_seconds": round(quant_time, 2),
        "config": {
            "calibration_samples": oneshot_kwargs.get("num_calibration_samples"),
            "max_seq_length": oneshot_kwargs.get("max_seq_length"),
        },
    }
    results_path = get_results_path(model_id, f"quantize_{method}")
    save_results(results, results_path)

    return save_dir


def _build_recipe(method: str, method_config: dict):
    """Build the quantization recipe for llm-compressor."""
    algorithm = method_config["algorithm"]
    scheme = method_config["scheme"]

    if algorithm == "QuantizationModifier":
        from llmcompressor.modifiers.quantization import QuantizationModifier
        return QuantizationModifier(
            targets="Linear",
            scheme=scheme,
            ignore=["lm_head"],
        )
    elif algorithm == "GPTQModifier":
        from llmcompressor.modifiers.gptq import GPTQModifier
        return GPTQModifier(
            targets="Linear",
            scheme=scheme,
            ignore=["lm_head"],
        )
    elif algorithm == "AWQModifier":
        from llmcompressor.modifiers.transform.awq import AWQModifier
        from llmcompressor.modifiers.quantization import QuantizationModifier
        return [
            AWQModifier(targets="Linear", ignore=["lm_head"]),
            QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"]),
        ]
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
