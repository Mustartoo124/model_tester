"""Compare results across multiple models and quantization methods."""

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.utils import RESULTS_DIR

console = Console()


def compare_inference(model_ids: list[str] | None = None):
    """Compare inference results across models."""
    results = _load_results("inference", model_ids)

    if not results:
        console.print("[yellow]No inference results found. Run 'infer' command first.[/yellow]")
        return

    table = Table(title="Inference Comparison")
    table.add_column("Model", style="cyan")
    table.add_column("Load Time", style="yellow")
    table.add_column("Avg Latency", style="green")
    table.add_column("Throughput (tok/s)", style="bold green")
    table.add_column("Total Tokens", style="dim")

    for result in results:
        metrics = result.get("metrics", {})
        model_name = Path(result.get("model_path", "unknown")).name
        table.add_row(
            model_name[:40],
            f"{metrics.get('load_time_seconds', 0):.2f}s",
            f"{metrics.get('avg_latency_per_prompt_seconds', 0):.3f}s",
            f"{metrics.get('tokens_per_second', 0):.1f}",
            str(metrics.get("total_output_tokens", 0)),
        )

    console.print(table)


def compare_evaluations(model_ids: list[str] | None = None):
    """Compare evaluation scores across models."""
    results = _load_results("evaluation", model_ids)

    if not results:
        console.print("[yellow]No evaluation results found. Run 'evaluate' command first.[/yellow]")
        return

    # Collect all tasks across results
    all_tasks = set()
    for result in results:
        all_tasks.update(result.get("tasks", {}).keys())

    table = Table(title="Evaluation Comparison")
    table.add_column("Model", style="cyan")
    for task in sorted(all_tasks):
        table.add_column(task, style="green")

    for result in results:
        model_name = Path(result.get("model_path", "unknown")).name[:30]
        row = [model_name]
        for task in sorted(all_tasks):
            task_data = result.get("tasks", {}).get(task, {})
            scores = task_data.get("scores", {})
            # Get the primary metric (usually acc or exact_match)
            primary_score = None
            for key in ["acc,none", "acc_norm,none", "exact_match,none", "pass@1"]:
                if key in scores:
                    primary_score = scores[key]
                    break
            if primary_score is None:
                # Take first numeric score
                for val in scores.values():
                    if isinstance(val, float):
                        primary_score = val
                        break

            row.append(f"{primary_score:.4f}" if primary_score else "-")

        table.add_row(*row)

    console.print(table)


def _load_results(result_type: str, model_ids: list[str] | None = None) -> list[dict]:
    """Load results files of a specific type."""
    results = []

    if not RESULTS_DIR.exists():
        return results

    for model_dir in RESULTS_DIR.iterdir():
        if not model_dir.is_dir():
            continue

        if model_ids:
            model_id = model_dir.name.replace("--", "/")
            if model_id not in model_ids and model_dir.name not in model_ids:
                continue

        # Find the most recent result file of this type
        result_files = sorted(
            model_dir.glob(f"{result_type}_*.json"),
            reverse=True,
        )

        if result_files:
            try:
                with open(result_files[0]) as f:
                    results.append(json.load(f))
            except (json.JSONDecodeError, IOError):
                continue

    return results
