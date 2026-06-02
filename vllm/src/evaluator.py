"""Model evaluation using lm-evaluation-harness with vLLM backend."""

import subprocess
import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.utils import (
    get_quantization_config,
    get_results_path,
    save_results,
    ensure_dir,
    RESULTS_DIR,
)

console = Console()


BENCHMARK_TASKS = {
    # General reasoning
    "mmlu": {"num_fewshot": 5, "category": "general", "description": "Massive Multitask Language Understanding"},
    "arc_challenge": {"num_fewshot": 25, "category": "general", "description": "AI2 Reasoning Challenge"},
    "hellaswag": {"num_fewshot": 10, "category": "general", "description": "HellaSwag Commonsense"},
    # Code
    "humaneval": {"num_fewshot": 0, "category": "code", "description": "HumanEval Code Generation"},
    "mbpp": {"num_fewshot": 3, "category": "code", "description": "Mostly Basic Python Programming"},
}


def list_benchmarks():
    """Display available benchmarks."""
    table = Table(title="Available Benchmarks")
    table.add_column("Task", style="cyan")
    table.add_column("Category", style="yellow")
    table.add_column("Few-shot", style="green")
    table.add_column("Description", style="white")

    for task, info in BENCHMARK_TASKS.items():
        table.add_row(task, info["category"], str(info["num_fewshot"]), info["description"])

    console.print(table)


def evaluate_model(
    model_path: str,
    tasks: list[str] | None = None,
    limit: int | None = None,
    batch_size: str = "auto",
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    apply_chat_template: bool = False,
) -> dict:
    """Evaluate a model using lm-evaluation-harness with vLLM backend.

    Args:
        model_path: Path to model directory or HuggingFace model ID.
        tasks: List of benchmark tasks. If None, runs all.
        limit: Limit number of examples per task (for quick testing).
        batch_size: Batch size for evaluation.

    Returns:
        Dictionary with evaluation results.
    """
    if tasks is None:
        tasks = list(BENCHMARK_TASKS.keys())

    # Validate tasks
    invalid = [t for t in tasks if t not in BENCHMARK_TASKS]
    if invalid:
        console.print(f"[red]Unknown tasks: {invalid}[/red]")
        console.print(f"[dim]Available: {list(BENCHMARK_TASKS.keys())}[/dim]")
        raise ValueError(f"Unknown tasks: {invalid}")

    console.print(f"[blue]Evaluating model:[/blue] {model_path}")
    console.print(f"[blue]Tasks:[/blue] {', '.join(tasks)}")
    if limit:
        console.print(f"[yellow]Limiting to {limit} examples per task[/yellow]")

    all_results = {}
    total_start = time.time()

    for task in tasks:
        task_info = BENCHMARK_TASKS[task]
        console.print(f"\n[blue]Running {task}...[/blue] ({task_info['description']})")

        task_start = time.time()
        result = _run_lm_eval(
            model_path=model_path,
            task=task,
            num_fewshot=task_info["num_fewshot"],
            limit=limit,
            batch_size=batch_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            apply_chat_template=apply_chat_template,
        )
        task_time = time.time() - task_start

        all_results[task] = {
            "scores": result,
            "time_seconds": round(task_time, 2),
            "category": task_info["category"],
        }

        # Display task result
        if result:
            for metric, value in result.items():
                if isinstance(value, (int, float)):
                    console.print(f"  [green]{metric}: {value:.4f}[/green]")

    total_time = time.time() - total_start

    # Compile final results
    evaluation_results = {
        "model_path": str(model_path),
        "tasks": all_results,
        "total_time_seconds": round(total_time, 2),
        "config": {
            "limit": limit,
            "batch_size": batch_size,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "apply_chat_template": apply_chat_template,
        },
    }

    # Display summary
    _display_evaluation_summary(evaluation_results)

    # Save results
    model_name = Path(model_path).name.replace("--", "/")
    results_path = get_results_path(model_name, "evaluation")
    save_results(evaluation_results, results_path)
    console.print(f"\n[dim]Results saved: {results_path}[/dim]")

    return evaluation_results


def _run_lm_eval(
    model_path: str,
    task: str,
    num_fewshot: int,
    limit: int | None = None,
    batch_size: str = "auto",
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    apply_chat_template: bool = False,
) -> dict:
    """Run lm_eval for a single task using vLLM backend."""
    model_args = [
        f"pretrained={model_path}",
        "trust_remote_code=True",
        "add_bos_token=True",
    ]

    if max_model_len:
        model_args.append(f"max_model_len={max_model_len}")

    if gpu_memory_utilization is not None:
        model_args.append(f"gpu_memory_utilization={gpu_memory_utilization}")

    cmd = [
        "lm_eval",
        "--model", "vllm",
        "--model_args", ",".join(model_args),
        "--tasks", task,
        "--num_fewshot", str(num_fewshot),
        "--batch_size", batch_size,
        "--output_path", str(RESULTS_DIR / "lm_eval_tmp"),
    ]

    if apply_chat_template:
        cmd.append("--apply_chat_template")

    if limit:
        cmd.extend(["--limit", str(limit)])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout per task
        )

        if result.returncode != 0:
            console.print(f"[red]lm_eval failed for {task}:[/red]")
            console.print(f"[dim]{result.stderr[:500]}[/dim]")
            return {"error": result.stderr[:200]}

        # Parse output - lm_eval prints results to stdout
        return _parse_lm_eval_output(result.stdout, task)

    except subprocess.TimeoutExpired:
        console.print(f"[red]Timeout for task {task}[/red]")
        return {"error": "timeout"}
    except FileNotFoundError:
        console.print("[red]lm_eval not found. Install with: pip install lm-eval[/red]")
        return {"error": "lm_eval not installed"}


def _parse_lm_eval_output(stdout: str, task: str) -> dict:
    """Parse lm_eval stdout output to extract metrics."""
    scores = {}
    for line in stdout.split("\n"):
        # lm_eval outputs results in table format
        if task in line.lower() or "acc" in line.lower():
            parts = line.split("|")
            if len(parts) >= 7:
                try:
                    metric_name = parts[3].strip() if len(parts) > 3 else ""
                    value_str = parts[5].strip() if len(parts) > 5 else ""
                    if value_str:
                        scores[metric_name] = float(value_str)
                except (ValueError, IndexError):
                    continue

    # Also try to load from JSON output
    json_output_dir = RESULTS_DIR / "lm_eval_tmp"
    if json_output_dir.exists():
        for json_file in json_output_dir.rglob("results*.json"):
            try:
                with open(json_file) as f:
                    data = json.load(f)
                if "results" in data and task in data["results"]:
                    task_results = data["results"][task]
                    for key, val in task_results.items():
                        if isinstance(val, (int, float)) and not key.startswith("_"):
                            scores[key] = val
                # Clean up temp file
                json_file.unlink()
            except (json.JSONDecodeError, KeyError):
                continue

    return scores


def _display_evaluation_summary(results: dict):
    """Display evaluation results summary."""
    table = Table(title="Evaluation Summary")
    table.add_column("Task", style="cyan")
    table.add_column("Category", style="yellow")
    table.add_column("Scores", style="green")
    table.add_column("Time", style="dim")

    for task, data in results["tasks"].items():
        scores = data["scores"]
        if "error" in scores:
            score_str = f"[red]Error: {scores['error'][:30]}[/red]"
        else:
            score_parts = []
            for metric, value in scores.items():
                if isinstance(value, float):
                    score_parts.append(f"{metric}: {value:.4f}")
            score_str = " | ".join(score_parts[:3]) if score_parts else "No scores"

        table.add_row(task, data["category"], score_str, f"{data['time_seconds']:.1f}s")

    console.print(table)
    console.print(f"\n[dim]Total evaluation time: {results['total_time_seconds']:.1f}s[/dim]")
