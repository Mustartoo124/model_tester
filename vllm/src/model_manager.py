"""Model download and management from HuggingFace."""

import os
from pathlib import Path

from huggingface_hub import snapshot_download, HfApi
from rich.console import Console
from rich.table import Table

from src.utils import (
    get_models_config,
    get_model_dir,
    get_gpu_info,
    get_available_memory_gb,
    find_model_in_config,
    MODELS_DIR,
)

console = Console()


def list_available_models():
    """Display all available models from config."""
    config = get_models_config()
    gpu_info = get_gpu_info()

    table = Table(title="Available Models")
    table.add_column("Category", style="cyan")
    table.add_column("Model ID", style="green")
    table.add_column("Name", style="white")
    table.add_column("Size (GB)", style="yellow")
    table.add_column("Fits GPU?", style="bold")

    available_mem = get_available_memory_gb() if gpu_info["available"] else 0

    for category in ["small", "medium"]:
        for model in config.get(category, []):
            fits = "✓" if model["size_gb"] <= available_mem else "✗"
            table.add_row(
                category,
                model["id"],
                model["name"],
                str(model["size_gb"]),
                fits,
            )

    console.print(table)
    if gpu_info["available"]:
        console.print(
            f"\n[dim]GPU: {gpu_info['name']} | "
            f"Available VRAM: {available_mem:.1f} GB | "
            f"Compute Capability: {gpu_info['compute_capability']}[/dim]"
        )


def download_model(model_id: str) -> Path:
    """Download a model from HuggingFace to local storage."""
    model_dir = get_model_dir(model_id)

    # Check if already downloaded
    if (model_dir / "config.json").exists():
        console.print(f"[green]Model already downloaded:[/green] {model_dir}")
        return model_dir

    console.print(f"[blue]Downloading {model_id}...[/blue]")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(model_dir),
        ignore_patterns=["*.gguf", "*.ggml", "consolidated.*"],
    )

    console.print(f"[green]Downloaded to:[/green] {model_dir}")
    return model_dir


def list_local_models() -> list[dict]:
    """List all locally downloaded models."""
    if not MODELS_DIR.exists():
        return []

    local_models = []
    for model_dir in MODELS_DIR.iterdir():
        if model_dir.is_dir() and (model_dir / "config.json").exists():
            model_id = model_dir.name.replace("--", "/")
            size_gb = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / (1024**3)
            local_models.append({
                "id": model_id,
                "path": str(model_dir),
                "size_gb": round(size_gb, 2),
            })

    return local_models


def display_local_models():
    """Display locally stored models."""
    models = list_local_models()

    if not models:
        console.print("[yellow]No local models found. Use 'download' command first.[/yellow]")
        return

    table = Table(title="Local Models")
    table.add_column("Model ID", style="green")
    table.add_column("Path", style="dim")
    table.add_column("Size (GB)", style="yellow")

    for model in models:
        table.add_row(model["id"], model["path"], str(model["size_gb"]))

    console.print(table)


def get_model_path(model_id: str) -> Path:
    """Get local path for a model, downloading if necessary."""
    model_dir = get_model_dir(model_id)
    if not (model_dir / "config.json").exists():
        return download_model(model_id)
    return model_dir
