"""Utility functions for the model tester project."""

import os
import json
import time
from pathlib import Path
from datetime import datetime

import yaml
import torch


PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def load_yaml(filename: str) -> dict:
    """Load a YAML config file from the config directory."""
    filepath = CONFIG_DIR / filename
    with open(filepath, "r") as f:
        return yaml.safe_load(f)


def get_models_config() -> dict:
    """Load the models configuration."""
    return load_yaml("models.yaml")


def get_quantization_config() -> dict:
    """Load the quantization configuration."""
    return load_yaml("quantization.yaml")


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_dir(model_id: str) -> Path:
    """Get the local storage path for a model."""
    safe_name = model_id.replace("/", "--")
    return ensure_dir(MODELS_DIR / safe_name)


def get_quantized_model_dir(model_id: str, method: str) -> Path:
    """Get the local storage path for a quantized model."""
    safe_name = model_id.replace("/", "--")
    return ensure_dir(MODELS_DIR / f"{safe_name}-{method}")


def get_results_path(model_id: str, result_type: str) -> Path:
    """Get path to save results for a model."""
    safe_name = model_id.replace("/", "--")
    results_dir = ensure_dir(RESULTS_DIR / safe_name)
    return results_dir / f"{result_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"


def save_results(results: dict, filepath: Path):
    """Save results to a JSON file."""
    ensure_dir(filepath.parent)
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)


def get_gpu_info() -> dict:
    """Get GPU information."""
    if not torch.cuda.is_available():
        return {"available": False}

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)

    total_bytes = getattr(props, "total_memory", None)
    if total_bytes is None:
        total_bytes = getattr(props, "total_mem", 0)

    return {
        "available": True,
        "name": props.name,
        "total_memory_gb": round(total_bytes / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "compute_capability_numeric": props.major + props.minor / 10,
    }


def get_available_memory_gb() -> float:
    """Get available GPU memory in GB."""
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return round(free / (1024**3), 2)


def format_duration(seconds: float) -> str:
    """Format seconds to human readable string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def find_model_in_config(model_id: str) -> dict | None:
    """Find a model entry in config by its HuggingFace ID or name."""
    config = get_models_config()
    for category in ["small", "medium"]:
        for model in config.get(category, []):
            if model["id"] == model_id or model["name"] == model_id:
                return model
    return None
