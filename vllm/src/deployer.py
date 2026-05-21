"""Deploy models using vLLM as an OpenAI-compatible server."""

import subprocess
import signal
import time
import sys
from pathlib import Path

import requests
from rich.console import Console
from rich.table import Table

from src.utils import get_gpu_info

console = Console()


def deploy_model(
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.9,
):
    """Deploy a model using vLLM serve for OpenAI-compatible API.

    Args:
        model_path: Path to model directory or HuggingFace model ID.
        host: Host address to bind.
        port: Port to listen on.
        max_model_len: Max context length (auto-detected if None).
        gpu_memory_utilization: Fraction of GPU memory to use.
    """
    gpu_info = get_gpu_info()

    console.print(f"[blue]Deploying model:[/blue] {model_path}")
    console.print(f"[blue]Server:[/blue] http://{host}:{port}")
    if gpu_info["available"]:
        console.print(f"[dim]GPU: {gpu_info['name']} | GPU Memory Usage: {gpu_memory_utilization*100:.0f}%[/dim]")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path),
        "--host", host,
        "--port", str(port),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--trust-remote-code",
    ]

    if max_model_len:
        cmd.extend(["--max-model-len", str(max_model_len)])

    console.print(f"\n[green]Starting vLLM server...[/green]")
    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]")
    console.print(f"\n[yellow]Press Ctrl+C to stop the server[/yellow]")
    console.print(f"\n[bold]API Endpoints:[/bold]")
    console.print(f"  Models:          http://{host}:{port}/v1/models")
    console.print(f"  Chat:            http://{host}:{port}/v1/chat/completions")
    console.print(f"  Completions:     http://{host}:{port}/v1/completions")

    try:
        process = subprocess.Popen(cmd)
        process.wait()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down server...[/yellow]")
        process.send_signal(signal.SIGINT)
        process.wait(timeout=10)
        console.print("[green]Server stopped.[/green]")


def test_server(host: str = "localhost", port: int = 8000):
    """Test if the vLLM server is running and responsive."""
    base_url = f"http://{host}:{port}"

    # Test models endpoint
    console.print(f"[blue]Testing server at {base_url}...[/blue]")

    try:
        resp = requests.get(f"{base_url}/v1/models", timeout=5)
        resp.raise_for_status()
        models = resp.json()

        console.print("[green]Server is running![/green]")

        table = Table(title="Available Models")
        table.add_column("Model ID", style="green")
        table.add_column("Object", style="dim")

        for model in models.get("data", []):
            table.add_row(model["id"], model["object"])

        console.print(table)

        # Quick chat test
        model_id = models["data"][0]["id"] if models.get("data") else None
        if model_id:
            console.print(f"\n[blue]Testing chat completion with {model_id}...[/blue]")
            chat_resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                    "max_tokens": 50,
                },
                timeout=30,
            )
            chat_resp.raise_for_status()
            result = chat_resp.json()
            reply = result["choices"][0]["message"]["content"]
            console.print(f"[green]Response:[/green] {reply}")

    except requests.ConnectionError:
        console.print(f"[red]Cannot connect to server at {base_url}[/red]")
        console.print("[dim]Make sure the server is running (use 'deploy' command)[/dim]")
    except requests.Timeout:
        console.print(f"[red]Server timeout at {base_url}[/red]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


def print_client_example(host: str = "localhost", port: int = 8000):
    """Print example client code for using the deployed model."""
    console.print("\n[bold]Python Client Example:[/bold]")
    console.print(f"""
[dim]from openai import OpenAI

client = OpenAI(
    base_url="http://{host}:{port}/v1",
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="<model-name>",  # Use the model shown in /v1/models
    messages=[
        {{"role": "system", "content": "You are a helpful assistant."}},
        {{"role": "user", "content": "Hello!"}},
    ],
    max_tokens=256,
    temperature=0.7,
)

print(response.choices[0].message.content)[/dim]
""")

    console.print("[bold]cURL Example:[/bold]")
    console.print(f"""
[dim]curl http://{host}:{port}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{{
    "model": "<model-name>",
    "messages": [{{"role": "user", "content": "Hello!"}}],
    "max_tokens": 256
  }}'[/dim]
""")
