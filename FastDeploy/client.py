#!/usr/bin/env python3
"""
client.py — OpenAI-compatible Python client for the FastDeploy QWEN3-0.6B server.

Usage:
    python3 client.py                         # interactive streaming chat
    python3 client.py "Your question here"    # single one-shot query
"""

import sys
import os
import openai

# ── Server configuration ──────────────────────────────────────────────────────
HOST = os.environ.get("LLM_HOST", "0.0.0.0")
PORT = os.environ.get("LLM_PORT", "8180")

client = openai.Client(
    base_url=f"http://{HOST}:{PORT}/v1",
    api_key="null",  # FastDeploy does not require a real API key
)


def chat(messages: list[dict], stream: bool = True) -> str:
    """Send a chat request and return the full response text."""
    response = client.chat.completions.create(
        model="null",
        messages=messages,
        stream=stream,
        max_tokens=1024,
    )

    full_text = ""
    if stream:
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                print(delta.content, end="", flush=True)
                full_text += delta.content
        print()  # newline after streaming ends
    else:
        full_text = response.choices[0].message.content
        print(full_text)

    return full_text


def interactive_loop() -> None:
    """Simple REPL for multi-turn conversation."""
    print(f"FastDeploy QWEN3-0.6B client  (server: http://{HOST}:{PORT})")
    print("Type 'exit' or press Ctrl+C to quit.\n")

    history: list[dict] = [
        {"role": "system", "content": "You are a helpful AI assistant."}
    ]

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if user_input.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        print("Assistant: ", end="", flush=True)
        reply = chat(history)
        history.append({"role": "assistant", "content": reply})
        print()


def one_shot(prompt: str) -> None:
    """Single non-interactive request."""
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": prompt},
    ]
    print("Assistant: ", end="", flush=True)
    chat(messages)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one_shot(" ".join(sys.argv[1:]))
    else:
        interactive_loop()
