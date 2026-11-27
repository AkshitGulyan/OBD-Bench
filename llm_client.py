from __future__ import annotations

import asyncio
import os
import time
from typing import Any

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


def _estimate_tokens(text: str) -> int:
    # Rough heuristic (~4 chars per token); only used in dry-run mode.
    return max(1, len(text) // 4)


class LLMClient:
    """Real OpenAI-compatible client. Returns content plus measured usage and latency."""

    dry_run = False

    def __init__(self, provider: str = "openai", model: str | None = None, api_key: str | None = None, base_url: str | None = None):
        self.provider = (provider or "openai").lower()
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        self._client = None

    def _get_client(self):
        if self.provider != "openai":
            raise ValueError(f"Unsupported provider: {self.provider!r}")
        if OpenAI is None:
            raise RuntimeError("The 'openai' package is not installed. Add it to requirements.txt.")
        if not self.api_key:
            raise RuntimeError("No OpenAI API key was configured. Set OPENAI_API_KEY in .env or use --dry-run.")
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def generate(self, messages: list[dict[str, str]], model: str | None = None, temperature: float | int | None = None, max_tokens: int | None = None, **kwargs: Any):
        client = self._get_client()
        request: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else 0,
            **kwargs,
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        started = time.perf_counter()
        response = await asyncio.to_thread(client.chat.completions.create, **request)
        latency_ms = int((time.perf_counter() - started) * 1000)

        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        return {
            "content": content,
            "model": response.model,
            "input_tokens": input_tokens or 0,
            "output_tokens": output_tokens or 0,
            "total_tokens": (input_tokens or 0) + (output_tokens or 0),
            "latency_ms": latency_ms,
        }


class DryRunLLMClient:
    """Offline stand-in: no network calls, estimated tokens, near-zero latency. For pipeline checks only."""

    dry_run = True

    def __init__(self, model: str | None = None, **_: Any):
        self.model = model or "dry-run"

    async def generate(self, messages: list[dict[str, str]], model: str | None = None, **_: Any):
        started = time.perf_counter()
        prompt = "\n".join(message.get("content", "") for message in messages)
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        content = f"[dry-run] {last_user[:200]}"
        input_tokens = _estimate_tokens(prompt)
        output_tokens = _estimate_tokens(content)
        return {
            "content": content,
            "model": model or self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }


def build_llm_client(config: dict[str, Any], dry_run: bool = False):
    model_cfg = config.get("model", {})
    if dry_run:
        return DryRunLLMClient(model=model_cfg.get("name"))
    return LLMClient(
        provider=model_cfg.get("provider") or "openai",
        model=model_cfg.get("name"),
        api_key=model_cfg.get("api_key"),
        base_url=model_cfg.get("base_url"),
    )
