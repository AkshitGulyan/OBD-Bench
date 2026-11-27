from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from llm_client import DryRunLLMClient

MAX_UPSTREAM_CHARS = 4000


def _upstream_content(context: dict[str, Any]) -> dict[str, str]:
    """Collect upstream agents' text outputs, whatever key the orchestrator used."""
    upstream = context.get("previous_results") or context.get("prior_results") or {}
    collected: dict[str, str] = {}
    for agent_id, result in upstream.items():
        if isinstance(result, dict):
            text = result.get("content") or result.get("response") or json.dumps(result, default=str)
        else:
            text = str(result)
        collected[agent_id] = str(text)[:MAX_UPSTREAM_CHARS]
    return collected


class BaseAgent(ABC):
    def __init__(self, agent_id: str, model: str, llm_client: Any | None = None, system_prompt: str | None = None):
        self.agent_id = agent_id
        self.model = model
        self.llm_client = llm_client
        self.system_prompt = system_prompt or "You are a helpful agent."

    @abstractmethod
    async def execute(self, task: str, context: dict[str, Any]):
        raise NotImplementedError

    async def call_llm(self, task: str, context: dict[str, Any], user_message: str | None = None):
        client = self.llm_client or DryRunLLMClient(model=self.model)
        instruction = user_message or "Complete your part of the task."
        upstream = _upstream_content(context)
        parts = [instruction, f"Task:\n{task}"]
        if upstream:
            parts.append("Results from upstream agents:\n" + "\n\n".join(f"[{aid}]\n{text}" for aid, text in upstream.items()))
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        result = await client.generate(messages=messages, model=self.model)
        result["agent_id"] = self.agent_id
        return result
