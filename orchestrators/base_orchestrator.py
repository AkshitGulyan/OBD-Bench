from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BaseRunResult:
    architecture: str
    run_id: str
    task_id: str
    workflow_size: int
    success: bool
    total_latency_ms: int
    total_llm_calls: int
    total_agent_calls: int
    total_orchestrator_calls: int
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    output: Any = None

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "architecture": self.architecture,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "workflow_size": self.workflow_size,
            "success": self.success,
            "total_latency_ms": self.total_latency_ms,
            "total_llm_calls": self.total_llm_calls,
            "total_agent_calls": self.total_agent_calls,
            "total_orchestrator_calls": self.total_orchestrator_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost": self.estimated_cost,
            "output": self.output,
            "events": self.events,
        }
        return payload


ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are the workflow orchestrator for a multi-agent system. You coordinate agents, decide what each "
    "agent should do next, and produce the final answer. Be concise."
)


class InjectedAgentFailure(RuntimeError):
    pass


class FailureInjector:
    """Seeded per-run RNG: each agent attempt fails with `probability` (no API call is made for a failed attempt)."""

    def __init__(self, probability: float = 0.0, seed: int = 0):
        import random

        self.probability = float(probability)
        self.rng = random.Random(seed)

    def should_fail(self) -> bool:
        return self.probability > 0 and self.rng.random() < self.probability


MAX_RETRIES = 2


class OrchestratorBase:
    """Shared plumbing: one LLM client, real-usage event recording, pricing."""

    architecture = "base"

    def __init__(self, agents: list[Any], model: str = "gpt-4o-mini", task_id: str = "task_001", llm_client: Any | None = None, pricing: dict[str, float] | None = None):
        from llm_client import DryRunLLMClient

        self.agents = {agent.agent_id: agent for agent in agents}
        self.model = model
        self.task_id = task_id
        self.llm_client = llm_client or DryRunLLMClient(model=model)
        self.pricing = pricing or {}
        self.failure_injector = FailureInjector(0.0)
        self.max_retries = MAX_RETRIES
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {"failures_injected": 0, "retries": 0, "recovered": 0, "unrecovered": 0}

    async def attempt_agent(self, instrumentation: Any, agent: Any, task: str, context: dict[str, Any], call_type: str = "agent") -> dict[str, Any]:
        """One attempt. Returns the result dict; a failed attempt returns {"status": "failed", ...} and logs a failed event."""
        if self.failure_injector.should_fail():
            from instrumentation import LLMEvent

            self.stats["failures_injected"] += 1
            instrumentation.add_llm_event(
                LLMEvent(run_id=instrumentation.run_id, architecture=self.architecture, agent_id=agent.agent_id,
                         call_type=call_type, status="failed", model=self.model)
            )
            return {"agent_id": agent.agent_id, "status": "failed", "error": "injected agent failure", "content": ""}
        result = await self.agent_call(instrumentation, agent, task, context, call_type)
        result.setdefault("status", "success")
        return result

    def record(self, instrumentation: Any, agent_id: str, call_type: str, llm_result: dict[str, Any], status: str = "success") -> None:
        from instrumentation import LLMEvent

        instrumentation.add_llm_event(
            LLMEvent(
                run_id=instrumentation.run_id,
                architecture=self.architecture,
                agent_id=agent_id,
                call_type=call_type,
                input_tokens=int(llm_result.get("input_tokens", 0)),
                output_tokens=int(llm_result.get("output_tokens", 0)),
                latency_ms=int(llm_result.get("latency_ms", 0)),
                status=status,
                model=str(llm_result.get("model") or self.model),
            )
        )

    async def orchestrator_call(self, instrumentation: Any, user_message: str) -> dict[str, Any]:
        result = await self.llm_client.generate(
            messages=[
                {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            model=self.model,
        )
        self.record(instrumentation, "orchestrator", "orchestrator", result)
        return result

    async def agent_call(self, instrumentation: Any, agent: Any, task: str, context: dict[str, Any], call_type: str = "agent") -> dict[str, Any]:
        result = await agent.execute(task, context)
        if not isinstance(result, dict):
            result = {"content": str(result)}
        result["agent_id"] = agent.agent_id
        self.record(instrumentation, agent.agent_id, call_type, result)
        return result

    def metrics(self, instrumentation: Any) -> dict[str, Any]:
        return instrumentation.aggregate_metrics(
            input_price_per_1m=float(self.pricing.get("input_cost_per_1m_tokens", 0.0) or 0.0),
            output_price_per_1m=float(self.pricing.get("output_cost_per_1m_tokens", 0.0) or 0.0),
        )

    def build_result(self, instrumentation: Any, workflow: Any, total_latency_ms: int, output: Any, success: bool = True) -> dict[str, Any]:
        metrics = self.metrics(instrumentation)
        final_answer = output.get("final_answer", "") if isinstance(output, dict) else ""
        success = success and self.stats["unrecovered"] == 0 and bool(str(final_answer).strip())
        payload = BaseRunResult(
            architecture=self.architecture,
            run_id=instrumentation.run_id,
            task_id=self.task_id,
            workflow_size=len(workflow.agents),
            success=success,
            total_latency_ms=total_latency_ms,
            total_llm_calls=metrics["total_llm_calls"],
            total_agent_calls=metrics["total_agent_calls"],
            total_orchestrator_calls=metrics["total_orchestrator_calls"],
            input_tokens=metrics["input_tokens"],
            output_tokens=metrics["output_tokens"],
            total_tokens=metrics["total_tokens"],
            estimated_cost=metrics["estimated_cost"],
            events=[event.__dict__ for event in instrumentation.events],
            output=output,
        ).as_dict()
        payload.update(self.stats)
        payload["failed_calls"] = sum(1 for event in instrumentation.events if event.status == "failed")
        return payload


def summarize_results(results: dict[str, Any], limit: int = 1500) -> str:
    lines = []
    for agent_id, payload in results.items():
        text = payload.get("content", "") if isinstance(payload, dict) else str(payload)
        lines.append(f"[{agent_id}]\n{str(text)[:limit]}")
    return "\n\n".join(lines) if lines else "(none yet)"
