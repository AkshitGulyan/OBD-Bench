from __future__ import annotations

import time
import uuid
from typing import Any

from instrumentation import Instrumentation
from orchestrators.base_orchestrator import OrchestratorBase


class SequentialOrchestrator(OrchestratorBase):
    """Plain pipeline: agents run in order, no orchestrator LLM calls. Last agent's output is the answer."""

    architecture = "sequential"

    async def run(self, task: str, workflow: Any) -> dict[str, Any]:
        run_id = uuid.uuid4().hex
        instrumentation = Instrumentation(run_id=run_id, architecture=self.architecture, task_id=self.task_id, workflow_size=len(workflow.agents))
        workflow_order = workflow.resolve_order()
        previous_results: dict[str, Any] = {}
        start_time = time.perf_counter()

        for agent_id in workflow_order:
            context = {
                "task": task,
                "workflow_id": workflow.workflow_id,
                "dependencies": workflow.dependencies,
                "previous_results": previous_results,
            }
            # No orchestrator: a failure is not caught or retried; the empty output propagates downstream.
            result = await self.attempt_agent(instrumentation, self.agents[agent_id], task, context)
            if result["status"] == "failed":
                self.stats["unrecovered"] += 1
            previous_results[agent_id] = result

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        last = previous_results[workflow_order[-1]] if workflow_order else {}
        output = {"task": task, "final_summary": previous_results, "final_answer": last.get("content", ""), "status": "complete"}
        return self.build_result(instrumentation, workflow, total_latency_ms, output)
