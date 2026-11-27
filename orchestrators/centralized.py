from __future__ import annotations

import time
import uuid
from typing import Any

from instrumentation import Instrumentation
from orchestrators.base_orchestrator import OrchestratorBase, summarize_results


class CentralizedOrchestrator(OrchestratorBase):
    """Orchestrator is consulted before every agent step and once more to finalize."""

    architecture = "centralized"

    async def run(self, task: str, workflow: Any) -> dict[str, Any]:
        run_id = uuid.uuid4().hex
        instrumentation = Instrumentation(run_id=run_id, architecture=self.architecture, task_id=self.task_id, workflow_size=len(workflow.agents))
        workflow_order = workflow.resolve_order()
        previous_results: dict[str, Any] = {}
        start_time = time.perf_counter()

        for index, agent_id in enumerate(workflow_order):
            agent = self.agents[agent_id]
            decision = await self.orchestrator_call(
                instrumentation,
                f"Task:\n{task}\n\nWorkflow order: {workflow_order}\nStep {index + 1} of {len(workflow_order)}: agent {agent_id}.\n\n"
                f"Results so far:\n{summarize_results(previous_results)}\n\n"
                f"Review the progress and give agent {agent_id} brief instructions for its step.",
            )
            context = {
                "task": task,
                "workflow_id": workflow.workflow_id,
                "dependencies": workflow.dependencies,
                "previous_results": previous_results,
                "orchestrator_instructions": decision.get("content", ""),
                "step_index": index,
            }
            result = await self.attempt_agent(instrumentation, agent, task, context)
            attempts = 0
            while result["status"] == "failed" and attempts < self.max_retries:
                # Orchestrator notices the failure at its checkpoint and decides how to retry (real LLM call).
                recovery = await self.orchestrator_call(
                    instrumentation,
                    f"Task:\n{task}\n\nAgent {agent_id} failed at step {index + 1} with error: {result['error']}. "
                    f"Give revised instructions so it can retry the step.",
                )
                context["orchestrator_instructions"] = recovery.get("content", "")
                attempts += 1
                self.stats["retries"] += 1
                result = await self.attempt_agent(instrumentation, agent, task, context)
            if result["status"] == "failed":
                self.stats["unrecovered"] += 1
            elif attempts:
                self.stats["recovered"] += 1
            previous_results[agent_id] = result

        final = await self.orchestrator_call(
            instrumentation,
            f"Task:\n{task}\n\nAll agent results:\n{summarize_results(previous_results)}\n\nProduce the final answer to the task.",
        )
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        output = {"task": task, "final_summary": previous_results, "final_answer": final.get("content", ""), "status": "complete"}
        return self.build_result(instrumentation, workflow, total_latency_ms, output)
