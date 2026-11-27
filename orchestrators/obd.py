from __future__ import annotations

import time
import uuid
from typing import Any

from instrumentation import Instrumentation
from orchestrators.base_orchestrator import OrchestratorBase, summarize_results


class OBDOrchestrator(OrchestratorBase):
    """Orchestrator Bypass Delegation: one planning call, agents hand result envelopes directly to each other,
    a final compiler merges them, and the orchestrator makes one closing call."""

    architecture = "obd"

    def __init__(self, agents: list[Any], final_compiler: Any, model: str = "gpt-4o-mini", task_id: str = "task_001", llm_client: Any | None = None, pricing: dict[str, float] | None = None):
        super().__init__(agents=agents, model=model, task_id=task_id, llm_client=llm_client, pricing=pricing)
        self.final_compiler = final_compiler

    async def run(self, task: str, workflow: Any) -> dict[str, Any]:
        run_id = uuid.uuid4().hex
        instrumentation = Instrumentation(run_id=run_id, architecture=self.architecture, task_id=self.task_id, workflow_size=len(workflow.agents))
        workflow_order = workflow.resolve_order()
        prior_results: dict[str, Any] = {}
        start_time = time.perf_counter()
        plan_id = f"plan_{run_id[:8]}"

        plan = await self.orchestrator_call(
            instrumentation,
            f"Task:\n{task}\n\nAgents will execute in this order without further orchestrator checkpoints: {workflow_order}, "
            f"followed by a final compiler. Write a short execution plan with one objective per agent.",
        )

        result_envelopes: dict[str, Any] = {}
        for index, agent_id in enumerate(workflow_order):
            context = {
                "task": task,
                "workflow_id": workflow.workflow_id,
                "plan_id": plan_id,
                "plan": plan.get("content", ""),
                "prior_results": prior_results,
                "depends_on": workflow.get_upstream(agent_id),
                "hop_count": index + 1,
                "max_hops": len(workflow_order),
            }
            output = await self.attempt_agent(instrumentation, self.agents[agent_id], task, context)
            attempts = 0
            while output["status"] == "failed" and attempts < self.max_retries:
                # Failed envelope -> next hop escalates; orchestrator re-engages (real LLM call), then retry.
                recovery = await self.orchestrator_call(
                    instrumentation,
                    f"Task:\n{task}\n\nPlan:\n{plan.get('content', '')}\n\nAgent {agent_id} returned a failed envelope "
                    f"({output['error']}). Re-delegate: give revised instructions for a retry.",
                )
                context["orchestrator_instructions"] = recovery.get("content", "")
                attempts += 1
                self.stats["retries"] += 1
                output = await self.attempt_agent(instrumentation, self.agents[agent_id], task, context)
            if output["status"] == "failed":
                self.stats["unrecovered"] += 1
            elif attempts:
                self.stats["recovered"] += 1
            result_envelopes[agent_id] = {
                "agent_id": agent_id,
                "plan_id": plan_id,
                "output": output,
                "status": output["status"],
                "next_agent": workflow_order[index + 1] if index + 1 < len(workflow_order) else self.final_compiler.agent_id,
                "hop_count": index + 1,
            }
            prior_results[agent_id] = output

        compiler_context = {
            "task": task,
            "workflow_id": workflow.workflow_id,
            "plan_id": plan_id,
            "prior_results": prior_results,
            "final_compilation": True,
        }
        compiled = await self.agent_call(instrumentation, self.final_compiler, task, compiler_context, call_type="compiler")  # compiler not failure-injected

        final = await self.orchestrator_call(
            instrumentation,
            f"Task:\n{task}\n\nCompiled result:\n{summarize_results({'compiler': compiled})}\n\n"
            f"Verify the compiled result against the task and return the final answer.",
        )
        total_latency_ms = int((time.perf_counter() - start_time) * 1000)
        output = {
            "task": task,
            "status": "complete",
            "plan_id": plan_id,
            "plan": plan.get("content", ""),
            "results": result_envelopes,
            "final_output": compiled,
            "final_answer": final.get("content", ""),
        }
        return self.build_result(instrumentation, workflow, total_latency_ms, output)
