from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from agents.analysis_agent import AnalysisAgent
from agents.critic_agent import CriticAgent
from agents.final_compiler import FinalCompiler
from agents.research_agent import ResearchAgent
from config import load_config
from llm_client import build_llm_client
from orchestrators.centralized import CentralizedOrchestrator
from orchestrators.base_orchestrator import FailureInjector
from orchestrators.obd import OBDOrchestrator
from orchestrators.sequential import SequentialOrchestrator
from workflow import Workflow

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TASKS_PATH = ROOT_DIR / "benchmarks" / "tasks.json"
DEFAULT_RESULTS_PATH = ROOT_DIR / "results" / "raw"


def parse_failure_probabilities(raw: str | None) -> list[float]:
    if raw is None or not str(raw).strip():
        return [0.0]
    candidates = []
    for token in re.split(r"[,\s]+", str(raw).strip()):
        if not token:
            continue
        value = token.strip().replace("%", "")
        if not value:
            continue
        try:
            numeric = float(value)
        except ValueError:
            continue
        if "%" in token:
            numeric = numeric / 100.0
        candidates.append(max(0.0, min(1.0, numeric)))
    if not candidates:
        return [0.0]
    return sorted(set(round(value, 4) for value in candidates))


async def run_single_experiment(
    task: dict[str, Any],
    workflow_size: int,
    architecture: str,
    repetition: int,
    config: dict[str, Any],
    failure_probability: float = 0.0,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    model = config["model"]["name"] or "gpt-4o-mini"
    pricing = config.get("pricing", {})
    workflow = build_workflow(workflow_size=workflow_size, workflow_id=f"workflow_{workflow_size}")
    agent_ids = [chr(65 + idx) for idx in range(workflow_size)]
    agents = [
        ResearchAgent(agent_id=agent_ids[0], model=model, llm_client=llm_client),
        AnalysisAgent(agent_id=agent_ids[1] if workflow_size > 1 else agent_ids[0], model=model, llm_client=llm_client),
    ]

    for idx in range(2, workflow_size):
        agents.append(CriticAgent(agent_id=agent_ids[idx], model=model, llm_client=llm_client))

    if architecture == "centralized":
        orchestrator = CentralizedOrchestrator(agents=agents, model=model, task_id=task["task_id"], llm_client=llm_client, pricing=pricing)
    elif architecture == "sequential":
        orchestrator = SequentialOrchestrator(agents=agents, model=model, task_id=task["task_id"], llm_client=llm_client, pricing=pricing)
    elif architecture == "obd":
        final_compiler = FinalCompiler(agent_id="compiler", model=model, llm_client=llm_client)
        orchestrator = OBDOrchestrator(agents=agents, final_compiler=final_compiler, model=model, task_id=task["task_id"], llm_client=llm_client, pricing=pricing)
    else:
        raise ValueError(f"Unsupported architecture: {architecture!r}")

    seed_base = int(config.get("experiment", {}).get("seed", 42))
    task_seed = sum(ord(ch) for ch in str(task.get("task_id", "")))
    run_seed = seed_base + workflow_size * 1000 + repetition * 100 + int(failure_probability * 1000) + task_seed
    orchestrator.failure_injector = FailureInjector(failure_probability, seed=run_seed)

    result = await orchestrator.run(task=task["input"], workflow=workflow)
    result["failure_probability"] = float(failure_probability)
    result["failure_seed"] = run_seed
    result["failure_injected"] = result.get("failures_injected", 0) > 0

    result["run_id"] = uuid4().hex
    result["task_id"] = task["task_id"]
    result["architecture"] = architecture
    result["workflow_size"] = workflow_size
    result["repetition"] = repetition
    result["model_name"] = config["model"]["name"]
    return result


def build_workflow(workflow_size: int, workflow_id: str) -> Workflow:
    agent_ids = [chr(65 + idx) for idx in range(workflow_size)]
    dependencies: dict[str, list[str]] = {}
    for idx, agent_id in enumerate(agent_ids):
        if idx == 0:
            dependencies[agent_id] = []
        else:
            dependencies[agent_id] = [agent_ids[idx - 1]]
    return Workflow(workflow_id=workflow_id, agents=agent_ids, dependencies=dependencies)


def load_tasks(path: Path | str = DEFAULT_TASKS_PATH) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload


async def run_matrix(
    config: dict[str, Any],
    workflow_sizes: list[int],
    repetitions: int,
    task_file: Path | str = DEFAULT_TASKS_PATH,
    failure_probabilities: list[float] | None = None,
    llm_client: Any | None = None,
) -> Path:
    tasks = load_tasks(task_file)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output_dir = DEFAULT_RESULTS_PATH / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    if failure_probabilities is None:
        failure_probabilities = [float(config.get("failure", {}).get("probability", 0.0))]

    run_file = output_dir / "runs.jsonl"
    with run_file.open("w", encoding="utf-8") as handle:
        for failure_probability in failure_probabilities:
            for task in tasks:
                for workflow_size in workflow_sizes:
                    for architecture in config["workflows"]["architectures"]:
                        for repetition in range(repetitions):
                            result = await run_single_experiment(
                                task,
                                workflow_size,
                                architecture,
                                repetition,
                                config,
                                failure_probability=failure_probability,
                                llm_client=llm_client,
                            )
                            result["failure_probability"] = float(failure_probability)
                            handle.write(json.dumps(result, sort_keys=True) + "\n")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the OBD-Bench experiment matrix.")
    parser.add_argument("--tasks", type=str, default=str(DEFAULT_TASKS_PATH), help="Path to the benchmark tasks JSON file.")
    parser.add_argument("--sizes", type=str, default="2,4,6", help="Comma-separated workflow sizes to evaluate.")
    parser.add_argument("--repetitions", type=int, default=5, help="How many repetitions to run per task/workflow/architecture.")
    parser.add_argument(
        "--failures",
        type=str,
        default="0,0.05,0.10,0.20,0.30",
        help="Comma- or whitespace-separated failure probabilities to test, e.g. 0,0.05,0.1,0.2,0.3",
    )
    parser.add_argument("--dry-run", action="store_true", help="Use an offline fake LLM (no API calls, estimated tokens). For pipeline checks only.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    config = load_config()
    workflow_sizes = [int(value.strip()) for value in args.sizes.split(",") if value.strip()]
    failure_probabilities = parse_failure_probabilities(args.failures)
    llm_client = build_llm_client(config, dry_run=args.dry_run)
    if not args.dry_run:
        llm_client._get_client()  # fail fast if the API key/provider is missing
    print(f"Mode: {'DRY RUN (no API calls)' if args.dry_run else 'LIVE'} | model: {config['model']['name']}")
    output_dir = await run_matrix(
        config=config,
        workflow_sizes=workflow_sizes,
        repetitions=args.repetitions,
        task_file=args.tasks,
        failure_probabilities=failure_probabilities,
        llm_client=llm_client,
    )
    print(f"Experiment output written to: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
