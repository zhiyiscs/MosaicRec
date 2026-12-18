"""Run a MosaicRec experiment suite from a single JSON config.

A suite lists several *runs* (models / agents / ablations). Each run is executed
over the same task split and evaluated with the same metrics, and its full
results are written to ``results/<suite>/<run_name>.json``. LLM predictions are
cached per task in ``results/<suite>/<run_name>.preds.json`` so an interrupted
or repeated suite resumes cheaply instead of re-calling the API.

Config schema (JSON)::

    {
      "suite": "main",
      "split_dir": "data/goodreads",          # optional, default split
      "data_root": "../AgentRecBench-data",    # optional, default data root
      "limit": 200,                             # optional task cap
      "k_values": [5, 10],                      # optional
      "open_size": false,                       # optional, global default
      "runs": [
        {"name": "gold_setblind", "agent": "gold_setblind"},
        {"name": "popularity", "agent": "popularity"},
        {"name": "gpt4o-full", "agent": "llm", "model": "gpt-4o-2024-11-20",
         "api_key_env": "OPENAI_API_KEY", "tools": "full", "max_steps": 10},
        {"name": "qwen-local", "agent": "llm", "model": "Qwen3-32B",
         "base_url": "http://127.0.0.1:8000/v1", "tools": "full"},
        {"name": "gpt4o-nocheck", "agent": "llm", "model": "gpt-4o-2024-11-20",
         "tools": "no_check"}
      ]
    }

The ``tools`` field controls the tool-ablation variant for LLM runs:
``"full"`` (all tools), ``"off"`` (no tools), ``"no_check"`` (drop
``check_constraints``), or an explicit list of tool names.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "goodreads"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.eval import MosaicRecEvaluator  # noqa: E402
from mosaicrec.run_mosaicrec import (  # noqa: E402
    DETERMINISTIC_AGENTS,
    build_tools,
    load_examples,
)
from mosaicrec.tool_schemas import TOOL_NAMES  # noqa: E402
from mosaicrec.tools import MosaicRecTools  # noqa: E402

TOOL_VARIANTS = {
    "full": None,
    "off": [],
    "no_check": [n for n in TOOL_NAMES if n != "check_constraints"],
}


def _resolve_allowed_tools(tools_spec: Any) -> Optional[List[str]]:
    if tools_spec is None or tools_spec == "full":
        return None
    if isinstance(tools_spec, str):
        if tools_spec not in TOOL_VARIANTS:
            raise SystemExit(f"unknown tools variant: {tools_spec}")
        return TOOL_VARIANTS[tools_spec]
    if isinstance(tools_spec, list):
        return list(tools_spec)
    raise SystemExit(f"invalid 'tools' value: {tools_spec!r}")


def build_run_agent(run: Dict[str, Any]) -> Any:
    """Instantiate the agent for one run dict."""
    agent_kind = run.get("agent", "solver")
    if agent_kind not in ("llm", "hybrid"):
        if agent_kind not in DETERMINISTIC_AGENTS:
            raise SystemExit(f"unknown agent: {agent_kind}")
        return DETERMINISTIC_AGENTS[agent_kind]

    from mosaicrec.llm_agent import HybridSolverAgent, LLMToolAgent

    backend = run.get("backend", "openai")
    tool_tier = run.get("tool_tier", "basic")
    if backend == "azure-openai":
        key_env = run.get("api_key_env", "AZURE_OPENAI_API_KEY")
        api_key = run.get("api_key") or os.environ.get(key_env)
        if not api_key:
            raise SystemExit(
                f"run '{run.get('name')}' needs an API key: set ${key_env}."
            )
        azure_endpoint = run.get("base_url") or os.environ.get(
            run.get("base_url_env", "AZURE_OPENAI_ENDPOINT")
        )
        if not azure_endpoint:
            raise SystemExit(
                f"run '{run.get('name')}' needs 'base_url' or "
                f"${run.get('base_url_env', 'AZURE_OPENAI_ENDPOINT')}."
            )
        llm = LLMToolAgent.from_azure_openai(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=run.get("api_version", "2024-03-01-preview"),
            model=run.get("model", "gpt-5-chat-2025-08-07"),
            max_steps=int(run.get("max_steps", 10)),
            parser_max_steps=int(run.get("parser_max_steps", 16)),
            max_tokens=int(run.get("max_tokens", 1200)),
            temperature=float(run.get("temperature", 0.0)),
            verbose=bool(run.get("verbose", False)),
            allowed_tools=_resolve_allowed_tools(run.get("tools", "full")),
            tool_tier=tool_tier,
        )
    else:
        key_env = run.get("api_key_env", "OPENAI_API_KEY")
        api_key = run.get("api_key") or os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                f"run '{run.get('name')}' needs an API key: set ${key_env} or add 'api_key'."
            )
        llm = LLMToolAgent.from_openai_compatible(
            api_key=api_key,
            base_url=run.get("base_url"),
            model=run.get("model", "gpt-4o-2024-11-20"),
            max_steps=int(run.get("max_steps", 10)),
            parser_max_steps=int(run.get("parser_max_steps", 16)),
            max_tokens=int(run.get("max_tokens", 1200)),
            temperature=float(run.get("temperature", 0.0)),
            verbose=bool(run.get("verbose", False)),
            allowed_tools=_resolve_allowed_tools(run.get("tools", "full")),
            tool_tier=tool_tier,
        )

    return HybridSolverAgent(llm) if agent_kind == "hybrid" else llm


def _load_cache(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _shard_cache_path(suite_dir: Path, name: str, shard: int, num_shards: int) -> Path:
    return suite_dir / f"{name}.preds.shard{shard}of{num_shards}.json"


def _load_cache_with_shards(suite_dir: Path, name: str) -> Dict[str, Any]:
    """Merge the canonical cache with any shard caches left by parallel workers.

    A sharded sweep writes one file per worker so the workers never clobber each
    other. The unsharded aggregation pass reads all of them, which is what turns
    the shards back into a single 900-task run.
    """
    merged = _load_cache(suite_dir / f"{name}.preds.json")
    for path in sorted(suite_dir.glob(f"{name}.preds.shard*.json")):
        merged.update(_load_cache(path))
    return merged


# The client already retries individual calls, but a gateway limiter can stay
# closed longer than any per-call budget. Wrapping the whole task lets a run
# sleep through a multi-minute block instead of dying and discarding the sweep.
_TASK_RETRY_WAITS = (60, 180, 300, 600, 900)


def _recommend_with_retry(agent, task, tools, constraints, groundtruth):
    for attempt, wait in enumerate((*_TASK_RETRY_WAITS, None)):
        try:
            return agent.recommend(task, tools, constraints)
        except Exception as exc:  # noqa: BLE001 - resume from any provider fault
            if wait is None:
                raise
            print(
                f"    attempt {attempt + 1} failed ({type(exc).__name__}: "
                f"{str(exc)[:160]}); retrying in {wait}s",
                flush=True,
            )
            time.sleep(wait)
            # The partial trajectory from the failed attempt would otherwise be
            # attributed to the retry.
            tools.reset_trace()
            tools.bind_task_context(task, constraints, groundtruth)


def run_one(
    run: Dict[str, Any],
    examples: List[Dict[str, Any]],
    tools: MosaicRecTools,
    suite_dir: Path,
    k_values,
    open_size: bool,
    use_cache: bool,
    partition: str,
    shard: int = 0,
    num_shards: int = 1,
) -> Optional[Dict[str, Any]]:
    name = run["name"]
    agent = build_run_agent(run)
    sharded = num_shards > 1
    if sharded:
        examples = examples[shard::num_shards]
        pred_cache_path = _shard_cache_path(suite_dir, name, shard, num_shards)
    else:
        pred_cache_path = suite_dir / f"{name}.preds.json"
    # Writes stay confined to this worker's file, but lookups span every shard so
    # a resumed sweep never repeats a task another worker already paid for.
    pred_cache = _load_cache(pred_cache_path) if use_cache else {}
    lookup = _load_cache_with_shards(suite_dir, name) if use_cache else {}

    eval_inputs: List[Dict[str, Any]] = []
    for i, ex in enumerate(examples):
        task = ex["task"]
        gt = ex["groundtruth"]
        task_id = task["task_id"]
        tools.reset_trace()
        tools.bind_task_context(task, ex["constraints"], gt)
        if use_cache and task_id in lookup:
            cached = lookup[task_id]
            if isinstance(cached, dict):
                preds = list(cached.get("predictions") or [])
                trace = cached.get("trace")
            else:  # backward-compatible with legacy prediction-only caches
                preds = list(cached or [])
                trace = None
        else:
            print(f"  task {i+1}/{len(examples)}: {task_id} ...", flush=True)
            # Track B hands the agent the gold spec, so the run measures set
            # construction with grounding removed; the default track is
            # end-to-end. The spec is injected past the parser rather than
            # appended to the query, because otherwise the agent re-derives it
            # and construction inherits any parser error, which understates
            # construction ability. ``spec_only`` additionally withholds the raw
            # request so the agent cannot recover intent by re-reading it.
            if run.get("track") == "B" and hasattr(agent, "forced_spec"):
                agent.forced_spec = dict(ex["constraints"])
                agent.hide_query = bool(run.get("spec_only"))
            preds = _recommend_with_retry(agent, task, tools, ex["constraints"], gt)
            usage_fn = getattr(agent, "usage_snapshot", None)
            trace = {
                "trajectory": list(tools.trajectory),
                "evidence": tools.evidence_snapshot(),
                "tool_calls": dict(tools.call_counts),
                "predicted_spec": dict(
                    getattr(agent, "last_predicted_spec", {}) or {}
                ),
                "self_checks": list(
                    getattr(agent, "last_self_checks", []) or []
                ),
                "usage": usage_fn() if callable(usage_fn) else {},
            }
            if use_cache:
                pred_cache[task_id] = {
                    "predictions": preds,
                    "trace": trace,
                }
                # Flush every task. A sweep of this length will be interrupted
                # at least once, and re-issuing even twenty tasks costs more
                # than the write.
                pred_cache_path.write_text(
                    json.dumps(pred_cache, ensure_ascii=False), encoding="utf-8"
                )
        eval_inputs.append(
            {
                "task_id": task_id,
                "predictions": preds,
                "positives": gt["positive_items"],
                "constraints": ex["constraints"],
                "candidate_list": task["candidate_list"],
                "query_modes": gt.get("query_modes", {}),
                "num_constraints": gt.get("num_constraints", 0),
                "groundtruth": gt,
                "trace": trace,
            }
        )

    if use_cache:
        pred_cache_path.write_text(json.dumps(pred_cache, ensure_ascii=False), encoding="utf-8")

    if sharded:
        # A shard only holds a slice of the split, so any summary it computed
        # would be over the wrong denominator. Scoring happens in the unsharded
        # aggregation pass once every shard has landed.
        print(f"  shard {shard}/{num_shards} cached {len(examples)} tasks", flush=True)
        tools.call_counts.clear()
        return None

    run_open_size = bool(run.get("open_size", open_size))
    evaluator = MosaicRecEvaluator(
        k_values=tuple(k_values),
        # Routed through the tools so the evaluator reads the same frozen
        # metadata the agents did, rather than reopening the upstream corpus.
        get_meta=tools._meta,
        open_size=run_open_size,
    )
    results = evaluator.evaluate(eval_inputs)
    results["run"] = name
    results["agent"] = run.get("agent", "solver")
    results["partition"] = partition
    if run.get("agent") in ("llm", "hybrid"):
        from mosaicrec.llm_agent import prompt_fingerprint

        results["prompt_hash"] = prompt_fingerprint(
            tier=run.get("tool_tier", "basic"),
            candidate_category=str(
                (examples[0].get("task") or {}).get("candidate_category") or "book"
            ),
        )
    results["track"] = run.get("track", "C")
    results["config"] = {
        k: run.get(k)
        for k in (
            "track",
            "spec_only",
            "backend",
            "model",
            "api_version",
            "tools",
            "tool_tier",
            "max_steps",
            "parser_max_steps",
            "max_tokens",
            "open_size",
        )
    }
    results["tool_call_counts"] = dict(tools.call_counts)
    out_path = suite_dir / f"{name}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    tools.call_counts.clear()
    return results["summary"]


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))


    data_root = Path(config.get("data_root") or args.data_root)
    split_dir = Path(config.get("split_dir") or args.split_dir)
    limit = config.get("limit", args.limit)
    partition = config.get("partition", "all")
    k_values = config.get("k_values", [5, 10])
    open_size = bool(config.get("open_size", False))
    suite = config.get("suite", "suite")

    tools = build_tools(split_dir, data_root)
    examples = load_examples(split_dir, limit, partition)
    if not examples:
        raise SystemExit(f"No MosaicRec tasks found under {split_dir}")

    suite_dir = args.results_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)

    for run in config["runs"]:
        print(f"\n=== run: {run['name']} (agent={run.get('agent','solver')}) ===")
        try:
            summary = run_one(
                run, examples, tools, suite_dir, k_values, open_size,
                use_cache=not args.no_cache,
                partition=partition,
                shard=args.shard,
                num_shards=args.num_shards,
            )
        except SystemExit as exc:
            print(f"[skip] {run['name']}: {exc}")
            continue
        if summary is not None:
            print(json.dumps(summary["constraint"], indent=2, ensure_ascii=False))

    print(f"\nSuite '{suite}' written to {suite_dir}")
    print(f"Aggregate with: python -m mosaicrec.experiments.aggregate --suite-dir {suite_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Run a MosaicRec experiment suite.")
    p.add_argument("--config", type=Path, required=True, help="Path to suite JSON config.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-cache", action="store_true", help="Disable per-task prediction cache.")
    p.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help=(
            "Split the split across this many workers. Each worker caches its "
            "own slice; re-run once with the default to score the merged result."
        ),
    )
    p.add_argument("--shard", type=int, default=0, help="Index of this worker, 0-based.")
    return p.parse_args()


if __name__ == "__main__":
    main()
