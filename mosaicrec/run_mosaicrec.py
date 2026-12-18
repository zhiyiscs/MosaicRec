"""End-to-end MosaicRec runner + deterministic baseline agents.

Loads a built MosaicRec split, runs each task through a chosen agent that
operates through the :class:`MosaicRecTools` suite, and evaluates predictions
with :class:`MosaicRecEvaluator`.

Agents:

- ``naive``: return the first ``target_size`` candidates as stored.
- ``popularity``: rank the whole pool by popularity, take ``target_size``.
- ``gold_setblind``: gold constraints, popularity rank + per-author cap, but no
  global set planning (a baseline that fails on set-level families by design).
- ``solver``: feasibility oracle -- gold spec + constrained solver; the CSR
  upper bound that certifies every task is satisfiable (100% CSR).
- ``llm``: a real LLM agent that sees only the NL query and solves the task via
  multi-step tool calls (requires an API key; see ``mosaicrec.llm_agent``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "goodreads"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.eval import MosaicRecEvaluator  # noqa: E402
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.rule_parser import RuleParser  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402
from mosaicrec.tools import MosaicRecTools  # noqa: E402


# --------------------------------------------------------------------------
# Agents
# --------------------------------------------------------------------------
class NaiveHeadAgent:
    name = "naive"

    def recommend(self, task, tools, constraints):
        k = task["target_size"]
        return list(task["candidate_list"])[:k]


class PopularityAgent:
    name = "popularity"

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        ranked = tools.search_items(top_k=None)  # popularity-ranked whole pool
        return ranked[: task["target_size"]]


class GoldSetBlindBaseline:
    """Gold-spec, set-blind baseline (NOT an oracle).

    Receives the gold item-level constraints and filters + ranks by popularity,
    enforcing only the per-author cap greedily. It performs NO global set-level
    planning (coverage, per-genre caps, novelty/explore counts), so it fails on
    set-level families by design. Named a *baseline* (not oracle) so that "it
    fails" is not self-contradictory; the feasibility oracle is ``solver``.
    """

    name = "gold_setblind"

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        spec = ConstraintSpec.from_dict(constraints)
        valid = tools.filter_by_constraints(task["candidate_list"], constraints)
        ranked = [i for i in tools.search_items(top_k=None) if i in set(valid)]
        chosen: List[str] = []
        author_counts: Counter = Counter()
        for item_id in ranked:
            if len(chosen) >= task["target_size"]:
                break
            meta = tools._meta(item_id)
            if spec.max_per_author is not None and meta:
                authors = meta.get("authors", []) or []
                if any(author_counts[a] + 1 > spec.max_per_author for a in authors):
                    continue
                for a in authors:
                    author_counts[a] += 1
            chosen.append(item_id)
        return chosen


class SolverAgent:
    """Feasibility oracle: gold spec + constrained solver (the CSR upper bound).

    Receives the (gold) machine-checkable spec and constructs a valid set with
    the deterministic :class:`ConstrainedSetSolver`. Every task is feasible by
    construction, so this reaches 100% CSR and certifies feasibility. It does
    not observe the future positive set, so it is not a behavioral-alignment
    oracle (see ``scripts/alignment_oracle`` for that upper bound).
    """

    name = "solver"

    def __init__(self):
        self.solver = ConstrainedSetSolver()

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        spec = ConstraintSpec.from_dict(constraints)
        k = spec.target_size or task["target_size"]
        return self.solver.solve(task["candidate_list"], spec, tools._meta, k)


class GreedyRepairAgent:
    """Greedy construction driven by the verifier's repair loop, with no model.

    Calibrates the gold-specification cell. Agents there can call
    ``check_constraints_with_repair``, which under an injected gold
    specification becomes an exact verifier against gold, so a high score in
    that cell might only show that a model can drive a verify-and-repair loop
    rather than that it can reason about set structure. This baseline runs
    exactly that loop with nothing in it: popularity-greedy initialisation,
    then repeated verification, applying the tool's own swap suggestions and
    falling back to a blind substitution when the tool returns none. The tool
    only attributes item-level violations, so set-level families reach the
    fallback -- which is precisely the coordination the loop cannot do for you.
    """

    name = "greedy_repair"
    # Matched to the LLM agents' step budget so the comparison is like for like.
    max_rounds = 12

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        spec = ConstraintSpec.from_dict(constraints)
        k = spec.target_size or task["target_size"]
        ranked = tools.search_items(top_k=None)
        valid = set(tools.filter_by_constraints(task["candidate_list"], constraints))
        # Item-level survivors first, then the rest, so the set still reaches k
        # when the filter leaves too few candidates.
        ordered = [i for i in ranked if i in valid]
        ordered += [i for i in ranked if i not in valid]
        chosen = ordered[:k]
        spare = ordered[k:]
        for _ in range(self.max_rounds):
            report = tools.check_constraints_with_repair(chosen, constraints)
            if report.get("overall_pass"):
                return chosen
            applied = False
            for suggestion in report.get("repair_suggestions") or []:
                remove = suggestion.get("remove")
                replacements = [
                    c["item_id"]
                    for c in suggestion.get("candidate_replacements") or []
                    if c["item_id"] not in chosen
                ]
                if remove in chosen and replacements:
                    chosen[chosen.index(remove)] = replacements[0]
                    if replacements[0] in spare:
                        spare.remove(replacements[0])
                    spare.append(remove)
                    applied = True
                    break
            if not applied:
                if not spare:
                    break
                # No item is individually to blame, so the violation is
                # set-level. Rotate one slot and re-verify.
                spare.append(chosen[-1])
                chosen = chosen[:-1] + [spare.pop(0)]
        return chosen


class VerifierSearchAgent:
    """Verifier-guided local search with no model and a generous budget.

    :class:`GreedyRepairAgent` follows only the swaps the repair tool proposes,
    which leaves it helpless on set-level families because the tool attributes
    violations to individual items. This baseline removes that excuse: it hill
    climbs on the number of satisfied families using the verifier as its only
    oracle, with far more verifier calls than any agent in the study is allowed
    steps. If the gold-specification cell merely rewarded the ability to run a
    verify-and-repair loop, this agent would saturate it.
    """

    def __init__(self, budget: int = 500):
        self.budget = budget
        # The budget is in the name so a suite can report the whole calibration
        # curve rather than one arbitrary point on it.
        self.name = f"verifier_search{budget}"

    def _score(self, item_ids, spec, get_meta):
        report = evaluate_set(item_ids, {i: get_meta(i) for i in item_ids}, spec)
        satisfied = sum(
            1 for v in report["per_family"].values() if v.get("pass")
        )
        return report["overall_pass"], satisfied

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        spec = ConstraintSpec.from_dict(constraints)
        k = spec.target_size or task["target_size"]
        ranked = tools.search_items(top_k=None)
        valid = set(tools.filter_by_constraints(task["candidate_list"], constraints))
        ordered = [i for i in ranked if i in valid]
        ordered += [i for i in ranked if i not in valid]
        chosen = ordered[:k]
        spare = ordered[k:]
        if not spare:
            return chosen
        passed, best = self._score(chosen, spec, tools._meta)
        if passed:
            return chosen
        # Seeded from the task id, not the interpreter, so the baseline is
        # reproducible across machines and processes.
        rng = random.Random(zlib.crc32(str(task["task_id"]).encode("utf-8")))
        for _ in range(self.budget):
            out_pos = rng.randrange(len(chosen))
            in_pos = rng.randrange(len(spare))
            trial = list(chosen)
            dropped, added = trial[out_pos], spare[in_pos]
            trial[out_pos] = added
            passed, score = self._score(trial, spec, tools._meta)
            if passed:
                return trial
            # Accept ties so the search can drift across plateaus, which is
            # where the set-level quotas put it.
            if score >= best:
                best, chosen = score, trial
                spare[in_pos] = dropped
        return chosen


class RuleSolverAgent:
    """Deterministic pipeline: rule parser -> constrained solver.

    Parses the NL query with regexes + tool-based history/catalog joins, then
    constructs a set with the solver. It never sees the gold spec, so it exposes
    parser-error propagation -- the "structured pipeline" the paper compares
    LLM agents against.
    """

    name = "rule_solver"

    def __init__(self):
        self.solver = ConstrainedSetSolver()
        # One parser per domain: the regexes track a phrasing bank written in
        # that domain's nouns, and the agent is reused across splits.
        self._parsers: Dict[str, RuleParser] = {}
        # Recorded under the same name the LLM agents use, so parser diagnosis
        # and predicate attribution treat this baseline like any other agent.
        self.last_predicted_spec: Dict[str, Any] = {}

    def _parser_for(self, task) -> RuleParser:
        from mosaicrec.domains import domain_for_category

        name = domain_for_category(
            str(task.get("candidate_category") or "book").lower()
        ).name
        if name not in self._parsers:
            self._parsers[name] = RuleParser(domain=name)
        return self._parsers[name]

    def recommend(self, task, tools, constraints):
        tools.bind_candidate_pool(task["candidate_list"])
        spec = self._parser_for(task).parse(task["query"], task["user_id"], tools)
        self.last_predicted_spec = spec.to_dict()
        k = spec.target_size or task["target_size"]  # target size is revealed input
        return self.solver.solve(task["candidate_list"], spec, tools._meta, k)


DETERMINISTIC_AGENTS = {
    a.name: a
    for a in [
        NaiveHeadAgent(),
        PopularityAgent(),
        GoldSetBlindBaseline(),
        GreedyRepairAgent(),
        VerifierSearchAgent(12),
        VerifierSearchAgent(100),
        VerifierSearchAgent(500),
        SolverAgent(),
        RuleSolverAgent(),
    ]
}
AGENT_CHOICES = sorted(DETERMINISTIC_AGENTS) + ["llm", "hybrid"]


def build_agent(args) -> Any:
    """Construct the chosen agent. ``llm`` is built lazily so the deterministic
    baselines never require an API key or the openai package."""
    if args.agent not in ("llm", "hybrid"):
        return DETERMINISTIC_AGENTS[args.agent]

    import os

    from mosaicrec.llm_agent import HybridSolverAgent, LLMToolAgent

    backend = getattr(args, "llm_backend", "openai")
    if backend == "azure-openai":
        api_key = args.api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "llm-backend=azure-openai requires AZURE_OPENAI_API_KEY or --api-key."
            )
        azure_endpoint = args.base_url or os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not azure_endpoint:
            raise SystemExit(
                "llm-backend=azure-openai requires AZURE_OPENAI_ENDPOINT or --base-url."
            )
        llm = LLMToolAgent.from_azure_openai(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=args.api_version,
            model=args.model or "gpt-5-chat-2025-08-07",
            max_steps=args.max_steps,
            parser_max_steps=args.parser_max_steps,
            max_tokens=args.max_tokens,
            verbose=args.verbose,
            tool_tier=args.tool_tier,
        )
    else:
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "agent=llm requires an API key: pass --api-key or set OPENAI_API_KEY."
            )
        base_url = args.base_url
        model = args.model or "gpt-4o-2024-11-20"
        llm = LLMToolAgent.from_openai_compatible(
            api_key=api_key,
            base_url=base_url,
            model=model,
            max_steps=args.max_steps,
            parser_max_steps=args.parser_max_steps,
            max_tokens=args.max_tokens,
            verbose=args.verbose,
            tool_tier=args.tool_tier,
        )

    return HybridSolverAgent(llm) if args.agent == "hybrid" else llm


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_examples(
    split_dir: Path,
    limit: Optional[int],
    partition: str = "all",
) -> List[Dict[str, Any]]:
    task_dir = split_dir / "tasks"
    files = sorted(
        task_dir.glob("task_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    allowed_ids = None
    if partition != "all":
        manifest_path = split_dir / "splits.json"
        if not manifest_path.exists():
            raise RuntimeError(
                f"partition={partition} requires {manifest_path}; run "
                "scripts/freeze_splits.py first"
            )
        manifest = _load_json(manifest_path)
        if partition not in manifest:
            raise RuntimeError(f"partition {partition!r} missing in {manifest_path}")
        allowed_ids = set(manifest[partition])
    examples = []
    for tf in files:
        idx = int(tf.stem.split("_")[1])
        task = _load_json(tf)
        if allowed_ids is not None and task.get("task_id") not in allowed_ids:
            continue
        gt = _load_json(split_dir / "groundtruth" / f"groundtruth_{idx}.json")
        cons = _load_json(split_dir / "constraints" / f"constraints_{idx}.json")
        examples.append({"task": task, "groundtruth": gt, "constraints": cons})
        if limit is not None and len(examples) >= limit:
            break
    return examples


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run_track_a(args, tools, examples) -> Dict[str, Any]:
    """Track A: score query -> ConstraintSpec parsing (no retrieval / rec)."""
    from mosaicrec.spec_eval import SpecEvaluator

    if args.parser == "rule":
        from mosaicrec.domains import domain_for_category

        def predict(ex):
            task = ex["task"]
            tools.reset_trace()
            tools.bind_task_context(task, ex["constraints"], ex["groundtruth"])
            domain = domain_for_category(
                str(task.get("candidate_category") or "book").lower()
            )
            parser = RuleParser(domain=domain.name)
            return parser.parse(task["query"], task["user_id"], tools).to_dict()
    else:  # llm parser
        llm = build_agent(argparse.Namespace(**{**vars(args), "agent": "llm"}))
        def predict(ex):
            task = ex["task"]
            tools.reset_trace()
            tools.bind_task_context(task, ex["constraints"], ex["groundtruth"])
            llm.reset_run_state()
            return llm.parse_spec(task, tools)

    pairs = []
    for ex in examples:
        pred = predict(ex)
        pairs.append({"task_id": ex["task"]["task_id"], "predicted": pred, "gold": ex["constraints"]})
    summary = SpecEvaluator().evaluate(pairs)
    return {"track": "A", "parser": args.parser, "summary": summary, "pairs": pairs}


def build_tools(split_dir: Path, data_root: Path) -> MosaicRecTools:
    """Back the tool suite with the split's frozen metadata when it has any.

    Splits shipped with an ``items.jsonl.gz`` are self-contained, so the
    upstream corpus is never opened and the run works from a bare clone. The
    import of the upstream tool stays inside the fallback for the same reason:
    a clone without AgentRecBench installed must still be able to run.
    """
    store = FrozenItemStore.load(split_dir)
    if store is not None:
        return MosaicRecTools(None, item_store=store)
    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(data_root / "output_data_all"))
    return MosaicRecTools(cache)


def main():
    args = parse_args()
    tools = build_tools(args.split_dir, args.data_root)

    examples = load_examples(args.split_dir, args.limit, args.partition)
    if not examples:
        raise RuntimeError(f"No MosaicRec tasks found under {args.split_dir}")

    if args.track == "A":
        results = run_track_a(args, tools, examples)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(results["summary"], indent=2, ensure_ascii=False))
        print(f"\nTrack A ({args.parser}) saved to {args.output}")
        return

    agent = build_agent(args)
    eval_inputs = []
    per_task_trace: Dict[str, Any] = {}
    for ex in examples:
        task = ex["task"]
        gt = ex["groundtruth"]
        tools.reset_trace()
        tools.bind_task_context(task, ex["constraints"], gt)
        if args.track == "B" and hasattr(agent, "forced_spec"):
            agent.forced_spec = dict(ex["constraints"])
        preds = agent.recommend(task, tools, ex["constraints"])
        usage_fn = getattr(agent, "usage_snapshot", None)
        per_task_trace[task["task_id"]] = {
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
        eval_inputs.append(
            {
                "task_id": task["task_id"],
                "predictions": preds,
                "positives": gt["positive_items"],
                "constraints": ex["constraints"],
                "candidate_list": task["candidate_list"],
                "query_modes": gt.get("query_modes", {}),
                "num_constraints": gt.get("num_constraints", 0),
                "groundtruth": gt,
                "trace": per_task_trace[task["task_id"]],
            }
        )

    evaluator = MosaicRecEvaluator(
        k_values=tuple(args.k_values),
        get_meta=lambda i: normalize_item(cache.get_item(item_id=i)),
        open_size=args.open_size,
    )
    results = evaluator.evaluate(eval_inputs)
    results["agent"] = agent.name
    results["track"] = args.track
    results["tool_call_counts"] = tools.call_counts
    if args.agent in ("llm", "hybrid"):
        from mosaicrec.llm_agent import prompt_fingerprint

        results["prompt_hash"] = prompt_fingerprint()
    results["partition"] = args.partition

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))
    print(f"\nagent={agent.name} track={args.track}  tool_calls={tools.call_counts}")
    print(f"Saved full results to {args.output}")


def parse_args():
    p = argparse.ArgumentParser(description="Run + evaluate a MosaicRec agent.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument(
        "--split-dir",
        type=Path,
        default=DEFAULT_SPLIT_DIR,
    )
    p.add_argument("--agent", choices=AGENT_CHOICES, default="solver")
    p.add_argument(
        "--track",
        choices=["A", "B", "C"],
        default="C",
        help="A=constraint parsing, B=integration+construction (gold spec given), C=end-to-end.",
    )
    p.add_argument(
        "--parser",
        choices=["rule", "llm"],
        default="rule",
        help="Track A only: which parser to score.",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--partition",
        choices=["all", "dev", "test"],
        default="all",
        help="Frozen partition from split_dir/splits.json.",
    )
    p.add_argument("--k-values", type=int, nargs="+", default=[5, 10])
    p.add_argument(
        "--open-size",
        action="store_true",
        help="Hide the target size from quality scoring; report set P/R/F1 (else Jaccard).",
    )
    p.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR / "mosaicrec_eval_results.json")
    p.add_argument(
        "--llm-backend",
        choices=["openai", "azure-openai"],
        default="openai",
        help=(
            "LLM backend. openai targets any OpenAI-compatible endpoint "
            "(--base-url, default api.openai.com); azure-openai uses AzureOpenAI "
            "with --base-url and --api-version."
        ),
    )
    p.add_argument("--model", default=None, help="LLM model name (agent=llm).")
    p.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL, e.g. a local vLLM server (openai backend).",
    )
    p.add_argument("--api-key", default=None, help="API key override (agent=llm).")
    p.add_argument(
        "--api-version",
        default=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-03-01-preview"),
        help="Azure OpenAI API version (azure-openai backend only).",
    )
    p.add_argument("--max-steps", type=int, default=10, help="Max tool-use steps (agent=llm).")
    p.add_argument(
        "--parser-max-steps",
        type=int,
        default=16,
        help="Max tool-use steps for query-to-ConstraintSpec parsing.",
    )
    p.add_argument("--max-tokens", type=int, default=1200, help="Max tokens per LLM response.")
    p.add_argument(
        "--tool-tier",
        choices=["basic", "standard", "oracle"],
        default="basic",
        help="Tool configuration tier: basic (10/page), standard (30/page + summary + repair), oracle (full metadata).",
    )
    p.add_argument("--verbose", action="store_true", help="Print tool calls (agent=llm).")
    return p.parse_args()


if __name__ == "__main__":
    main()
