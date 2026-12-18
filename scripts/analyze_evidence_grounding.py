"""Does the agent fail to retrieve evidence, or to operationalize what it has?

The two are usually reported together as "grounding is hard", which is not
actionable: fixing retrieval and fixing formalization call for different methods.
Separating them needs a conditional::

    P(specification is adequate | the facts the predicate needs were retrieved)

If that stays low, the agent is holding the evidence and still failing to turn it
into a constraint, and better retrieval cannot help.

Two measurement choices matter.

*Adequacy, not exact match.* Whether the predicted spec matches the gold spec
token for token is the wrong question: candidate pools make many predicates
redundant, so a spec can differ from gold and still select a valid set. This
script instead asks whether the predicted spec *induces* a gold-valid solution,
by handing it to the deterministic solver and checking the result against the
gold spec. That is causal, and it is computed offline from the recorded
``predicted_spec``, so it needs no extra API calls and no separate hybrid run.

*Per-predicate evidence, not per-task.* Source-level coverage saturates at 1.0 and
the task-level fact score scores the history with a single bit. A predicate like
``exclude_read_authors`` needs the authors of the history items, so the relevant
quantity is how much of the history the agent resolved to metadata. That comes
from :func:`mosaicrec.diagnostics.predicate_evidence`.

Usage::

    python scripts/analyze_evidence_grounding.py \
        --suite-dir results/cross_source_expanded \
        --out reports/evidence_grounding.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.diagnostics import HISTORY_DERIVED_PREDICATES  # noqa: E402
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def spec_is_adequate(
    predicted: Dict[str, Any],
    gold: Dict[str, Any],
    pool: List[str],
    get_meta,
    solver: ConstrainedSetSolver,
) -> Optional[bool]:
    """Would acting on the predicted spec have produced a gold-valid set?

    Solves the pool under the predicted spec, then grades that set against the
    gold spec. This isolates the cost of a wrong spec from the cost of a weak
    constructor, because the constructor here is exact.
    """
    if not predicted:
        return None
    pred_spec = ConstraintSpec.from_dict(predicted)
    gold_spec = ConstraintSpec.from_dict(gold)
    k = gold_spec.target_size or pred_spec.target_size
    chosen = solver.solve(pool, pred_spec, get_meta, k)
    if not chosen:
        return False
    report = evaluate_set(chosen, {i: get_meta(i) for i in chosen}, gold_spec)
    return bool(report["overall_pass"])


def analyze_run(
    per_task: List[Dict[str, Any]],
    examples: Dict[str, Dict[str, Any]],
    get_meta,
    solver: ConstrainedSetSolver,
    complete_threshold: float,
    solver_backed: bool = False,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for row in per_task:
        task_id = row.get("task_id")
        ex = examples.get(task_id)
        if ex is None:
            continue
        gold = ex["constraints"]
        predicted = row.get("predicted_spec") or {}

        # Suites written before the per-predicate measure existed leave this
        # empty; their history-resolution slice is simply reported as absent.
        evidence = row.get("predicate_evidence") or {}

        rows.append(
            {
                "task_id": task_id,
                "adequate": spec_is_adequate(
                    predicted, gold, ex["task"]["candidate_list"], get_meta, solver
                ),
                "intent_exact": bool((row.get("parser_diagnosis") or {}).get("intent_exact")),
                "csr": 1.0 if row.get("constraint_overall_pass") else 0.0,
                "history_meta_coverage": evidence.get("history_meta_coverage"),
                "entities_resolved": evidence.get("entities_resolved"),
                "operationalized": evidence.get("operationalized"),
                "evidence_complete": evidence.get("evidence_complete"),
                "fact_completeness": row.get("fact_evidence_completeness"),
                "source_coverage": row.get("evidence_coverage"),
                "wrong_predicates": list(
                    (row.get("parser_diagnosis") or {}).get(
                        "missing_or_incorrect_predicates", []
                    )
                ),
                "gold": gold,
            }
        )

    def slice_stats(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        adequate = [1.0 if r["adequate"] else 0.0 for r in subset if r["adequate"] is not None]
        op = [r["operationalized"] for r in subset if r["operationalized"] is not None]
        return {
            "n": len(subset),
            "spec_adequacy": _mean(adequate),
            "intent_exact": _mean([1.0 if r["intent_exact"] else 0.0 for r in subset]),
            "csr": _mean([r["csr"] for r in subset]),
            "operationalized": _mean(op),
        }

    def has_complete(row: Dict[str, Any], key: str) -> bool:
        value = row.get(key)
        return value is not None and value >= complete_threshold

    slices = {
        "all tasks": slice_stats(rows),
        "source coverage complete": slice_stats(
            [r for r in rows if has_complete(r, "source_coverage")]
        ),
        # Meaningless for solver-backed agents: the emitted set is chosen by the
        # solver, while the recorded evidence comes from the parser's tool calls,
        # so "metadata fetched for every emitted item" measures nothing.
        **(
            {}
            if solver_backed
            else {
                "task fact evidence complete": slice_stats(
                    [r for r in rows if has_complete(r, "fact_completeness")]
                )
            }
        ),
        "history resolved to metadata": slice_stats(
            [r for r in rows if has_complete(r, "history_meta_coverage")]
        ),
        # The load-bearing conditional: source reached and entities resolved for
        # every active predicate, so nothing is left for retrieval to explain.
        # Folds in emitted-item coverage, so it is suppressed for solver-backed
        # runs for the same reason as the fact-completeness slice.
        **(
            {}
            if solver_backed
            else {
                "all evidence layers complete": slice_stats(
                    [r for r in rows if r.get("evidence_complete")]
                )
            }
        ),
    }

    # Which predicates are still wrong when the evidence was there?
    complete_rows = [
        r
        for r in rows
        if has_complete(r, "history_meta_coverage")
        or (not solver_backed and has_complete(r, "fact_completeness"))
    ] or rows
    wrong = Counter()
    active = Counter()
    for r in complete_rows:
        spec = ConstraintSpec.from_dict(r["gold"])
        for entry in spec.source_annotated_constraints():
            active[entry["predicate"]] += 1
        for predicate in r["wrong_predicates"]:
            wrong[predicate] += 1

    predicate_rows = [
        {
            "predicate": p,
            "wrong": wrong[p],
            "active": active.get(p, 0),
            "error_rate": wrong[p] / active[p] if active.get(p) else None,
            "history_derived": p in HISTORY_DERIVED_PREDICATES,
        }
        for p in sorted(set(wrong) | set(active))
        if active.get(p)
    ]
    predicate_rows.sort(key=lambda r: -(r["error_rate"] or 0))

    coverage_values = [
        r["history_meta_coverage"] for r in rows if r["history_meta_coverage"] is not None
    ]
    return {
        "num_tasks": len(rows),
        "slices": slices,
        "predicates": predicate_rows,
        "mean_history_meta_coverage": _mean(coverage_values),
        "num_with_coverage": len(coverage_values),
    }


def format_report(results: Dict[str, Dict[str, Any]], suite: str, threshold: float) -> str:
    lines: List[str] = []
    lines.append("# Evidence Acquisition versus Evidence Operationalization")
    lines.append("")
    lines.append(
        f"Suite `{suite}`. Specification adequacy is measured causally: the "
        "predicted spec is handed to the exact solver and the resulting set is "
        "graded against the gold spec, so a spec only counts as wrong when acting "
        "on it would actually have cost the task. Evidence slices use a "
        f"completeness threshold of {threshold:.2f}."
    )
    lines.append("")

    for run_name, res in results.items():
        lines.append(f"## {run_name}")
        lines.append("")
        lines.append(f"- Tasks: {res['num_tasks']}")
        cov = res["mean_history_meta_coverage"]
        if cov is not None:
            lines.append(
                f"- Mean share of history resolved to metadata: {cov:.3f} "
                f"({res['num_with_coverage']} tasks with a trace)"
            )
        lines.append("")
        lines.append("### Conditioning on evidence")
        lines.append("")
        for label, stats in res["slices"].items():
            if not stats["n"]:
                lines.append(f"- {label}: no tasks")
                continue
            adequacy = stats["spec_adequacy"]
            adequacy_txt = f"{adequacy:.3f}" if adequacy is not None else "n/a"
            op = stats.get("operationalized")
            op_txt = f", operationalized {op:.3f}" if op is not None else ""
            lines.append(
                f"- {label} (n={stats['n']}): spec adequacy {adequacy_txt}, "
                f"intent-exact {stats['intent_exact']:.3f}, CSR {stats['csr']:.3f}"
                f"{op_txt}"
            )
        lines.append("")
        lines.append(
            "If conditioning on evidence barely moves spec adequacy, the failure is "
            "not retrieval: the agent held the facts and still did not turn them "
            "into a usable constraint."
        )
        lines.append("")
        lines.append("### Predicate error rates given evidence")
        lines.append("")
        for row in res["predicates"]:
            marker = " (history-derived)" if row["history_derived"] else ""
            rate = row["error_rate"]
            lines.append(
                f"- `{row['predicate']}`{marker}: {row['wrong']}/{row['active']} "
                f"wrong ({rate:.3f})"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    get_meta = lambda i: normalize_item(cache.get_item(item_id=i))  # noqa: E731
    solver = ConstrainedSetSolver()

    examples = {
        ex["task"]["task_id"]: ex
        for ex in load_examples(args.split_dir, args.limit, args.partition)
    }
    if not examples:
        raise SystemExit(f"No tasks found under {args.split_dir}")

    results: Dict[str, Dict[str, Any]] = {}
    for path in sorted(args.suite_dir.glob("*.json")):
        if path.name.endswith(".preds.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        per_task = data.get("per_task") or []
        if not any(row.get("predicted_spec") for row in per_task):
            continue  # deterministic agents never predict a spec
        res = analyze_run(
            per_task,
            examples,
            get_meta,
            solver,
            args.threshold,
            solver_backed="solver" in path.stem or "hybrid" in path.stem,
        )
        if res["num_tasks"]:
            results[path.stem] = res
            slices = res["slices"]
            base = slices["all tasks"]["spec_adequacy"]
            cond = slices["history resolved to metadata"]["spec_adequacy"]
            print(
                f"{path.stem}: spec adequacy {base if base is None else f'{base:.3f}'} "
                f"-> {cond if cond is None else f'{cond:.3f}'} when history is resolved"
            )

    if not results:
        raise SystemExit(
            f"No run in {args.suite_dir} recorded a predicted spec; this analysis "
            "needs an LLM run."
        )

    report = format_report(results, args.suite_dir.name, args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {args.out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--suite-dir", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "goodreads")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--partition", default="dev")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports" / "evidence_grounding.md"
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
