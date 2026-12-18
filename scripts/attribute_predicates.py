"""Attribute task failure to individual predicates by substitution.

Counting how often each predicate is predicted incorrectly says nothing about
whether those mistakes matter. A wrong ``exclude_read_items`` list may leave the
answer unchanged because no excluded item was competitive, while a single wrong
``max_per_genre`` can make every set invalid. Both look the same in a table of
per-predicate accuracy.

Two substitutions separate them, and both are graded the way the benchmark
grades anything else: hand the spec to the exact solver, then score the set it
returns against the gold spec.

- **Sufficient** -- start from the gold spec and replace one predicate with the
  agent's value. If the result no longer passes, that one mistake is enough to
  lose the task on its own.
- **Necessary** -- start from the agent's spec and restore one predicate to its
  gold value. If the result now passes, repairing that predicate alone is enough
  to recover the task.

A predicate that is often wrong but rarely sufficient is a reporting artifact. A
predicate that is both is where the errors actually come from. Necessity is
computed only over tasks the agent lost, since there is nothing to recover on a
task it already won.

No model calls: every judgement comes from the solver.

Usage::

    python scripts/attribute_predicates.py \
        --suite-dir results/main_test200 \
        --run predicted-spec__llm \
        --partition test --limit 200 \
        --out reports/predicate_attribution.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import PREDICATE_META, ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402
from mosaicrec.spec_eval import values_equal  # noqa: E402

# ``target_size`` states the task rather than constraining the answer: the
# harness asks for a set of that size regardless of what the agent predicted,
# so substituting it measures the harness, not the agent.
STRUCTURAL = {"target_size"}

ABSENT = ConstraintSpec().to_dict()


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval, so a 3/3 rate is not reported as certainty."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def passes(
    spec_data: Dict[str, Any],
    gold_data: Dict[str, Any],
    pool: List[str],
    get_meta,
    solver: ConstrainedSetSolver,
) -> bool:
    """Solve the pool under ``spec_data`` and grade the result against gold."""
    spec = ConstraintSpec.from_dict(spec_data)
    gold = ConstraintSpec.from_dict(gold_data)
    k = gold.target_size or spec.target_size
    chosen = solver.solve(pool, spec, get_meta, k)
    if not chosen:
        return False
    return bool(
        evaluate_set(chosen, {i: get_meta(i) for i in chosen}, gold)["overall_pass"]
    )


def differing_predicates(gold: Dict[str, Any], pred: Dict[str, Any]) -> List[str]:
    """Predicates whose predicted value says something other than the gold one."""
    out = []
    for field in PREDICATE_META:
        if field in STRUCTURAL:
            continue
        gv, pv = gold.get(field, ABSENT[field]), pred.get(field, ABSENT[field])
        if not values_equal(field, gv, pv):
            out.append(field)
    return out


def analyze(
    per_task: List[Dict[str, Any]],
    examples: Dict[str, Dict[str, Any]],
    get_meta,
    solver: ConstrainedSetSolver,
) -> Dict[str, Any]:
    stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"wrong": 0, "sufficient": 0, "repairable_of_failed": 0, "failed": 0}
    )
    n_tasks = 0
    n_failed = 0
    single_fault_recoveries = 0

    for row in per_task:
        ex = examples.get(row.get("task_id"))
        if ex is None:
            continue
        predicted = row.get("predicted_spec")
        if not predicted:
            continue
        gold = ex["constraints"]
        pool = ex["task"]["candidate_list"]
        n_tasks += 1

        # Baseline: acting on the agent's whole spec with an exact constructor.
        baseline_ok = passes(predicted, gold, pool, get_meta, solver)
        n_failed += 0 if baseline_ok else 1

        wrong = differing_predicates(gold, predicted)
        recovered_here = False
        for field in wrong:
            entry = stats[field]
            entry["wrong"] += 1

            corrupted = dict(gold)
            corrupted[field] = predicted.get(field, ABSENT[field])
            if not passes(corrupted, gold, pool, get_meta, solver):
                entry["sufficient"] += 1

            if not baseline_ok:
                entry["failed"] += 1
                repaired = dict(predicted)
                repaired[field] = gold.get(field, ABSENT[field])
                if passes(repaired, gold, pool, get_meta, solver):
                    entry["repairable_of_failed"] += 1
                    recovered_here = True
        if recovered_here:
            single_fault_recoveries += 1

    rows = []
    for field, entry in stats.items():
        wrong, suff = entry["wrong"], entry["sufficient"]
        failed, rep = entry["failed"], entry["repairable_of_failed"]
        rows.append(
            {
                "predicate": field,
                "family": PREDICATE_META[field]["family"],
                "scope": PREDICATE_META[field]["scope"],
                "wrong": wrong,
                "sufficiency": suff / wrong if wrong else 0.0,
                "sufficiency_ci": _wilson(suff, wrong),
                "n_failed": failed,
                "necessity": rep / failed if failed else None,
                "necessity_ci": _wilson(rep, failed) if failed else None,
            }
        )
    rows.sort(key=lambda r: (-r["sufficiency"] * r["wrong"], -r["wrong"]))
    return {
        "n_tasks": n_tasks,
        "n_failed": n_failed,
        "single_fault_recoveries": single_fault_recoveries,
        "rows": rows,
    }


def render(run_name: str, result: Dict[str, Any]) -> str:
    n, failed = result["n_tasks"], result["n_failed"]
    recov = result["single_fault_recoveries"]
    lines = [
        f"## Predicate attribution — `{run_name}`",
        "",
        f"Tasks with a predicted spec: {n}. Lost when that spec is handed to the "
        f"exact solver: {failed}.",
        "",
        "*Wrong* counts tasks where the predicted value differs from gold. "
        "*Sufficiency* is the share of those where injecting the wrong value into "
        "an otherwise perfect spec loses the task on its own. *Necessity* is the "
        "share of lost tasks where restoring this one predicate wins it back. "
        "Brackets are 95% Wilson intervals.",
        "",
        "| Predicate | Family | Scope | Wrong | Sufficiency | Lost | Necessity |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in result["rows"]:
        s_lo, s_hi = r["sufficiency_ci"]
        suff = f"{r['sufficiency']:.2f} [{s_lo:.2f}, {s_hi:.2f}]"
        if r["necessity"] is None:
            nec = "--"
        else:
            n_lo, n_hi = r["necessity_ci"]
            nec = f"{r['necessity']:.2f} [{n_lo:.2f}, {n_hi:.2f}]"
        lines.append(
            f"| `{r['predicate']}` | {r['family']} | {r['scope']} | {r['wrong']} "
            f"| {suff} | {r['n_failed']} | {nec} |"
        )

    share = recov / failed if failed else 0.0
    lines += [
        "",
        f"On {recov} of the {failed} lost tasks ({share:.0%}) some single predicate "
        "is enough to recover the task by itself; the rest need at least two "
        "corrections, so their failures cannot be charged to one predicate.",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=True)
    p.add_argument("--run", action="append", required=True, help="run name; repeatable")
    p.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "goodreads")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--partition", default="test")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    meta_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def get_meta(item_id: str) -> Optional[Dict[str, Any]]:
        if item_id not in meta_cache:
            meta_cache[item_id] = normalize_item(cache.get_item(item_id=item_id))
        return meta_cache[item_id]

    examples = {
        ex["task"]["task_id"]: ex
        for ex in load_examples(args.split_dir, limit=args.limit, partition=args.partition)
    }
    solver = ConstrainedSetSolver()

    sections = []
    for run_name in args.run:
        path = args.suite_dir / f"{run_name}.json"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        result = analyze(data.get("per_task") or [], examples, get_meta, solver)
        if not result["n_tasks"]:
            print(f"[skip] {run_name}: no predicted specs recorded")
            continue
        sections.append(render(run_name, result))
        print(sections[-1])
        print()

    if args.out and sections:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# Which predicate errors actually cost tasks\n\n"
            "Produced by `scripts/attribute_predicates.py`. Every judgement is a "
            "solver run, so the numbers use the same definition of success as the "
            "main results.\n\n"
        )
        args.out.write_text(header + "\n\n".join(sections) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
