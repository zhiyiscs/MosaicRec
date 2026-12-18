#!/usr/bin/env python3
"""Separate specification correctness from constructor luck.

Execution-grounded adequacy asks whether the set the exact constructor happens
to return for a predicted specification satisfies the gold specification. That
conflates two things: whether the specification is right, and which of its many
admissible sets this particular search order reached first. A predicted
specification that drops a constraint can still be scored adequate if the
constructor's tie-breaking avoids the dropped case by accident, and one that
admits a correct answer can be scored inadequate if the constructor reaches a
gold-invalid set instead.

This script measures that gap directly. For every task it walks the solution
space of the predicted specification rather than sampling one point from it,
and classifies the specification by a property the constructor cannot affect:

  sound         every admissible set satisfies the gold specification, so the
                task passes under *any* constructor
  ambiguous     both gold-valid and gold-invalid sets are admissible, so the
                outcome is decided by search order, not by the specification
  never valid   no admissible set satisfies the gold specification, so the task
                fails under any constructor
  unsatisfiable the predicted specification admits no set at all

It also re-runs the pipeline under randomized constructors to report how far
the headline rate can move when only the search order changes.

Usage::

    python scripts/constructor_sensitivity.py --limit 100
    python scripts/constructor_sensitivity.py --out reports/constructor_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path[:0] = [str(REPO_ROOT), str(WORKSPACE_ROOT / "AgentRecBench")]

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402


def classify(
    pool,
    pred_spec: ConstraintSpec,
    gold_spec: ConstraintSpec,
    meta,
    max_solutions: int,
    node_budget: int,
    seeds: int,
    probe_solutions: int,
):
    """Walk the predicted specification's solution space and label the task."""
    metas = {i: meta(i) for i in pool}

    def gold_ok(chosen) -> bool:
        return evaluate_set(
            chosen, {c: metas[c] for c in chosen}, gold_spec, candidate_list=pool
        )["overall_pass"]

    # What the paper currently reports: one set, from the default search order.
    deterministic = ConstrainedSetSolver(node_budget=node_budget).solve(
        pool, pred_spec, meta
    )
    det_pass = bool(deterministic) and gold_ok(deterministic)

    # Randomized constructors: same specification, different search order. The
    # first set each one reaches is what that constructor would have returned,
    # which gives the sensitivity band; the rest widen the counterexample hunt
    # into regions of the solution space the default order never reaches.
    seed_pass = []
    sampled = 0
    sampled_gold_valid = 0
    counterexample = not det_pass and bool(deterministic)
    for s in range(seeds):
        probe = ConstrainedSetSolver(
            node_budget=node_budget, rng=random.Random(s), random_order=True
        )
        first = None
        for sol in probe.iter_solutions(
            pool, pred_spec, meta, max_solutions=probe_solutions
        ):
            ok = gold_ok(sol)
            sampled += 1
            sampled_gold_valid += ok
            if first is None:
                first = ok
            if not ok:
                counterexample = True
        seed_pass.append(bool(first))

    # Exhaustive walk of the solution space, capped.
    enumerated = 0
    gold_valid = 0
    solver = ConstrainedSetSolver(node_budget=node_budget)
    for sol in solver.iter_solutions(
        pool, pred_spec, meta, max_solutions=max_solutions
    ):
        enumerated += 1
        if gold_ok(sol):
            gold_valid += 1
        else:
            counterexample = True
    truncated = enumerated >= max_solutions

    if enumerated == 0:
        label = "unsatisfiable"
    elif counterexample and gold_valid == 0:
        label = "never valid"
    elif counterexample:
        label = "ambiguous"
    elif truncated:
        label = "sound (no counterexample)"
    else:
        label = "sound (proven)"

    return {
        "label": label,
        "deterministic_pass": det_pass,
        "seed_pass_rate": sum(seed_pass) / len(seed_pass) if seed_pass else None,
        "seed_pass": seed_pass,
        "enumerated": enumerated,
        "gold_valid": gold_valid,
        "truncated": truncated,
        "gold_valid_fraction": (gold_valid / enumerated) if enumerated else None,
        "randomly_sampled": sampled,
        "randomly_sampled_gold_valid": sampled_gold_valid,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data/goodreads")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--data-root", type=Path, default=WORKSPACE_ROOT / "AgentRecBench-data"
    )
    ap.add_argument(
        "--run-json",
        type=Path,
        default=REPO_ROOT / "results/main_test900/predicted-spec__solver.json",
        help="run whose stored predicted specifications are audited",
    )
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--max-solutions", type=int, default=2000)
    ap.add_argument(
        "--probe-solutions",
        type=int,
        default=25,
        help="solutions drawn per randomized constructor, to hunt counterexamples",
    )
    ap.add_argument("--node-budget", type=int, default=200000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    cached: Dict[str, Optional[Dict[str, Any]]] = {}

    def meta(item_id: str):
        if item_id not in cached:
            cached[item_id] = normalize_item(cache.get_item(item_id=item_id))
        return cached[item_id]

    run = json.loads(args.run_json.read_text(encoding="utf-8"))
    predicted = {t["task_id"]: t for t in run["per_task"]}

    examples = load_examples(args.split_dir, args.limit, args.partition)
    labels: Counter = Counter()
    rows = []
    seed_totals = [0] * args.seeds
    det_total = 0
    t0 = time.time()

    for n, ex in enumerate(examples, 1):
        tid = ex["task"]["task_id"]
        rec = predicted.get(tid)
        if rec is None:
            continue
        pool = list(ex["task"]["candidate_list"])
        gold = ConstraintSpec.from_dict(ex["constraints"])
        pred = ConstraintSpec.from_dict(rec["predicted_spec"] or {})
        out = classify(
            pool, pred, gold, meta,
            args.max_solutions, args.node_budget, args.seeds,
            args.probe_solutions,
        )
        out["task_id"] = tid
        out["spec_exact"] = bool((rec.get("parser_diagnosis") or {}).get("exact"))
        out["reported_pass"] = bool(rec["constraint_overall_pass"])
        labels[out["label"]] += 1
        det_total += out["deterministic_pass"]
        for i, ok in enumerate(out["seed_pass"]):
            seed_totals[i] += ok
        rows.append(out)
        if n % 25 == 0:
            print(f"  {n}/{len(examples)} ({time.time()-t0:.0f}s)", flush=True)

    n = len(rows)
    seed_rates = [c / n for c in seed_totals]
    det_rate = det_total / n

    passed = [r for r in rows if r["deterministic_pass"]]
    failed = [r for r in rows if not r["deterministic_pass"]]
    lucky = [r for r in passed if r["label"] == "ambiguous"]
    unlucky = [r for r in failed if r["label"] == "ambiguous"]
    robust = [r for r in passed if r["label"].startswith("sound")]

    summary = {
        "tasks": n,
        "deterministic_adequacy": det_rate,
        "randomized_adequacy": {
            "seeds": args.seeds,
            "min": min(seed_rates),
            "max": max(seed_rates),
            "mean": sum(seed_rates) / len(seed_rates),
            "spread": max(seed_rates) - min(seed_rates),
        },
        "labels": dict(labels),
        "passes_that_are_constructor_independent": len(robust) / len(passed) if passed else None,
        "passes_that_depend_on_search_order": len(lucky) / len(passed) if passed else None,
        "failures_that_a_luckier_order_could_pass": len(unlucky) / len(failed) if failed else None,
        "mean_gold_valid_fraction": (
            sum(r["gold_valid_fraction"] for r in rows if r["gold_valid_fraction"] is not None)
            / max(1, sum(1 for r in rows if r["gold_valid_fraction"] is not None))
        ),
        "truncated_enumerations": sum(1 for r in rows if r["truncated"]),
        "sets_examined": sum(r["enumerated"] + r["randomly_sampled"] for r in rows),
        "by_spec_exact": {
            str(flag): dict(Counter(r["label"] for r in rows if r["spec_exact"] == flag))
            for flag in (True, False)
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "per_task": rows}, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
