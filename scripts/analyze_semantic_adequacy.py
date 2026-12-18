#!/usr/bin/env python3
"""Run exact, constructor-independent specification adequacy analysis.

No model calls are made. Predicted specifications are loaded from an existing
hybrid run and checked with CP-SAT against the gold specification on the finite
candidate pool.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path[:0] = [str(REPO_ROOT), str(WORKSPACE_ROOT / "AgentRecBench")]

from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.semantic_adequacy import SemanticAdequacyChecker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data/goodreads")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--data-root", type=Path, default=WORKSPACE_ROOT / "AgentRecBench-data"
    )
    ap.add_argument("--run-json", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    store = FrozenItemStore.load(args.split_dir)
    if store is not None:
        meta = store.get
    else:
        from websocietysimulator.tools import CacheInteractionTool

        cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
        meta_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        def meta(item_id: str):
            if item_id not in meta_cache:
                meta_cache[item_id] = normalize_item(cache.get_item(item_id=item_id))
            return meta_cache[item_id]

    run = json.loads(args.run_json.read_text(encoding="utf-8"))
    records = {row["task_id"]: row for row in run["per_task"]}
    examples = load_examples(args.split_dir, args.limit, args.partition)

    rows = []
    classes: Counter = Counter()
    counterexample_predicates: Counter = Counter()
    ill_typed_predicates: Counter = Counter()
    t0 = time.time()

    for index, ex in enumerate(examples, 1):
        task = ex["task"]
        task_id = task["task_id"]
        record = records.get(task_id)
        if record is None:
            raise RuntimeError(f"{args.run_json} has no record for {task_id}")

        pred, ill_typed = ConstraintSpec.from_prediction(
            record.get("predicted_spec") or {}
        )
        ill_typed_predicates.update(ill_typed)
        # HybridSolverAgent injects the task size after parsing when the model
        # omits it. Reproduce the specification that was actually executed.
        if pred.target_size is None:
            pred.target_size = int(task["target_size"])
        gold = ConstraintSpec.from_dict(ex["constraints"])

        checker = SemanticAdequacyChecker(
            task["candidate_list"], meta, fallback_target_size=int(task["target_size"])
        )
        try:
            forward, reverse = checker.check_equivalence(pred, gold)
        except Exception as exc:
            raise RuntimeError(f"semantic check failed for {task_id}") from exc

        if not forward.satisfiable:
            label = "unsatisfiable"
        elif forward.sound:
            label = "sound"
        else:
            label = "unsound"
        equivalent = forward.sound and reverse.sound
        classes[label] += 1
        if forward.counterexample_predicate:
            counterexample_predicates[forward.counterexample_predicate.split(":")[0]] += 1

        rows.append(
            {
                "task_id": task_id,
                "classification": label,
                "satisfiable": forward.satisfiable,
                "sound": forward.sound,
                "complete": reverse.sound,
                "equivalent": equivalent,
                "ill_typed_predicates": ill_typed,
                "counterexample_predicate": forward.counterexample_predicate,
                "counterexample": forward.counterexample,
                "reverse_counterexample_predicate": reverse.counterexample_predicate,
                "observed_run_pass": bool(record["constraint_overall_pass"]),
                "parser_exact": bool(
                    (record.get("parser_diagnosis") or {}).get("exact")
                ),
            }
        )
        if index % 50 == 0:
            print(
                f"  {index}/{len(examples)} "
                f"sound={sum(r['sound'] for r in rows) / len(rows):.3f} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    n = len(rows)
    observed_csr = sum(r["observed_run_pass"] for r in rows) / n
    soundness = sum(r["sound"] for r in rows) / n
    equivalence = sum(r["equivalent"] for r in rows) / n
    lucky = sum(
        r["observed_run_pass"] and not r["sound"] for r in rows
    )
    unlucky = sum(
        (not r["observed_run_pass"]) and r["sound"] for r in rows
    )
    summary = {
        "model": args.model,
        "tasks": n,
        "observed_run_csr": observed_csr,
        "semantic_soundness": soundness,
        "semantic_equivalence": equivalence,
        "classification": dict(classes),
        "run_passes_despite_unsound_spec": lucky,
        "sound_specs_failed_by_run": unlucky,
        "counterexample_predicates": dict(counterexample_predicates.most_common()),
        "tasks_with_ill_typed_predicate": sum(
            1 for r in rows if r["ill_typed_predicates"]
        ),
        "ill_typed_predicates": dict(ill_typed_predicates.most_common()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload = {"summary": summary, "per_task": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
