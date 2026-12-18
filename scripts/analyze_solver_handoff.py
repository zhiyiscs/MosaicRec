#!/usr/bin/env python3
"""Replay an end-to-end agent's own specification through the exact solver.

The natural response to a saturated construction cell is: have the model induce
a specification, then hand that specification to a solver. Comparing separate
hybrid and end-to-end rollouts does not identify that intervention because the
two rollouts may induce different specifications. This script performs the
strict counterfactual instead:

1. take the specification cached by an end-to-end rollout;
2. execute that *same object* with the benchmark solver;
3. compare the solver's set with the set produced by the original rollout.

The comparison is paired task by task and is additionally stratified by exact
semantic soundness of the cached specification. McNemar's exact test uses only
the discordant pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.semantic_adequacy import SemanticAdequacyChecker  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402


CASES = [
    {
        "domain": "goodreads",
        "model": "GPT-5.6-sol",
        "split": "data/goodreads",
        "e2e": "results/v2/sol_test900/predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_sol_e2e.json",
    },
    {
        "domain": "amazon",
        "model": "GPT-5.6-sol",
        "split": "data/amazon",
        "e2e": "results/amazon_sol_test900/predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_amazon_sol_e2e.json",
    },
    {
        "domain": "goodreads",
        "model": "GPT-4o",
        "split": "data/goodreads",
        "e2e": "results/main_test900/predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_gpt4o_e2e.json",
    },
    {
        "domain": "goodreads",
        "model": "GPT-4o-mini",
        "split": "data/goodreads",
        "e2e": "results/mini_test900/predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_gpt4o_mini_e2e.json",
    },
    {
        "domain": "goodreads",
        "model": "Qwen3-32B",
        "split": "data/goodreads",
        "e2e": "results/qwen3_32b_tracks_test900/qwen3-32b__predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_qwen3_32b_e2e.json",
    },
    {
        "domain": "goodreads",
        "model": "Gemma 4 31B",
        "split": "data/goodreads",
        "e2e": "results/gemma4_31b_tracks_test900/gemma4-31b__predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_gemma4_31b_e2e.json",
    },
    {
        "domain": "amazon",
        "model": "Qwen3-32B",
        "split": "data/amazon",
        "e2e": "results/amazon_qwen3_32b_tracks_test900/"
        "qwen3-32b__predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_amazon_qwen3_32b_e2e.json",
    },
    {
        "domain": "amazon",
        "model": "Gemma 4 31B",
        "split": "data/amazon",
        "e2e": "results/amazon_gemma4_31b_tracks_test900/"
        "gemma4-31b__predicted-spec__llm.json",
        "soundness": "reports/semantic_adequacy_amazon_gemma4_31b_e2e.json",
    },
]
DISPLAY_ORDER = {
    model: rank
    for rank, model in enumerate(
        ("Qwen3-32B", "Gemma 4 31B", "GPT-4o-mini", "GPT-4o", "GPT-5.6-sol")
    )
}


def mcnemar_exact(b: int, c: int) -> Optional[float]:
    """Two-sided exact binomial test over discordant pairs."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def tally(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    both = direct_only = solver_only = neither = 0
    for row in rows:
        direct = row["direct_pass"]
        solver = row["solver_pass"]
        if direct and solver:
            both += 1
        elif direct:
            direct_only += 1
        elif solver:
            solver_only += 1
        else:
            neither += 1
    n = len(rows)
    return {
        "tasks": n,
        "solver_csr": (both + solver_only) / n if n else None,
        "direct_csr": (both + direct_only) / n if n else None,
        "delta_direct_minus_solver": (direct_only - solver_only) / n if n else None,
        "both_pass": both,
        "only_direct_passes": direct_only,
        "only_solver_passes": solver_only,
        "neither_passes": neither,
        "solver_empty": sum(not row["solver_items"] for row in rows),
        "mcnemar_p": mcnemar_exact(direct_only, solver_only),
    }


def analyze(case: Dict[str, str], engine: str) -> Optional[Dict[str, Any]]:
    e2e_path = REPO_ROOT / case["e2e"]
    sound_path = REPO_ROOT / case["soundness"]
    split_dir = REPO_ROOT / case["split"]
    if not e2e_path.exists() or not sound_path.exists():
        return None

    examples = {
        ex["task"]["task_id"]: ex
        for ex in load_examples(split_dir, limit=None, partition="test")
    }
    store = FrozenItemStore.load(split_dir)
    if store is None:
        raise RuntimeError(f"{split_dir} has no frozen item store")

    run = json.loads(e2e_path.read_text(encoding="utf-8"))
    soundness = json.loads(sound_path.read_text(encoding="utf-8"))
    sound = {
        row["task_id"]: bool(row.get("sound"))
        for row in soundness["per_task"]
    }
    dfs_solver = ConstrainedSetSolver()
    replay: List[Dict[str, Any]] = []

    for row in run["per_task"]:
        task_id = row["task_id"]
        ex = examples.get(task_id)
        predicted = row.get("predicted_spec")
        if ex is None or not isinstance(predicted, dict):
            continue

        task = ex["task"]
        pool = task["candidate_list"]
        predicted = dict(predicted)
        predicted.setdefault("target_size", task["target_size"])
        spec = ConstraintSpec.from_dict(predicted)
        if engine == "cp-sat":
            # The same exact, unbounded compiler used to prove specification
            # soundness. This removes search-budget failure from the handoff.
            checker = SemanticAdequacyChecker(
                pool, store.get, fallback_target_size=task["target_size"]
            )
            solver_items = checker._solve(spec) or []
        else:
            # The benchmark's deployed deterministic constructor, retained as
            # an ablation because it carries a finite node budget.
            solver_items = dfs_solver.solve(
                pool, spec, store.get, task["target_size"]
            )

        gold = ConstraintSpec.from_dict(ex["constraints"])
        solver_report = evaluate_set(
            solver_items,
            {item_id: store.get(item_id) for item_id in solver_items},
            gold,
            candidate_list=pool,
        )
        replay.append(
            {
                "task_id": task_id,
                "sound": sound.get(task_id),
                "direct_pass": bool(row["constraint_overall_pass"]),
                "solver_pass": bool(solver_report["overall_pass"]),
                "solver_items": solver_items,
            }
        )

    result: Dict[str, Any] = {
        "domain": case["domain"],
        "model": case["model"],
        "same_spec_counterfactual": True,
        "solver_engine": engine,
        "overall": tally(replay),
        "sound_spec": tally([row for row in replay if row["sound"] is True]),
        "unsound_spec": tally([row for row in replay if row["sound"] is False]),
        "per_task": replay,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "solver_handoff.json",
    )
    parser.add_argument(
        "--engine",
        choices=("cp-sat", "dfs"),
        default="cp-sat",
        help="Exact CP-SAT (default) or the budgeted benchmark DFS constructor.",
    )
    args = parser.parse_args()

    # Result directories are not tracked, so a case whose inputs are absent
    # keeps the entry already in the report instead of dropping it.
    existing = {}
    if args.out.exists():
        existing = {
            (row["model"], row["domain"]): row
            for row in json.loads(args.out.read_text(encoding="utf-8"))
        }
    results = []
    for case in CASES:
        result = analyze(case, args.engine)
        if result is None:
            result = existing.get((case["model"], case["domain"]))
        if result is not None:
            results.append(result)
    results.sort(
        key=lambda row: (
            DISPLAY_ORDER.get(row["model"], len(DISPLAY_ORDER)),
            0 if row["domain"] == "goodreads" else 1,
        )
    )
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    header = (
        f"{'model':<13}{'domain':<11}{'slice':<14}{'n':>5}"
        f"{'solver':>9}{'direct':>9}{'delta':>8}"
        f"{'dir+':>6}{'sol+':>6}{'empty':>7}{'p':>11}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        for slice_name in ("overall", "sound_spec", "unsound_spec"):
            stats = result[slice_name]
            if not stats["tasks"]:
                continue
            p_value = stats["mcnemar_p"]
            p_text = "n/a" if p_value is None else f"{p_value:.2e}"
            print(
                f"{result['model']:<13}{result['domain']:<11}{slice_name:<14}"
                f"{stats['tasks']:>5}{stats['solver_csr']:>9.3f}"
                f"{stats['direct_csr']:>9.3f}"
                f"{stats['delta_direct_minus_solver']:>+8.3f}"
                f"{stats['only_direct_passes']:>6}"
                f"{stats['only_solver_passes']:>6}"
                f"{stats['solver_empty']:>7}{p_text:>11}"
            )
        print()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
