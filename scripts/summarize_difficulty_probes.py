#!/usr/bin/env python3
"""Record what happens to each agent when the construction task is made harder.

The strongest model satisfies every task in the gold-specification cell, which
raises the question of whether that cell is saturated because set construction
is solved or because these instances are easy. Two probe splits answer it by
making construction harder along independent axes and re-running the cell.

Solution density is the fraction of random k-subsets of the item-level-valid
candidates that satisfy every set-level predicate, estimated by Monte Carlo. It
is the quantity a blind searcher is up against, and it is what separates the
probes from the frozen split.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mosaicrec.constraints import evaluate_set, item_satisfies  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402

PROBES = [
    {
        "name": "frozen",
        "split": "data/goodreads",
        "axis": "published difficulty",
        "sol_run": "results/v2/sol_test900/gold-spec__llm.json",
        "search_run": "results/main_test900/gold-spec__verifier-search500.json",
    },
    {
        # Not a probe. Carried here so the density of the second domain is
        # measured the same way as everything it gets compared against.
        "name": "frozen-products",
        "split": "data/amazon",
        "axis": "published difficulty, second domain",
        "sol_run": "results/amazon_sol_test900/gold-spec__llm.json",
        "search_run": (
            "results/amazon_deterministic_test900/gold-spec__verifier-search500.json"
        ),
    },
    {
        "name": "enlarged-search-space",
        "split": "data/probe_hard",
        "axis": "pool 60->200, k up to 12",
        "sol_run": "results/probe_hard_sol/gold-spec__llm.json",
        "search_run": "results/probe_hard/gold-spec__verifier-search500.json",
    },
    {
        "name": "competing-families",
        "split": "data/probe_tension",
        "axis": "diversity and long_tail both binding on every task",
        "sol_run": "results/probe_tension_sol/gold-spec__llm.json",
        "search_run": "results/probe_tension/gold-spec__verifier-search500.json",
    },
    {
        "name": "enlarged-set-size",
        "split": "data/probe_bigk",
        "axis": "k 4->25, pool 250, thresholds fitted to an extremal witness",
        "sol_run": "results/probe_bigk_sol/gold-spec__llm.json",
        "search_run": "results/probe_bigk/gold-spec__verifier-search500.json",
    },
    {
        "name": "scarce-pool",
        "split": "data/probe_tightpool",
        "axis": "k=20 against a pool of 120, so early picks are near-forced",
        "sol_run": "results/probe_tightpool_sol/gold-spec__llm.json",
        "search_run": "results/probe_tightpool/gold-spec__verifier-search500.json",
    },
    {
        "name": "numeric-aggregate",
        "split": "data/probe_budget",
        "axis": "summed ratings_count must land in a +-2% window (subset-sum)",
        "sol_run": "results/probe_budget_sol/gold-spec__llm.json",
        "search_run": "results/probe_budget/gold-spec__verifier-search500.json",
    },
]


def solution_density(
    split_dir: Path, sample_tasks: int, trials: int
) -> Optional[Dict[str, float]]:
    store = FrozenItemStore.load(split_dir)
    if store is None:
        return None
    densities: List[float] = []
    task_files = sorted(glob.glob(str(split_dir / "tasks" / "*.json")))[:sample_tasks]
    for path in task_files:
        task = json.loads(Path(path).read_text(encoding="utf-8"))
        index = task["task_id"].rsplit("_", 1)[-1]
        matches = glob.glob(str(split_dir / "constraints" / f"*_{index}.json"))
        if not matches:
            continue
        spec = ConstraintSpec.from_dict(
            json.loads(Path(matches[0]).read_text(encoding="utf-8"))
        )
        pool = task["candidate_list"]
        size = spec.target_size or task["target_size"]
        meta = {i: store.get(i) for i in pool}
        valid = [i for i in pool if item_satisfies(meta[i], spec)]
        if len(valid) < size:
            densities.append(0.0)
            continue
        # Seeded per split so the estimate is stable across runs.
        rng = random.Random(0)
        hits = 0
        for _ in range(trials):
            chosen = rng.sample(valid, size)
            report = evaluate_set(
                chosen, {i: meta[i] for i in chosen}, spec, candidate_list=pool
            )
            if report["overall_pass"]:
                hits += 1
        densities.append(hits / trials)
    if not densities:
        return None
    densities.sort()
    return {
        "tasks_sampled": len(densities),
        "trials_per_task": trials,
        "median": densities[len(densities) // 2],
        "min": densities[0],
        "max": densities[-1],
    }


def _csr(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["summary"]["constraint"]["overall_pass_rate"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-tasks", type=int, default=25)
    ap.add_argument("--trials", type=int, default=200000)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports/difficulty_probes.json"
    )
    args = ap.parse_args()

    rows = []
    for probe in PROBES:
        split = REPO_ROOT / probe["split"]
        rows.append(
            {
                "probe": probe["name"],
                "axis": probe["axis"],
                "split_dir": probe["split"],
                "solution_density": solution_density(
                    split, args.sample_tasks, args.trials
                ),
                "csr_verifier_search_500": _csr(REPO_ROOT / probe["search_run"]),
                "csr_sol_gold_spec": _csr(REPO_ROOT / probe["sol_run"]),
            }
        )
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{'probe':<24}{'density':>10}{'search500':>11}{'sol gold':>10}")
    for row in rows:
        density = (row["solution_density"] or {}).get("median")
        print(
            f"{row['probe']:<24}"
            f"{density if density is None else round(density, 5):>10}"
            f"{row['csr_verifier_search_500']:>11.3f}"
            f"{row['csr_sol_gold_spec']:>10.3f}"
        )


if __name__ == "__main__":
    main()
