#!/usr/bin/env python3
"""Measure how much work an agent spends per task as construction gets harder.

The difficulty probes lowered solution density by two orders of magnitude
without costing the strongest model a single task. Density is the quantity a
*blind searcher* faces, so it only predicts difficulty for an agent that
samples. This script tests whether the agent samples at all, by joining
per-task solution density against what the rollout actually cost: how many
constraint checks it issued, whether its first proposed set already passed,
and how many completion tokens it spent.

An agent that searches spends more on a sparser instance. An agent that
constructs directly spends the same. The second reading means no probe built
on density can move the cell, and the axis has to change.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mosaicrec.constraints import evaluate_set, item_satisfies  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402

# Each row pairs a split with a gold-spec rollout over that same split, so the
# density of an instance and the effort spent on it come from one task id.
CELLS = [
    {
        "name": "frozen",
        "split": "data/goodreads",
        "axis": "published difficulty",
        "runs": {
            "sol": "results/v2/sol_test900/gold-spec__llm.json",
            "gpt-4o": "results/main_test900/gold-spec__llm.json",
            "gpt-4o-mini": "results/mini_test900/gold-spec__llm.json",
        },
    },
    {
        "name": "frozen-products",
        "split": "data/amazon",
        "axis": "published difficulty, second domain",
        "runs": {"sol": "results/amazon_sol_test900/gold-spec__llm.json"},
    },
    {
        "name": "enlarged-search-space",
        "split": "data/probe_hard",
        "axis": "pool 60->200, k up to 12",
        "runs": {"sol": "results/probe_hard_sol/gold-spec__llm.json"},
    },
    {
        "name": "competing-families",
        "split": "data/probe_tension",
        "axis": "diversity and long_tail both binding on every task",
        "runs": {"sol": "results/probe_tension_sol/gold-spec__llm.json"},
    },
    {
        "name": "enlarged-set-size",
        "split": "data/probe_bigk",
        "axis": "k 4->25, pool 250, thresholds fitted to an extremal witness",
        "runs": {"sol": "results/probe_bigk_sol/gold-spec__llm.json"},
    },
    {
        "name": "scarce-pool",
        "split": "data/probe_tightpool",
        "axis": "k=20 against a pool of 120, so early picks are near-forced",
        "runs": {"sol": "results/probe_tightpool_sol/gold-spec__llm.json"},
    },
    {
        "name": "numeric-aggregate",
        "split": "data/probe_budget",
        "axis": "summed ratings_count must land in a +-2% window (subset-sum)",
        "runs": {"sol": "results/probe_budget_sol/gold-spec__llm.json"},
    },
    {
        # Same instances as enlarged-search-space, with the exact verifier
        # withheld, to separate "the model constructs correctly" from "the
        # model gets a free check before it commits".
        "name": "enlarged-search-space/no-verifier",
        "split": "data/probe_hard",
        "axis": "probe_hard with check_constraints removed",
        "runs": {"sol": "results/probe_hard_sol_nocheck/gold-spec__llm.json"},
    },
]


def task_densities(
    split_dir: Path, trials: int, limit: Optional[int]
) -> Dict[str, Dict[str, float]]:
    """Per-task solution density, keyed by task id.

    Same estimator as ``summarize_difficulty_probes.py`` but retained per task
    rather than aggregated, because the question here is a correlation.
    """
    store = FrozenItemStore.load(split_dir)
    if store is None:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    task_files = sorted(glob.glob(str(split_dir / "tasks" / "*.json")))
    if limit is not None:
        task_files = task_files[:limit]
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
        entry = {
            "target_size": float(size),
            "pool_size": float(len(pool)),
            "item_valid": float(len(valid)),
        }
        if len(valid) < size:
            entry["density"] = 0.0
            out[task["task_id"]] = entry
            continue
        rng = random.Random(0)
        hits = 0
        for _ in range(trials):
            chosen = rng.sample(valid, size)
            report = evaluate_set(
                chosen, {i: meta[i] for i in chosen}, spec, candidate_list=pool
            )
            if report["overall_pass"]:
                hits += 1
        entry["density"] = hits / trials
        out[task["task_id"]] = entry
    return out


def _first_check_passed(task: Dict[str, Any]) -> Optional[bool]:
    checks = task.get("self_checks") or []
    if not checks:
        return None
    report = checks[0].get("report") or {}
    return bool(report.get("overall_pass"))


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def effort_profile(
    run_path: Path, densities: Dict[str, Dict[str, float]]
) -> Optional[Dict[str, Any]]:
    if not run_path.exists():
        return None
    data = json.loads(run_path.read_text(encoding="utf-8"))
    checks: List[float] = []
    tokens: List[float] = []
    passes: List[float] = []
    first_ok: List[float] = []
    paired_density: List[float] = []
    paired_checks: List[float] = []
    paired_tokens: List[float] = []
    for task in data["per_task"]:
        n_checks = float(len(task.get("self_checks") or []))
        n_tokens = float((task.get("usage") or {}).get("completion_tokens") or 0)
        checks.append(n_checks)
        tokens.append(n_tokens)
        passes.append(1.0 if task.get("constraint_overall_pass") else 0.0)
        fc = _first_check_passed(task)
        if fc is not None:
            first_ok.append(1.0 if fc else 0.0)
        entry = densities.get(task["task_id"])
        if entry is not None:
            paired_density.append(entry["density"])
            paired_checks.append(n_checks)
            paired_tokens.append(n_tokens)
    return {
        "tasks": len(data["per_task"]),
        "csr": statistics.fmean(passes) if passes else None,
        "checks_mean": statistics.fmean(checks) if checks else None,
        "checks_median": statistics.median(checks) if checks else None,
        "checks_max": max(checks) if checks else None,
        "retry_rate": (
            statistics.fmean([1.0 if c > 1 else 0.0 for c in checks]) if checks else None
        ),
        "first_check_pass_rate": statistics.fmean(first_ok) if first_ok else None,
        "completion_tokens_mean": statistics.fmean(tokens) if tokens else None,
        "completion_tokens_median": statistics.median(tokens) if tokens else None,
        "paired_tasks": len(paired_density),
        "corr_density_checks": _pearson(paired_density, paired_checks),
        "corr_density_tokens": _pearson(paired_density, paired_tokens),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--trials",
        type=int,
        default=20000,
        help="Monte Carlo trials per task for the density estimate.",
    )
    ap.add_argument(
        "--density-tasks",
        type=int,
        default=60,
        help="Tasks per split to estimate density for; the rest are effort-only.",
    )
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports/construction_effort.json"
    )
    args = ap.parse_args()

    rows = []
    for cell in CELLS:
        split = REPO_ROOT / cell["split"]
        densities = task_densities(split, args.trials, args.density_tasks)
        values = [d["density"] for d in densities.values()]
        for model, run in cell["runs"].items():
            profile = effort_profile(REPO_ROOT / run, densities)
            if profile is None:
                continue
            rows.append(
                {
                    "cell": cell["name"],
                    "axis": cell["axis"],
                    "model": model,
                    "median_density": statistics.median(values) if values else None,
                    "median_target_size": (
                        statistics.median([d["target_size"] for d in densities.values()])
                        if densities
                        else None
                    ),
                    **profile,
                }
            )

    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    header = (
        f"{'cell':<34}{'model':<13}{'density':>9}{'K':>4}"
        f"{'CSR':>7}{'checks':>8}{'retry':>7}{'1st-ok':>8}{'tokens':>8}{'r(d,tok)':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:

        def fmt(value: Any, spec: str) -> str:
            return "  n/a" if value is None else format(value, spec)

        print(
            f"{row['cell']:<34}{row['model']:<13}"
            f"{fmt(row['median_density'], '9.4f')}"
            f"{fmt(row['median_target_size'], '4.0f')}"
            f"{fmt(row['csr'], '7.3f')}"
            f"{fmt(row['checks_mean'], '8.2f')}"
            f"{fmt(row['retry_rate'], '7.3f')}"
            f"{fmt(row['first_check_pass_rate'], '8.3f')}"
            f"{fmt(row['completion_tokens_median'], '8.0f')}"
            f"{fmt(row['corr_density_tokens'], '10.3f')}"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
