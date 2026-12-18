#!/usr/bin/env python3
"""Pair exact semantic adequacy with gold-spec construction results."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def bootstrap(values, reps=10000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    draws = []
    for _ in range(reps):
        draws.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    draws.sort()
    return draws[int(0.025 * reps)], draws[int(0.975 * reps)]


def summarize(label, semantic_path, construction_path):
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    construction = json.loads(construction_path.read_text(encoding="utf-8"))
    sound = {r["task_id"]: bool(r["sound"]) for r in semantic["per_task"]}
    built = {
        r["task_id"]: bool(r["constraint_overall_pass"])
        for r in construction["per_task"]
    }
    ids = sorted(set(sound) & set(built))
    s = sum(sound[i] for i in ids) / len(ids)
    b = sum(built[i] for i in ids) / len(ids)
    # delta_build - delta_ground = (1-b) - (1-s) = s-b.
    differences = [float(sound[i]) - float(built[i]) for i in ids]
    grounding_losses = [1.0 - float(sound[i]) for i in ids]
    construction_losses = [1.0 - float(built[i]) for i in ids]
    difference = sum(differences) / len(differences)
    lo, hi = bootstrap(differences)
    grounding_lo, grounding_hi = bootstrap(grounding_losses)
    construction_lo, construction_hi = bootstrap(construction_losses)
    return {
        "model": label,
        "tasks": len(ids),
        "semantic_soundness": s,
        "semantic_grounding_loss": 1 - s,
        "semantic_grounding_loss_95_ci": [grounding_lo, grounding_hi],
        "gold_spec_construction_csr": b,
        "construction_loss": 1 - b,
        "construction_loss_95_ci": [construction_lo, construction_hi],
        "construction_minus_grounding_loss": difference,
        "paired_bootstrap_95_ci": [lo, hi],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports/semantic_decomposition.json",
    )
    args = ap.parse_args()
    cases = [
        (
            "GPT-4o",
            REPO_ROOT / "reports/semantic_adequacy_gpt4o.json",
            REPO_ROOT / "results/main_test900/gold-spec__llm.json",
        ),
        (
            "GPT-4o-mini",
            REPO_ROOT / "reports/semantic_adequacy_gpt4o_mini.json",
            REPO_ROOT / "results/mini_test900/gold-spec__llm.json",
        ),
        (
            "GPT-5.6-sol",
            REPO_ROOT / "reports/semantic_adequacy_sol.json",
            REPO_ROOT / "results/v2/sol_test900/gold-spec__llm.json",
        ),
        (
            "Qwen3-32B",
            REPO_ROOT / "reports/semantic_adequacy_qwen3_32b.json",
            REPO_ROOT
            / "results/qwen3_32b_tracks_test900/qwen3-32b__gold-spec__llm.json",
        ),
        (
            "Gemma 4 31B",
            REPO_ROOT / "reports/semantic_adequacy_gemma4_31b.json",
            REPO_ROOT
            / "results/gemma4_31b_tracks_test900/gemma4-31b__gold-spec__llm.json",
        ),
    ]
    existing = {}
    if args.out.exists():
        existing = {
            row["model"]: row
            for row in json.loads(args.out.read_text(encoding="utf-8"))
        }
    rows = []
    for label, semantic_path, construction_path in cases:
        if semantic_path.exists() and construction_path.exists():
            rows.append(summarize(label, semantic_path, construction_path))
        elif label in existing:
            rows.append(existing[label])
        else:
            raise SystemExit(
                f"{label}: missing {semantic_path} or {construction_path}, "
                "and no existing report row can be preserved"
            )
    display_order = {
        model: rank
        for rank, model in enumerate(
            ("Qwen3-32B", "Gemma 4 31B", "GPT-4o-mini", "GPT-4o", "GPT-5.6-sol")
        )
    }
    rows.sort(key=lambda row: display_order.get(row["model"], len(display_order)))
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
