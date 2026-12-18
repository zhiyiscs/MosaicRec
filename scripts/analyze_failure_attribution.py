#!/usr/bin/env python3
"""Attribute every observed failure in a run to grounding or to construction.

The soundness rate and the gold-specification construction rate are not on the
same scale: soundness violation is sufficient but not necessary for failure, so
one minus soundness can exceed a run's total failure rate and cannot be
subtracted from it. This script instead partitions the failures a run actually
produced. A task that failed with an unsound specification is charged to
grounding, because no constructor was obliged to save it; a task that failed
with a sound specification is charged to construction, because the
specification admitted only gold-valid sets and the agent still missed. The two
rates are disjoint, exhaustive over failures, and sum to one minus CSR.

The conditional rate ``fail | sound`` is the construction reading that does not
depend on how often the model happens to write a sound specification.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap(
    values: Sequence[float], reps: int, seed: int
) -> Optional[List[float]]:
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    draws = []
    for _ in range(reps):
        draws.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    draws.sort()
    return [draws[int(0.025 * reps)], draws[int(0.975 * reps)]]


def attribute(
    label: str,
    semantic_path: Path,
    run_path: Path,
    reps: int = 10000,
    seed: int = 20240727,
) -> Dict[str, object]:
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    sound = {r["task_id"]: bool(r["sound"]) for r in semantic["per_task"]}
    passed = {
        r["task_id"]: bool(r["constraint_overall_pass"]) for r in run["per_task"]
    }
    ids = sorted(set(sound) & set(passed))
    if not ids:
        raise SystemExit(f"{label}: no overlapping tasks between report and run")

    grounding = [
        float(not passed[i] and not sound[i]) for i in ids
    ]
    construction = [float(not passed[i] and sound[i]) for i in ids]
    failure = [float(not passed[i]) for i in ids]
    sound_ids = [i for i in ids if sound[i]]
    unsound_ids = [i for i in ids if not sound[i]]
    fail_given_sound = [float(not passed[i]) for i in sound_ids]
    fail_given_unsound = [float(not passed[i]) for i in unsound_ids]

    def mean(xs: Sequence[float]) -> Optional[float]:
        return sum(xs) / len(xs) if xs else None

    return {
        "model": label,
        "tasks": len(ids),
        "csr": 1.0 - mean(failure),
        "failure_rate": mean(failure),
        "grounding_attributed_failure": mean(grounding),
        "grounding_attributed_failure_95_ci": _bootstrap(grounding, reps, seed),
        "construction_attributed_failure": mean(construction),
        "construction_attributed_failure_95_ci": _bootstrap(
            construction, reps, seed
        ),
        # A single paired resample of the difference, so the interval accounts
        # for the two terms being measured on the same tasks.
        "construction_minus_grounding": mean(
            [c - g for c, g in zip(construction, grounding)]
        ),
        "construction_minus_grounding_95_ci": _bootstrap(
            [c - g for c, g in zip(construction, grounding)], reps, seed
        ),
        "unsound_rate": len(unsound_ids) / len(ids),
        "num_sound": len(sound_ids),
        "fail_given_sound": mean(fail_given_sound),
        "fail_given_sound_95_ci": _bootstrap(fail_given_sound, reps, seed),
        "fail_given_unsound": mean(fail_given_unsound),
    }


# Each entry pairs a run with the soundness verdicts computed from that same
# run's specifications, so the attribution never mixes two rollouts.
DEFAULT_CASES = [
    (
        "goodreads",
        "GPT-4o-mini",
        "reports/semantic_adequacy_gpt4o_mini_e2e.json",
        "results/mini_test900/predicted-spec__llm.json",
    ),
    (
        "goodreads",
        "GPT-4o",
        "reports/semantic_adequacy_gpt4o_e2e.json",
        "results/main_test900/predicted-spec__llm.json",
    ),
    (
        "goodreads",
        "GPT-5.6-sol",
        "reports/semantic_adequacy_sol_e2e.json",
        "results/v2/sol_test900/predicted-spec__llm.json",
    ),
    (
        "goodreads",
        "Qwen3-32B",
        "reports/semantic_adequacy_qwen3_32b_e2e.json",
        "results/qwen3_32b_tracks_test900/qwen3-32b__predicted-spec__llm.json",
    ),
    (
        "goodreads",
        "Gemma 4 31B",
        "reports/semantic_adequacy_gemma4_31b_e2e.json",
        "results/gemma4_31b_tracks_test900/gemma4-31b__predicted-spec__llm.json",
    ),
    (
        "amazon",
        "GPT-4o-mini",
        "reports/semantic_adequacy_amazon_mini_e2e.json",
        "results/amazon_mini_test900/predicted-spec__llm.json",
    ),
    (
        "amazon",
        "GPT-4o",
        "reports/semantic_adequacy_amazon_main_e2e.json",
        "results/amazon_main_test900/predicted-spec__llm.json",
    ),
    (
        "amazon",
        "GPT-5.6-sol",
        "reports/semantic_adequacy_amazon_sol_e2e.json",
        "results/amazon_sol_test900/predicted-spec__llm.json",
    ),
    (
        "amazon",
        "Qwen3-32B",
        "reports/semantic_adequacy_amazon_qwen3_32b_e2e.json",
        "results/amazon_qwen3_32b_tracks_test900/"
        "qwen3-32b__predicted-spec__llm.json",
    ),
    (
        "amazon",
        "Gemma 4 31B",
        "reports/semantic_adequacy_amazon_gemma4_31b_e2e.json",
        "results/amazon_gemma4_31b_tracks_test900/"
        "gemma4-31b__predicted-spec__llm.json",
    ),
]
DISPLAY_ORDER = {
    model: rank
    for rank, model in enumerate(
        ("Qwen3-32B", "Gemma 4 31B", "GPT-4o-mini", "GPT-4o", "GPT-5.6-sol")
    )
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports/failure_attribution.json"
    )
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    # Historical result directories are not tracked, so a row whose inputs are
    # absent is carried over from the existing report rather than dropped.
    existing = {}
    if args.out.exists():
        existing = {
            (row.get("domain", "goodreads"), row["model"]): row
            for row in json.loads(args.out.read_text(encoding="utf-8"))
        }
    rows = []
    for domain, label, sem, run in DEFAULT_CASES:
        semantic_path = REPO_ROOT / sem
        run_path = REPO_ROOT / run
        if semantic_path.exists() and run_path.exists():
            row = attribute(
                label, semantic_path, run_path, reps=args.bootstrap
            )
            row["domain"] = domain
            rows.append(row)
        elif (domain, label) in existing:
            rows.append(existing[(domain, label)])
        else:
            raise SystemExit(
                f"{domain}/{label}: missing {semantic_path} or {run_path}, "
                "and no existing report row can be preserved"
            )
    for row in rows:
        total = (
            row["grounding_attributed_failure"]
            + row["construction_attributed_failure"]
        )
        if abs(total - row["failure_rate"]) > 1e-9:
            raise SystemExit(
                f"{row['model']}: attribution {total} does not close on "
                f"observed failure {row['failure_rate']}"
            )
    rows.sort(
        key=lambda row: (
            0 if row.get("domain", "goodreads") == "goodreads" else 1,
            DISPLAY_ORDER.get(row["model"], len(DISPLAY_ORDER)),
        )
    )
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
