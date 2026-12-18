#!/usr/bin/env python3
"""Re-derive the grounding/construction partition under a stricter grounding test.

The headline attribution charges a failed task to grounding when its
specification is unsound, that is when ``S(P) <= S(G)`` fails. That test admits
specifications strictly stronger than gold: a model may invent an extra
predicate and still be called sound as long as some set survives. This script
recomputes the same partition using semantic *equivalence*
(``S(P) == S(G)``) as the grounding criterion, and separately measures what
over-restriction actually costs, so that the choice of criterion can be
reported rather than assumed.

Three slices matter and they are disjoint:

``equivalent``
    ``S(P) == S(G)``. The specification is the request.
``over_restrictive``
    Sound but not complete: every admitted set is gold-valid, yet some
    gold-valid sets are excluded. Any answer satisfying ``P`` still satisfies
    the request, so this form of over-restriction cannot cost the run a task.
``unsatisfiable``
    Over-restriction carried past feasibility. These specifications are not
    sound, so the headline already charges their failures to grounding.

Because ``equivalent`` is a subset of ``sound``, replacing the criterion can
only move failures from construction to grounding. The construction share is
therefore an upper bound under the loose test, which is the direction that
matters for a claim that construction failure vanishes at the frontier.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from analyze_failure_attribution import DEFAULT_CASES, DISPLAY_ORDER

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


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def analyze(
    domain: str,
    label: str,
    semantic_path: Path,
    run_path: Path,
    reps: int,
    seed: int = 20240727,
) -> Dict[str, object]:
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    by_task = {r["task_id"]: r for r in semantic["per_task"]}
    # The soundness report caches each task's observed outcome, so the
    # attribution can be recomputed for runs whose result directories are not
    # tracked. Where the directory is present we require the two to agree
    # exactly, which is what licenses the fallback.
    cached = {
        r["task_id"]: bool(r["observed_run_pass"])
        for r in semantic["per_task"]
        if r.get("observed_run_pass") is not None
    }
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        passed = {
            r["task_id"]: bool(r["constraint_overall_pass"])
            for r in run["per_task"]
        }
        disagree = [
            i for i in set(passed) & set(cached) if passed[i] != cached[i]
        ]
        if disagree:
            raise SystemExit(
                f"{domain}/{label}: cached outcome disagrees with the run on "
                f"{len(disagree)} tasks, e.g. {disagree[:3]}"
            )
        outcome_source = "run"
    else:
        passed = cached
        outcome_source = "cached"
    ids = sorted(set(by_task) & set(passed))
    if not ids:
        raise SystemExit(f"{domain}/{label}: no overlapping tasks")

    sound = {i: bool(by_task[i]["sound"]) for i in ids}
    equivalent = {i: bool(by_task[i].get("equivalent")) for i in ids}
    satisfiable = {i: bool(by_task[i]["satisfiable"]) for i in ids}

    for i in ids:
        if equivalent[i] and not sound[i]:
            raise SystemExit(
                f"{domain}/{label}/{i}: equivalent but not sound, "
                "the two tests are inconsistent"
            )

    # Disjoint slices covering every task.
    equiv_ids = [i for i in ids if equivalent[i]]
    over_ids = [i for i in ids if sound[i] and not equivalent[i]]
    unsat_ids = [i for i in ids if not satisfiable[i]]
    unsound_sat_ids = [
        i for i in ids if satisfiable[i] and not sound[i]
    ]
    covered = len(equiv_ids) + len(over_ids) + len(unsat_ids) + len(unsound_sat_ids)
    if covered != len(ids):
        raise SystemExit(
            f"{domain}/{label}: slices cover {covered} of {len(ids)} tasks"
        )

    failure = [float(not passed[i]) for i in ids]
    # Loose criterion: grounding iff unsound.
    ground_sound = [float(not passed[i] and not sound[i]) for i in ids]
    build_sound = [float(not passed[i] and sound[i]) for i in ids]
    # Strict criterion: grounding iff not equivalent.
    ground_equiv = [float(not passed[i] and not equivalent[i]) for i in ids]
    build_equiv = [float(not passed[i] and equivalent[i]) for i in ids]

    return {
        "domain": domain,
        "model": label,
        "tasks": len(ids),
        "outcome_source": outcome_source,
        "csr": 1.0 - _mean(failure),
        "failure_rate": _mean(failure),
        "soundness": _mean([float(sound[i]) for i in ids]),
        "equivalence": _mean([float(equivalent[i]) for i in ids]),
        # Over-restriction split into the harmless and the fatal form.
        "over_restrictive_rate": len(over_ids) / len(ids),
        "unsatisfiable_rate": len(unsat_ids) / len(ids),
        "unsound_satisfiable_rate": len(unsound_sat_ids) / len(ids),
        "num_equivalent": len(equiv_ids),
        "num_over_restrictive": len(over_ids),
        "num_unsatisfiable": len(unsat_ids),
        # Does harmless over-restriction actually stay harmless?
        "csr_given_equivalent": _mean([float(passed[i]) for i in equiv_ids]),
        "csr_given_over_restrictive": _mean(
            [float(passed[i]) for i in over_ids]
        ),
        "csr_given_unsatisfiable": _mean([float(passed[i]) for i in unsat_ids]),
        "csr_given_unsound_satisfiable": _mean(
            [float(passed[i]) for i in unsound_sat_ids]
        ),
        # The partition under each criterion.
        "grounding_attributed_failure_sound": _mean(ground_sound),
        "construction_attributed_failure_sound": _mean(build_sound),
        "grounding_attributed_failure_equivalent": _mean(ground_equiv),
        "construction_attributed_failure_equivalent": _mean(build_equiv),
        "construction_attributed_failure_equivalent_95_ci": _bootstrap(
            build_equiv, reps, seed
        ),
        "fail_given_sound": _mean(
            [float(not passed[i]) for i in ids if sound[i]]
        ),
        "fail_given_equivalent": _mean(
            [float(not passed[i]) for i in equiv_ids]
        ),
        "fail_given_equivalent_95_ci": _bootstrap(
            [float(not passed[i]) for i in equiv_ids], reps, seed
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports/grounding_strictness.json",
    )
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    rows = []
    for domain, label, sem, run in DEFAULT_CASES:
        semantic_path = REPO_ROOT / sem
        run_path = REPO_ROOT / run
        if not semantic_path.exists():
            print(f"skip {domain}/{label}: missing {semantic_path}")
            continue
        rows.append(
            analyze(
                domain, label, semantic_path, run_path, reps=args.bootstrap
            )
        )

    for row in rows:
        loose = row["construction_attributed_failure_sound"]
        strict = row["construction_attributed_failure_equivalent"]
        if strict > loose + 1e-12:
            raise SystemExit(
                f"{row['domain']}/{row['model']}: strict construction share "
                f"{strict} exceeds loose {loose}, which is impossible since "
                "equivalence implies soundness"
            )
        total = (
            row["grounding_attributed_failure_equivalent"]
            + row["construction_attributed_failure_equivalent"]
        )
        if abs(total - row["failure_rate"]) > 1e-9:
            raise SystemExit(
                f"{row['domain']}/{row['model']}: strict attribution {total} "
                f"does not close on observed failure {row['failure_rate']}"
            )

    rows.sort(
        key=lambda row: (
            0 if row["domain"] == "goodreads" else 1,
            DISPLAY_ORDER.get(row["model"], len(DISPLAY_ORDER)),
        )
    )
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
