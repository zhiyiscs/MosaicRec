#!/usr/bin/env python3
"""Bound how much of the grounding gap could be benchmark ambiguity.

Grounding failure is only meaningful if the request actually determines the gold
constraint set. The deterministic recoverability check guarantees that each value
is computable from the request plus the tools, but not that a reader converges on
it. This script uses the cached specifications of every evaluated model to screen
for requests that no model reads as intended, which is where ambiguity would have
to live.

Two quantities are reported.

Consensus misreads
    Tasks where no model wrote a sound specification and at least ``--consensus``
    of them were refuted by the *same* predicate. A genuinely ambiguous rendering
    should produce exactly this signature.
A null for that count
    Models share their hardest predicates, so agreement is expected even without
    ambiguity. We resample each model's refuting predicate from its own empirical
    distribution over its unsound tasks, holding the set of all-unsound tasks
    fixed, and compare. The draw is conditioned on the predicates the task's gold
    specification actually activates, because a predicate the task does not use
    can never refute a specification for it; an unconditioned null is badly
    mis-specified for exactly this reason. Observed agreement close to the null
    means the data contain no evidence of task-specific ambiguity, only of
    predicates that are uniformly hard.

The screen is one-sided: it can bound how many requests are candidates for
systematic misreading, and it cannot establish that those candidates are in fact
ambiguous. Deciding that would require a human reading of the candidate tasks,
which this script does not perform; it writes the candidate task list.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "goodreads": {
        "Qwen3-32B": "reports/semantic_adequacy_qwen3_32b_e2e.json",
        "Gemma 4 31B": "reports/semantic_adequacy_gemma4_31b_e2e.json",
        "GPT-4o-mini": "reports/semantic_adequacy_gpt4o_mini_e2e.json",
        "GPT-4o": "reports/semantic_adequacy_gpt4o_e2e.json",
        "GPT-5.6-sol": "reports/semantic_adequacy_sol_e2e.json",
    },
    "amazon": {
        "Qwen3-32B": "reports/semantic_adequacy_amazon_qwen3_32b_e2e.json",
        "Gemma 4 31B": "reports/semantic_adequacy_amazon_gemma4_31b_e2e.json",
        "GPT-4o-mini": "reports/semantic_adequacy_amazon_mini_e2e.json",
        "GPT-4o": "reports/semantic_adequacy_amazon_main_e2e.json",
        "GPT-5.6-sol": "reports/semantic_adequacy_amazon_sol_e2e.json",
    },
}


def family(predicate: Optional[str]) -> Optional[str]:
    if not predicate:
        return None
    return predicate.split(":")[0]


def active_predicates(split_dir: Path, partition: str) -> Dict[str, set]:
    """Gold predicate names in play per task.

    A counterexample always names an active gold predicate, so this is the
    support the null has to draw from.
    """
    import sys

    sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT.parent / "AgentRecBench")]
    from mosaicrec.run_mosaicrec import load_examples

    out: Dict[str, set] = {}
    for ex in load_examples(split_dir, None, partition):
        names = {
            key
            for key, value in (ex["constraints"] or {}).items()
            if value not in (None, [], {}, "")
        }
        out[ex["task"]["task_id"]] = names
    return out


def analyze(
    domain: str,
    reports: Dict[str, str],
    consensus: int,
    reps: int,
    seed: int,
    active: Dict[str, set],
) -> Optional[Dict[str, Any]]:
    per_task: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    # Each model's own distribution of refuting predicates, used as the null.
    marginals: Dict[str, List[str]] = defaultdict(list)
    available = {}
    for label, rel in reports.items():
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        available[label] = path
        for row in json.loads(path.read_text(encoding="utf-8"))["per_task"]:
            per_task[row["task_id"]][label] = row
            if not row["sound"]:
                name = family(row.get("counterexample_predicate"))
                if name:
                    marginals[label].append(name)
    if len(available) < 2:
        return None

    labels = [label for label in reports if label in available]
    complete = [t for t, byl in per_task.items() if len(byl) == len(labels)]
    if not complete:
        return None

    sound_counts: Counter = Counter()
    all_unsound: List[str] = []
    for task_id in complete:
        byl = per_task[task_id]
        n_sound = sum(1 for label in labels if byl[label]["sound"])
        sound_counts[n_sound] += 1
        if n_sound == 0:
            all_unsound.append(task_id)

    def peak_agreement(predicates: List[str]) -> int:
        counts = Counter(p for p in predicates if p)
        return counts.most_common(1)[0][1] if counts else 0

    # An unsatisfiable specification has no refuting predicate: it admits
    # nothing, so there is no witness set. Those models cast no vote about
    # which predicate was misread, and the null below must not invent one for
    # them. Wholesale infeasibility is a separate signature and is counted
    # separately.
    voters: Dict[str, List[str]] = {}
    candidates = []
    all_unsatisfiable = 0
    for task_id in all_unsound:
        byl = per_task[task_id]
        voters[task_id] = [
            label
            for label in labels
            if family(byl[label].get("counterexample_predicate"))
        ]
        if sum(1 for label in labels if not byl[label]["satisfiable"]) >= consensus:
            all_unsatisfiable += 1
        predicates = [
            family(byl[label].get("counterexample_predicate"))
            for label in voters[task_id]
        ]
        peak = peak_agreement(predicates)
        if peak >= consensus:
            top = Counter(p for p in predicates if p).most_common(1)[0][0]
            candidates.append({"task_id": task_id, "predicate": top, "agree": peak})

    # Null: hold the all-unsound task set fixed, redraw each model's refuting
    # predicate from its own marginal. Any excess agreement is task-specific.
    rng = random.Random(seed)
    # Per task, redraw a predicate only for the models that actually named one,
    # from that model's marginal restricted to the predicates the task
    # activates. Holding both the voter set and the support fixed leaves
    # task-specific agreement as the only thing being tested.
    supports: Dict[str, Dict[str, List[str]]] = {}
    for task_id in all_unsound:
        allowed = active.get(task_id)
        per_model = {}
        for label in voters[task_id]:
            pool = (
                [p for p in marginals[label] if p in allowed]
                if allowed
                else marginals[label]
            )
            per_model[label] = pool or marginals[label]
        supports[task_id] = per_model
    null_counts = []
    for _ in range(reps):
        hits = 0
        for task_id in all_unsound:
            per_model = supports[task_id]
            if len(per_model) < consensus:
                continue
            drawn = [rng.choice(pool) for pool in per_model.values()]
            if peak_agreement(drawn) >= consensus:
                hits += 1
        null_counts.append(hits)
    null_counts.sort()
    observed = len(candidates)
    # One-sided p-value: how often chance alone produces at least as much
    # agreement as we observed.
    p_value = (
        sum(1 for value in null_counts if value >= observed) + 1
    ) / (reps + 1)

    return {
        "domain": domain,
        "models": labels,
        "tasks": len(complete),
        "consensus_threshold": consensus,
        "sound_count_distribution": {
            str(k): sound_counts[k] for k in sorted(sound_counts)
        },
        "all_unsound_tasks": len(all_unsound),
        "all_unsound_rate": len(all_unsound) / len(complete),
        "tasks_with_enough_voters": sum(
            1 for t in all_unsound if len(voters[t]) >= consensus
        ),
        "consensus_unsatisfiable": all_unsatisfiable,
        "consensus_misreads": observed,
        "consensus_misread_rate": observed / len(complete),
        "consensus_predicates": dict(
            Counter(c["predicate"] for c in candidates).most_common()
        ),
        "null_mean": sum(null_counts) / len(null_counts),
        "null_95_ci": [
            null_counts[int(0.025 * reps)],
            null_counts[int(0.975 * reps)],
        ],
        "p_value": p_value,
        "candidate_tasks": [c["task_id"] for c in candidates],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--consensus",
        type=int,
        default=4,
        help="How many models must be refuted by the same predicate.",
    )
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20240727)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports/request_ambiguity.json"
    )
    ap.add_argument("--partition", default="test")
    args = ap.parse_args()

    rows = []
    for domain, reports in CASES.items():
        split_dir = REPO_ROOT / "data" / domain
        active = (
            active_predicates(split_dir, args.partition)
            if split_dir.exists()
            else {}
        )
        if not active:
            print(f"warning: {domain} split not found, null will be unconditioned")
        row = analyze(
            domain, reports, args.consensus, args.reps, args.seed, active
        )
        if row is None:
            print(f"skip {domain}: fewer than two reports available")
            continue
        rows.append(row)
    if not rows:
        raise SystemExit("no domain had enough cached soundness reports")

    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {args.out}\n")
    for row in rows:
        print(f"{row['domain']}: {row['tasks']} tasks, {len(row['models'])} models")
        print(
            "  #models writing a sound spec:",
            row["sound_count_distribution"],
        )
        print(
            f"  no model sound: {row['all_unsound_tasks']} "
            f"({row['all_unsound_rate']:.3f})"
        )
        print(
            f"  of those, >={row['consensus_threshold']} named a predicate: "
            f"{row['tasks_with_enough_voters']}; "
            f">={row['consensus_threshold']} were unsatisfiable: "
            f"{row['consensus_unsatisfiable']}"
        )
        print(
            f"  same predicate refutes >={row['consensus_threshold']}: "
            f"{row['consensus_misreads']} ({row['consensus_misread_rate']:.3f}); "
            f"null {row['null_mean']:.1f} {row['null_95_ci']}, "
            f"p={row['p_value']:.3f}"
        )
        print(f"  predicates: {row['consensus_predicates']}")


if __name__ == "__main__":
    main()
