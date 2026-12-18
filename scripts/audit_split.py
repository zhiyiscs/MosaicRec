#!/usr/bin/env python3
"""Read-only integrity audit for a built MosaicRec split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path[:0] = [str(REPO_ROOT), str(WORKSPACE_ROOT / "AgentRecBench")]

from mosaicrec.constraints import (  # noqa: E402
    evaluate_set,
    item_level_predicate_violations,
)
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data/goodreads")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-root", type=Path, default=WORKSPACE_ROOT / "AgentRecBench-data")
    ap.add_argument("--min-pressure", type=float, default=0.35)
    ap.add_argument("--expected-test-size", type=int, default=900)
    args = ap.parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    metas: Dict[str, Optional[Dict[str, Any]]] = {}

    def meta(item_id: str) -> Optional[Dict[str, Any]]:
        if item_id not in metas:
            metas[item_id] = normalize_item(cache.get_item(item_id=item_id))
        return metas[item_id]

    examples = load_examples(args.split_dir, args.limit, args.partition)
    failures = []
    families: Counter = Counter()
    digest = hashlib.sha256()
    build_fingerprints = set()

    split_manifest = args.split_dir / "splits.json"
    if not split_manifest.exists() and args.partition != "all":
        failures.append("missing split manifest")

    for ex in examples:
        task, gt = ex["task"], ex["groundtruth"]
        spec = ConstraintSpec.from_dict(ex["constraints"])
        tid = task["task_id"]
        pool = list(task["candidate_list"])
        positives = list(gt["positive_items"])
        families.update(spec.active_families())
        digest.update(
            json.dumps(
                {"task": task, "groundtruth": gt, "constraints": ex["constraints"]},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        )

        if (
            len(pool) != len(set(pool))
            or len(positives) != len(set(positives))
            or len(positives) != task["target_size"]
            or not set(positives) <= set(pool)
        ):
            failures.append(f"{tid}: candidate integrity")
        if len(gt.get("history_interactions") or []) > 100:
            failures.append(f"{tid}: history exceeds limit")
        report = evaluate_set(
            positives, {i: meta(i) for i in positives}, spec, candidate_list=pool
        )
        if not report["overall_pass"]:
            failures.append(f"{tid}: query/gold specification mismatch")
        if not ConstrainedSetSolver(certify=True).solve(pool, spec, meta):
            failures.append(f"{tid}: exact solver found no feasible set")

        query = task["query"].lower()
        if spec.max_per_genre is not None and str(spec.max_per_genre) not in query:
            failures.append(f"{tid}: genre cap not numerically recoverable")
        if spec.min_new_authors is not None and str(spec.min_new_authors) not in query:
            failures.append(f"{tid}: min_new_authors not numerically recoverable")
        if spec.keyword and not (
            "literal" in query and ("title-or-tag" in query or "title or" in query)
        ):
            failures.append(f"{tid}: keyword semantics are not literal")

        pressure = gt.get("set_pressure") or {}
        if pressure.get("set_blind_failure_rate", 0.0) < args.min_pressure:
            failures.append(f"{tid}: insufficient set pressure")
        if not gt.get("build_fingerprint"):
            failures.append(f"{tid}: missing build metadata")
        else:
            build_fingerprints.add(gt["build_fingerprint"])

        actual = {"exact_one_violation": [], "multi_violation": [], "valid_distractor": []}
        for item_id in pool:
            if item_id in set(positives):
                continue
            n = len(item_level_predicate_violations(meta(item_id), spec))
            key = "exact_one_violation" if n == 1 else ("multi_violation" if n > 1 else "valid_distractor")
            actual[key].append(item_id)
        if {k: sorted(v) for k, v in actual.items()} != {
            k: sorted(v) for k, v in (gt.get("candidate_buckets") or {}).items()
        }:
            failures.append(f"{tid}: candidate bucket mismatch")

    if args.partition == "test" and args.limit is None and len(examples) != args.expected_test_size:
        failures.append(
            f"test family size: expected {args.expected_test_size}, got {len(examples)}"
        )
    if args.partition == "test" and args.limit is None and families["long_tail"] < 100:
        failures.append(f"long_tail count below 100: {families['long_tail']}")
    if len(build_fingerprints) > 1:
        failures.append("multiple build fingerprints in one split")

    result = {
        "tasks": len(examples),
        "family_counts": dict(sorted(families.items())),
        "dataset_fingerprint": digest.hexdigest(),
        "failures": failures,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
