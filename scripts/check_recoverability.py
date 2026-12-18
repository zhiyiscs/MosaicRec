"""Check that history-derived gold values follow the rule the query states.

Three predicates are computed from the reader's history at build time rather
than named in the request: ``exclude_history_genres``, ``require_history_shelves``
and the popularity cut behind ``min_long_tail_items``. For those to measure
anything about an agent, the query has to describe the rule precisely enough
that recomputing it from the same history reproduces the stored label.

This re-derives each one from the frozen history and reports any task where the
label and the stated rule disagree. A non-empty report means the benchmark is
asking for something the request does not determine.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "AgentRecBench"))

from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402


def _primary_genre(meta: Dict[str, Any]) -> Optional[str]:
    return meta.get("primary_genre") or (meta.get("genres") or [None])[0]


def stated_genre_rule(
    history: List[Dict[str, Any]], focus: Optional[str], n: int
) -> List[str]:
    """"the N main genres this reader reads most, ignoring the one requested"."""
    freq: Counter = Counter()
    for meta in history:
        pg = _primary_genre(meta)
        if pg and pg != focus:
            freq[pg] += 1
    return [g for g, _ in freq.most_common(n)]


def stated_shelf_rule(
    history: List[Dict[str, Any]], focus: Optional[str], n: int
) -> List[str]:
    """"the reader's N most-used subject tags, ignoring the genre requested"."""
    freq: Counter = Counter()
    for meta in history:
        for shelf in meta.get("genres") or []:
            if shelf and shelf != focus:
                freq[shelf] += 1
    return [s for s, c in freq.most_common(n) if c >= 2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "goodreads")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--data-root", type=Path, default=WORKSPACE_ROOT / "AgentRecBench-data")
    ap.add_argument("--show", type=int, default=6, help="samples to print per predicate")
    args = ap.parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    meta_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def meta_of(item_id: str) -> Optional[Dict[str, Any]]:
        if item_id not in meta_cache:
            meta_cache[item_id] = normalize_item(cache.get_item(item_id=item_id))
        return meta_cache[item_id]

    examples = load_examples(args.split_dir, limit=args.limit, partition=args.partition)
    checks = {"exclude_history_genres": [0, 0], "require_history_shelves": [0, 0], "pop_threshold": [0, 0]}
    failures: List[str] = []
    samples: Dict[str, List[str]] = {k: [] for k in checks}

    for ex in examples:
        spec = ex["constraints"]
        gt = ex["groundtruth"]
        query = ex["task"]["query"]
        history_ids = [h["item_id"] for h in gt.get("history_interactions", [])]
        history = [m for m in (meta_of(i) for i in history_ids) if m]
        focus = (spec.get("include_genres") or [None])[0]

        gold_genres = spec.get("exclude_history_genres") or []
        if gold_genres:
            got = stated_genre_rule(history, focus, len(gold_genres))
            ok = set(got) == set(gold_genres)
            checks["exclude_history_genres"][0] += int(ok)
            checks["exclude_history_genres"][1] += 1
            if not ok:
                failures.append(
                    f"{ex['task']['task_id']} exclude_history_genres "
                    f"gold={sorted(gold_genres)} rule={sorted(got)}"
                )
            elif len(samples["exclude_history_genres"]) < args.show:
                clause = next(
                    (c for c in query.split(". ") if "main genre" in c or "well-trodden" in c), ""
                )
                samples["exclude_history_genres"].append(f"  gold={gold_genres}\n    {clause}")

        gold_shelves = spec.get("require_history_shelves") or []
        if gold_shelves:
            got = stated_shelf_rule(history, focus, len(gold_shelves))
            ok = set(got) == set(gold_shelves)
            checks["require_history_shelves"][0] += int(ok)
            checks["require_history_shelves"][1] += 1
            if not ok:
                failures.append(
                    f"{ex['task']['task_id']} require_history_shelves "
                    f"gold={sorted(gold_shelves)} rule={sorted(got)}"
                )
            elif len(samples["require_history_shelves"]) < args.show:
                clause = next(
                    (c for c in query.split(". ") if "tag" in c.lower()), ""
                )
                samples["require_history_shelves"].append(f"  gold={gold_shelves}\n    {clause}")

        if spec.get("min_long_tail_items") is not None:
            stated = re.search(r"(?:no more than|with) ([\d,]+) ratings", query)
            got_thr = int(stated.group(1).replace(",", "")) if stated else None
            ok = got_thr == spec.get("pop_threshold")
            checks["pop_threshold"][0] += int(ok)
            checks["pop_threshold"][1] += 1
            if not ok:
                failures.append(
                    f"{ex['task']['task_id']} pop_threshold "
                    f"gold={spec.get('pop_threshold')} stated={got_thr}"
                )
            elif len(samples["pop_threshold"]) < args.show:
                clause = next((c for c in query.split(". ") if "rating" in c), "")
                samples["pop_threshold"].append(
                    f"  gold n={spec['min_long_tail_items']} thr={spec['pop_threshold']}\n    {clause}"
                )

    print(f"partition={args.partition} tasks={len(examples)}\n")
    for name, (ok, total) in checks.items():
        rate = ok / total if total else 1.0
        print(f"{name:26s} {ok:4d}/{total:<4d} recoverable ({rate:.1%})")

    print("\nSamples for reading:")
    for name, lines in samples.items():
        if not lines:
            continue
        print(f"\n[{name}]")
        for line in lines:
            print(line)

    if failures:
        print(f"\n{len(failures)} MISMATCHES:")
        for f in failures[:40]:
            print("  " + f)
        raise SystemExit(1)
    print("\nAll history-derived labels follow the rule stated in the query.")


if __name__ == "__main__":
    main()
