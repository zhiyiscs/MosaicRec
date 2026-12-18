#!/usr/bin/env python3
"""Freeze the item metadata a split references so it can run without the corpus.

Collects every item identifier reachable from a split -- candidate pools, the
stored history prefixes, the held-out future and the gold positives -- resolves
each through the upstream interaction tool, and writes the normalized records
next to the split. After this runs, evaluating the split needs nothing but the
repository.

The union has to be closed over every path an agent or the evaluator can take
to an identifier. An item missing from the export raises at lookup time rather
than degrading a score, so under-collecting fails loudly, but it still fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "AgentRecBench"))

from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402

DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"


def _history_ids(entries: Iterable) -> Set[str]:
    ids: Set[str] = set()
    for entry in entries or []:
        item_id = entry.get("item_id") if isinstance(entry, dict) else entry
        if item_id:
            ids.add(str(item_id))
    return ids


def collect_item_ids(split_dir: Path) -> Set[str]:
    ids: Set[str] = set()
    for path in sorted((split_dir / "tasks").glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        ids.update(str(i) for i in task.get("candidate_list") or [])
    for path in sorted((split_dir / "groundtruth").glob("*.json")):
        gt = json.loads(path.read_text(encoding="utf-8"))
        ids.update(_history_ids(gt.get("history_interactions")))
        ids.update(str(i) for i in gt.get("future_items") or [])
        ids.update(str(i) for i in gt.get("positive_items") or [])
    # Gold specifications name authors and genres, never items, so nothing
    # further is reachable from the constraint files.
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = ap.parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    item_ids = sorted(collect_item_ids(args.split_dir))
    if not item_ids:
        raise SystemExit(f"no item ids found under {args.split_dir}")
    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))

    entries: List[Dict[str, object]] = []
    missing = 0
    for item_id in item_ids:
        raw = cache.get_item(item_id=item_id)
        meta: Optional[Dict[str, object]] = normalize_item(raw) if raw else None
        if meta is None:
            missing += 1
        entries.append({"item_id": item_id, "meta": meta})

    path = FrozenItemStore.write(args.split_dir, entries)
    size_mb = path.stat().st_size / 1e6
    print(
        json.dumps(
            {
                "split_dir": str(args.split_dir),
                "items": len(entries),
                "unresolved_upstream": missing,
                "path": str(path),
                "size_mb": round(size_mb, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
