#!/usr/bin/env python3
"""Freeze deterministic development/test partitions for prompt-safe experiments.

Prompt/tool debugging must use ``dev`` only. Final paper numbers use ``test``
after prompts are frozen. Task ids are ranked by SHA-256(seed:task_id), making
the partition stable and independent of filesystem ordering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Frozen literal. The seed alone determines which tasks land in dev and which in
# test, so changing it repartitions the benchmark and invalidates every reported
# number. It is kept verbatim for reproducibility.
SPLIT_SEED = "mosaicrec-v2"


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Freeze dev/test task partitions.")
    parser.add_argument(
        "--split-dir", type=Path, default=repo / "data" / "goodreads"
    )
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--seed", default=SPLIT_SEED)
    args = parser.parse_args()
    split_dir = args.split_dir
    seed = args.seed

    task_files = sorted(
        (split_dir / "tasks").glob("task_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    records = [json.loads(p.read_text(encoding="utf-8")) for p in task_files]
    ranked = sorted(
        (r["task_id"] for r in records),
        key=lambda task_id: hashlib.sha256(
            f"{seed}:{task_id}".encode("utf-8")
        ).hexdigest(),
    )
    dev_size = min(max(1, args.dev_size), max(1, len(ranked) - 1))
    manifest = {
        "seed": seed,
        "num_tasks": len(ranked),
        "dev": ranked[:dev_size],
        "test": ranked[dev_size:],
        "policy": (
            "Use dev for prompts/tools/debugging. Use test only after prompt "
            "and tool schemas are frozen."
        ),
    }
    out = split_dir / "splits.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out}: dev={len(manifest['dev'])}, test={len(manifest['test'])}")


if __name__ == "__main__":
    main()
