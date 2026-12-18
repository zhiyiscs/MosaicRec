"""Collate MosaicRec suite results into a comparison table (markdown + CSV).

Reads every ``*.json`` result file in a suite directory (skipping the
``*.preds.json`` caches) and emits one row per run with the headline metrics and
their bootstrap confidence intervals, plus per-family constraint pass rates.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

# Column order for the headline table.
HEADLINE_COLUMNS = [
    "run",
    "agent",
    "num_tasks",
    "overall_pass_rate",
    "overall_pass_ci",
    "jaccard",
    "jaccard_ci",
    "mean_item_violation_rate",
]


def _fmt_ci(ci: Any) -> str:
    if not ci or not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return ""
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _load_results(suite_dir: Path) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(suite_dir.glob("*.json")):
        if path.name.endswith(".preds.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "summary" not in data:
            continue
        rows.append(data)
    return rows


def _row_for(data: Dict[str, Any]) -> Dict[str, Any]:
    s = data["summary"]
    cons = s["constraint"]
    quality = s.get("quality", {})
    return {
        "run": data.get("run", "?"),
        "agent": data.get("agent", "?"),
        "num_tasks": s.get("num_tasks", 0),
        "overall_pass_rate": cons.get("overall_pass_rate", 0.0),
        "overall_pass_ci": _fmt_ci(cons.get("overall_pass_rate_ci")),
        "jaccard": quality.get("jaccard", 0.0),
        "jaccard_ci": _fmt_ci(s.get("quality_ci", {}).get("jaccard")),
        "mean_item_violation_rate": cons.get("mean_item_violation_rate", 0.0),
        "per_family": cons.get("per_family_pass_rate", {}),
    }


def build_table(suite_dir: Path) -> List[Dict[str, Any]]:
    return [_row_for(d) for d in _load_results(suite_dir)]


def to_markdown(rows: List[Dict[str, Any]]) -> str:
    families = sorted({f for r in rows for f in r["per_family"]})
    header = HEADLINE_COLUMNS + [f"pass[{f}]" for f in families]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows:
        cells = []
        for c in HEADLINE_COLUMNS:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        for f in families:
            v = r["per_family"].get(f)
            cells.append(f"{v:.3f}" if isinstance(v, float) else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def to_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    families = sorted({f for r in rows for f in r["per_family"]})
    fieldnames = HEADLINE_COLUMNS + [f"pass[{f}]" for f in families]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            row = {c: r[c] for c in HEADLINE_COLUMNS}
            for fam in families:
                row[f"pass[{fam}]"] = r["per_family"].get(fam, "")
            writer.writerow(row)


def main():
    args = parse_args()
    rows = build_table(args.suite_dir)
    if not rows:
        raise SystemExit(f"No result files found in {args.suite_dir}")
    md = to_markdown(rows)
    print(md)
    md_path = args.suite_dir / "summary.md"
    csv_path = args.suite_dir / "summary.csv"
    md_path.write_text(md + "\n", encoding="utf-8")
    to_csv(rows, csv_path)
    print(f"\nWrote {md_path} and {csv_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate a MosaicRec suite into a table.")
    p.add_argument("--suite-dir", type=Path, required=True, help="results/<suite> directory.")
    return p.parse_args()


if __name__ == "__main__":
    main()
