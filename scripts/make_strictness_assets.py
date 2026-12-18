#!/usr/bin/env python3
"""Emit the grounding-validity assets: strictness and the ambiguity screen.

Both concerns are about whether the grounding numbers mean what they claim.
Strictness asks whether the criterion is too permissive; the ambiguity screen
bounds how much of the measured grounding gap could be our phrasing rather than
the agent's reading.

This generator is deliberately separate from ``make_paper_assets.py`` and
``augment_open_weight_assets.py``. Its inputs are reports derived from the
committed soundness reports rather than from the per-model result directories,
so every row can be rebuilt for all five models on both catalogs without the
untracked run suites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent

# Shared display order for every multi-model result.
MODEL_ORDER = [
    "Qwen3-32B",
    "Gemma 4 31B",
    "GPT-4o-mini",
    "GPT-4o",
    "GPT-5.6-sol",
]
CATALOG = {"goodreads": "Books", "amazon": "Products"}
# Short, collision-free macro stems, matching the existing naming scheme.
MACRO_STEM = {
    "GPT-4o-mini": "Mini",
    "GPT-4o": "",
    "GPT-5.6-sol": "Sol",
    "Qwen3-32B": "Qwen",
    "Gemma 4 31B": "Gemma",
}
DOMAIN_STEM = {"goodreads": "", "amazon": "Amz"}


def num(value: Optional[float], places: int = 3) -> str:
    return "--" if value is None else f"{value:.{places}f}"


def sort_key(row: Dict[str, Any]) -> tuple:
    domain_rank = 0 if row["domain"] == "goodreads" else 1
    try:
        model_rank = MODEL_ORDER.index(row["model"])
    except ValueError:
        model_rank = len(MODEL_ORDER)
    return (domain_rank, model_rank)


def table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Grounding measured under a strict test. Every predicted "
        "specification falls in exactly one of four classes, which partition "
        "each catalog's 900 tasks: \\emph{equiv} means "
        "$\\mathcal{S}(P)=\\mathcal{S}(G)$; \\emph{over} is sound but "
        "incomplete, so every admitted set is gold-valid while some gold-valid "
        "sets are excluded; \\emph{unsat} is over-restriction carried past "
        "feasibility; \\emph{perm} is satisfiable but unsound. The middle block "
        "reports the run's observed CSR on the two over-restrictive classes. "
        "The right block recomputes the conditional construction rate of "
        "Table~\\ref{tab:core-results} using equivalence rather than "
        "soundness as the grounding criterion. Because equivalence implies "
        "soundness, the strict criterion can only move failures from "
        "construction to grounding; it moves the conditional rate by at most "
        "\\StrictMaxShift{} anywhere and leaves it at 0.000 wherever it was "
        "already zero.}",
        "\\label{tab:strictness}",
        "\\small",
        "\\begin{tabular*}{\\textwidth}"
        "{@{\\extracolsep{\\fill}}llcccccccc@{}}",
        "\\toprule",
        "& & \\multicolumn{4}{c}{Specification class (share of tasks)} & "
        "\\multicolumn{2}{c}{CSR on slice} & "
        "\\multicolumn{2}{c}{$F_{\\rm build}$ given} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
        "Model & Catalog & equiv & over & unsat & perm & over & unsat & "
        "sound & equiv \\\\",
        "\\midrule",
    ]
    previous_domain = None
    for row in sorted(rows, key=sort_key):
        if previous_domain is not None and row["domain"] != previous_domain:
            lines.append("\\midrule")
        previous_domain = row["domain"]
        lines.append(
            f"{row['model']} & {CATALOG.get(row['domain'], row['domain'])} & "
            f"{num(row['equivalence'])} & "
            f"{num(row['over_restrictive_rate'])} & "
            f"{num(row['unsatisfiable_rate'])} & "
            f"{num(row['unsound_satisfiable_rate'])} & "
            f"{num(row['csr_given_over_restrictive'])} & "
            f"{num(row['csr_given_unsatisfiable'])} & "
            f"{num(row['fail_given_sound'])} & "
            f"{num(row['fail_given_equivalent'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}"]
    return "\n".join(lines)


def ambiguity_macros(rows: List[Dict[str, Any]], define) -> None:
    """Macros for the consensus-misread screen."""
    for row in rows:
        prefix = f"Ambig{DOMAIN_STEM.get(row['domain'], '')}"
        define(f"{prefix}AllUnsound", str(row["all_unsound_tasks"]))
        define(f"{prefix}AllUnsoundRate", num(row["all_unsound_rate"]))
        define(f"{prefix}Consensus", str(row["consensus_misreads"]))
        define(f"{prefix}ConsensusRate", num(row["consensus_misread_rate"]))
        define(f"{prefix}NullMean", num(row["null_mean"], 1))
        define(f"{prefix}NullLo", str(row["null_95_ci"][0]))
        define(f"{prefix}NullHi", str(row["null_95_ci"][1]))
        p_value = row["p_value"]
        define(
            f"{prefix}P",
            "<0.001" if p_value < 0.001 else num(p_value),
        )
        define(f"{prefix}Threshold", str(row["consensus_threshold"]))
        define(f"{prefix}Models", str(len(row["models"])))
        top = list((row.get("consensus_predicates") or {}).items())
        if top:
            define(f"{prefix}TopPredicate", top[0][0].replace("_", "\\_"))
            define(f"{prefix}TopPredicateCount", str(top[0][1]))


def macros(
    rows: List[Dict[str, Any]], ambiguity: Optional[List[Dict[str, Any]]] = None
) -> str:
    out: List[str] = [
        "% Generated by scripts/make_strictness_assets.py. Do not edit.",
    ]
    seen: Dict[str, str] = {}

    def define(name: str, value: str) -> None:
        if name in seen and seen[name] != value:
            raise SystemExit(f"macro {name} defined twice with different values")
        seen[name] = value
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    max_shift = 0.0
    for row in rows:
        stem = MACRO_STEM.get(row["model"])
        if stem is None:
            continue
        prefix = f"Strict{DOMAIN_STEM[row['domain']]}{stem}"
        define(f"{prefix}Equiv", num(row["equivalence"]))
        define(f"{prefix}Over", num(row["over_restrictive_rate"]))
        define(f"{prefix}Unsat", num(row["unsatisfiable_rate"]))
        define(f"{prefix}Perm", num(row["unsound_satisfiable_rate"]))
        define(f"{prefix}CsrOver", num(row["csr_given_over_restrictive"]))
        define(f"{prefix}CsrUnsat", num(row["csr_given_unsatisfiable"]))
        define(f"{prefix}FailSound", num(row["fail_given_sound"]))
        define(f"{prefix}FailEquiv", num(row["fail_given_equivalent"]))
        define(f"{prefix}NumOver", str(row["num_over_restrictive"]))
        define(f"{prefix}NumUnsat", str(row["num_unsatisfiable"]))
        # The ratio of over-restriction, in both its forms, to permissiveness.
        # This is the quantity that orders monotonically with capability.
        denominator = row["unsound_satisfiable_rate"]
        ratio = (
            (row["over_restrictive_rate"] + row["unsatisfiable_rate"])
            / denominator
            if denominator
            else None
        )
        define(f"{prefix}OverPermRatio", num(ratio, 2))
        shift = abs(
            (row["fail_given_equivalent"] or 0.0)
            - (row["fail_given_sound"] or 0.0)
        )
        max_shift = max(max_shift, shift)
    define("StrictMaxShift", num(max_shift))
    if ambiguity:
        ambiguity_macros(ambiguity, define)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--strictness",
        type=Path,
        default=REPO_ROOT / "reports/grounding_strictness.json",
    )
    ap.add_argument(
        "--ambiguity",
        type=Path,
        default=REPO_ROOT / "reports/request_ambiguity.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=WORKSPACE_ROOT / "MosaicRec_ICLR" / "generated",
    )
    args = ap.parse_args()

    if not args.strictness.exists():
        raise SystemExit(
            "missing grounding strictness report; run "
            "scripts/analyze_grounding_strictness.py first"
        )
    if not args.ambiguity.exists():
        raise SystemExit(
            "missing request ambiguity report; run "
            "scripts/analyze_request_ambiguity.py first"
        )
    rows = json.loads(args.strictness.read_text(encoding="utf-8"))
    ambiguity = json.loads(args.ambiguity.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("tab_strictness.tex", table(rows)),
        ("macros_strictness.tex", macros(rows, ambiguity)),
    ):
        (args.out_dir / name).write_text(content.rstrip() + "\n", encoding="utf-8")
        print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
