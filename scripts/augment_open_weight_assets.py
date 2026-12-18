#!/usr/bin/env python3
"""Add the open-weight rows and macros to the checked-in paper assets.

The historical GPT result JSONs are intentionally not tracked, while their
generated LaTeX assets are. This script preserves those generated rows and
deterministically adds or replaces the Qwen3-32B and Gemma 4 31B rows from
locally cached results, on both catalogs. It is idempotent and is the fallback
companion to ``make_paper_assets.py`` and ``make_replication_assets.py`` when
the historical result directories are unavailable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts.paper_statistics import wilson_interval  # noqa: E402
from scripts.paper_captions import HANDOFF, REPLICATION  # noqa: E402

MODELS = ("qwen", "gemma")
LABELS = {"qwen": "Qwen3-32B", "gemma": "Gemma 4 31B"}
MACRO_TAG = {"qwen": "Qwen", "gemma": "Gemma"}
DISPLAY_ORDER = (
    "Qwen3-32B",
    "Gemma 4 31B",
    "GPT-4o-mini",
    "GPT-4o",
    "GPT-5.6-sol",
)


def num(value: Optional[float], places: int = 3) -> str:
    return "--" if value is None else f"{value:.{places}f}"


def sci(value: Optional[float]) -> str:
    """Format a p-value the way the checked-in Handoff macros do."""
    if value is None:
        return "--"
    if value == 0:
        value = 5e-324
    exponent = 0
    mantissa = float(value)
    while mantissa < 1:
        mantissa *= 10
        exponent -= 1
    return f"{mantissa:.2f}\\times 10^{{{exponent}}}"


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def summary(run: Dict[str, Any]) -> Dict[str, Any]:
    return run["summary"]


def constraint(run: Dict[str, Any]) -> Dict[str, Any]:
    return summary(run)["constraint"]


def main_row(label: str, run: Dict[str, Any]) -> str:
    s = summary(run)
    c = s["constraint"]
    lo, hi = wilson_interval(round(c["overall_pass_rate"] * s["num_tasks"]), s["num_tasks"])
    tokens = (s.get("efficiency") or {}).get("total_tokens")
    per_task = "--" if not tokens else f"{tokens / s['num_tasks']:,.0f}"
    return (
        f"{label} & {num(c['overall_pass_rate'])} & "
        f"[{num(lo)}, {num(hi)}] & "
        f"{num(c.get('mean_item_violation_rate'))} & "
        f"{num(s['quality'].get('recall@10'))} & "
        f"{num(s['quality'].get('jaccard'))} & {per_task} \\\\"
    )


def replace_prefixed_rows(
    path: Path,
    prefixes: Iterable[str],
    rows: List[str],
    before: str,
    last: bool = False,
) -> None:
    """Drop any rows this script owns, then reinsert them above ``before``.

    ``last`` anchors on the final match, which is how a row joins the bottom
    group of a table that separates groups with the same rule.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    clean = [
        line
        for line in lines
        if not any(line.startswith(prefix) for prefix in prefixes)
    ]
    matches = [i for i, line in enumerate(clean) if line.startswith(before)]
    index = matches[-1] if last else matches[0]
    clean[index:index] = rows
    path.write_text("\n".join(clean) + "\n", encoding="utf-8")


def augment_families(path: Path, runs: Dict[str, Dict[str, Any]]) -> None:
    """Give each open-weight model a solver and a gold-specification column.

    Those two isolate construction from grounding, which is the comparison the
    surrounding text makes; adding all three cells would not fit the page.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    already_ordered = any(
        line.startswith(r"& & & \multicolumn{2}{c}{Qwen3-32B}")
        for line in lines
    )
    for i, line in enumerate(lines):
        if line.startswith(r"\caption{Per-family satisfaction."):
            lines[i] = (
                r"\caption{Per-family satisfaction. A family counts as "
                "satisfied when every one of its predicates holds, so a task "
                "can appear as a failure in several columns. The "
                "gold-specification columns isolate families the agent cannot "
                "satisfy even when told exactly what to satisfy, and the "
                "spread across models there is the construction gap. Families "
                "active in fewer than 30 test tasks are omitted; none are.}"
            )
        elif line.startswith(r"\begin{tabular}"):
            lines[i] = r"\begin{tabular}{lrcccccccccc}"
        elif line.startswith("& & & "):
            lines[i] = (
                r"& & & \multicolumn{2}{c}{Qwen3-32B} & "
                r"\multicolumn{2}{c}{Gemma 4 31B} & "
                r"\multicolumn{3}{c}{GPT-4o} & "
                r"\multicolumn{2}{c}{GPT-5.6-sol} \\"
            )
        elif line.startswith(r"\cmidrule(lr){4-6}"):
            lines[i] = (
                r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} "
                r"\cmidrule(lr){8-10} \cmidrule(lr){11-12}"
            )
        elif line.startswith("Family & Tasks & "):
            lines[i] = (
                "Family & Tasks & Rule & "
                + " & ".join(
                    ["Pred+solver", "Gold+LLM"] * 2
                    + ["Pred+solver", "End-to-end", "Gold+LLM"]
                    + ["End-to-end", "Gold+LLM"]
                )
                + r" \\"
            )
        elif line.startswith(r"\texttt{"):
            cells = line.rsplit("\\\\", 1)[0].rstrip().split(" & ")
            # The base generator owns the first eight cells: family, task
            # count, rule, GPT-4o (three), and GPT-5.6-sol (two). Recover those
            # cells from either the base layout or the already-ordered layout
            # so running this augmentation repeatedly remains idempotent.
            base_cells = (
                cells[:3] + cells[7:12] if already_ordered else cells[:8]
            )
            family = (
                base_cells[0]
                .removeprefix(r"\texttt{")
                .removesuffix("}")
                .replace(r"\_", "_")
            )
            rates = [
                constraint(runs[f"{model}_{cell}"])["per_family_pass_rate"].get(family)
                for model in MODELS
                for cell in ("hybrid", "gold")
            ]
            lines[i] = " & ".join(
                base_cells[:3]
                + [num(rate) for rate in rates]
                + base_cells[3:]
            ) + r" \\"
    path.write_text("\n".join(fit_to_width(lines)) + "\n", encoding="utf-8")


def retitle(path: Path, prefix: str, caption: str) -> None:
    """Replace a caption whose claim changes once the new rows are present."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = caption
            break
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fit_to_width(lines: List[str]) -> List[str]:
    """Scale the tabular to the text width; the extra columns overflow it."""
    if any(
        line.startswith((r"\resizebox", r"\begin{tabular*}")) for line in lines
    ):
        return lines
    begin = next(i for i, line in enumerate(lines) if line.startswith(r"\begin{tabular}"))
    end = next(i for i, line in enumerate(lines) if line == r"\end{tabular}")
    lines.insert(begin, r"\resizebox{\textwidth}{!}{%")
    lines.insert(end + 2, "}")
    return lines


def macro_lines(
    tag: str,
    hybrid: Dict[str, Any],
    e2e: Dict[str, Any],
    gold: Dict[str, Any],
    sem_hybrid: Dict[str, Any],
    sem_e2e: Dict[str, Any],
    attribution: Dict[str, Any],
    handoff: Dict[str, Any],
) -> List[str]:
    values: Dict[str, str] = {}

    def define(name: str, value: Any, places: int = 3) -> None:
        values[name] = (
            str(value) if isinstance(value, int) else num(value, places)
        )

    define(f"Csr{tag}Hybrid", constraint(hybrid)["overall_pass_rate"])
    define(f"Csr{tag}EndToEnd", constraint(e2e)["overall_pass_rate"])
    define(f"Csr{tag}GoldSpecLLM", constraint(gold)["overall_pass_rate"])
    define(f"Err{tag}Construction", 1.0 - constraint(gold)["overall_pass_rate"])

    for run, suffix in ((hybrid, "Hybrid"), (e2e, "End")):
        integration = summary(run)["integration"]
        define(
            f"Evidence{tag}{suffix}Source",
            integration.get("mean_evidence_coverage"),
        )
        define(
            f"Evidence{tag}{suffix}Operational",
            integration.get("mean_evidence_operationalized"),
        )

    for sem, prefix in ((sem_hybrid, tag), (sem_e2e, f"{tag}End")):
        define(f"Spec{prefix}Sound", sem["summary"]["semantic_soundness"])
        define(f"Spec{prefix}Equiv", sem["summary"]["semantic_equivalence"])
    define(
        f"{tag}LuckyExecPasses",
        int(sem_hybrid["summary"].get("run_passes_despite_unsound_spec", 0)),
    )

    for field, suffix in (
        ("grounding_attributed_failure", "Ground"),
        ("construction_attributed_failure", "Build"),
        ("fail_given_sound", "BuildGivenSound"),
    ):
        define(f"Attr{tag}{suffix}", attribution.get(field))
    define(f"Attr{tag}NumSound", int(attribution.get("num_sound", 0)))

    overall, sound, unsound = (
        handoff["overall"],
        handoff["sound_spec"],
        handoff["unsound_spec"],
    )
    define(f"Handoff{tag}Solver", overall["solver_csr"])
    define(f"Handoff{tag}Direct", overall["direct_csr"])
    define(f"Handoff{tag}Delta", overall["delta_direct_minus_solver"])
    define(f"Handoff{tag}DirectOnly", int(overall["only_direct_passes"]))
    define(f"Handoff{tag}SolverOnly", int(overall["only_solver_passes"]))
    values[f"Handoff{tag}P"] = sci(overall["mcnemar_p"])
    define(f"Handoff{tag}SoundSolver", sound["solver_csr"])
    define(f"Handoff{tag}SoundDirect", sound["direct_csr"])
    define(f"Handoff{tag}UnsoundSolver", unsound["solver_csr"])
    define(f"Handoff{tag}UnsoundDirect", unsound["direct_csr"])
    define(f"Handoff{tag}NumSound", int(sound["tasks"]))
    define(f"Handoff{tag}NumUnsound", int(unsound["tasks"]))
    return [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]


def owned_macro(line: str) -> bool:
    return bool(re.match(r"\\newcommand\{\\[A-Za-z]*(?:Qwen|Gemma)", line))


def load_model(args: argparse.Namespace, model: str, domain: str = "") -> Dict[str, Any]:
    prefix = f"{model}{domain}"
    suite = getattr(args, f"{prefix}_suite")
    tracks = getattr(args, f"{prefix}_tracks")
    slug = {"qwen": "qwen3-32b", "gemma": "gemma4-31b"}[model]
    return {
        f"{prefix}_hybrid": load(suite / f"{slug}__hybrid.json"),
        f"{prefix}_e2e": load(tracks / f"{slug}__predicted-spec__llm.json"),
        f"{prefix}_gold": load(tracks / f"{slug}__gold-spec__llm.json"),
    }


def replication_macro_lines(
    tag: str,
    hybrid: Dict[str, Any],
    e2e: Dict[str, Any],
    gold: Dict[str, Any],
    sem_e2e: Dict[str, Any],
    attribution: Dict[str, Any],
    handoff: Dict[str, Any],
) -> List[str]:
    """Products-catalog counterparts of the macros the books text uses."""
    values: Dict[str, str] = {}

    def define(name: str, value: Any, places: int = 3) -> None:
        values[name] = str(value) if isinstance(value, int) else num(value, places)

    define(f"Amz{tag}EndToEnd", constraint(e2e)["overall_pass_rate"])
    define(f"Amz{tag}Hybrid", constraint(hybrid)["overall_pass_rate"])
    define(f"Amz{tag}GoldSpecLLM", constraint(gold)["overall_pass_rate"])
    define(f"AmzSpec{tag}Sound", sem_e2e["summary"]["semantic_soundness"])
    for field, suffix in (
        ("grounding_attributed_failure", "Ground"),
        ("construction_attributed_failure", "Build"),
        ("fail_given_sound", "BuildGivenSound"),
    ):
        define(f"AmzAttr{tag}{suffix}", attribution.get(field))

    overall, sound, unsound = (
        handoff["overall"],
        handoff["sound_spec"],
        handoff["unsound_spec"],
    )
    define(f"HandoffAmz{tag}Solver", overall["solver_csr"])
    define(f"HandoffAmz{tag}Direct", overall["direct_csr"])
    define(f"HandoffAmz{tag}Delta", overall["delta_direct_minus_solver"])
    define(f"HandoffAmz{tag}DirectOnly", int(overall["only_direct_passes"]))
    define(f"HandoffAmz{tag}SolverOnly", int(overall["only_solver_passes"]))
    values[f"HandoffAmz{tag}P"] = sci(overall["mcnemar_p"])
    define(f"HandoffAmz{tag}SoundSolver", sound["solver_csr"])
    define(f"HandoffAmz{tag}SoundDirect", sound["direct_csr"])
    define(f"HandoffAmz{tag}UnsoundSolver", unsound["solver_csr"])
    define(f"HandoffAmz{tag}UnsoundDirect", unsound["direct_csr"])
    define(f"HandoffAmz{tag}NumSound", int(sound["tasks"]))
    define(f"HandoffAmz{tag}NumUnsound", int(unsound["tasks"]))
    return [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()]


def rewrite_owned_macros(path: Path, lines: List[str]) -> None:
    kept = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not owned_macro(line)
    ]
    path.write_text("\n".join(kept + lines) + "\n", encoding="utf-8")


def reorder_existing_model_rows(path: Path) -> None:
    """Reorder already-rendered model rows without requiring result caches."""
    lines = path.read_text(encoding="utf-8").splitlines()
    def belongs(line: str, label: str) -> bool:
        return (
            line.startswith(label)
            and len(line) > len(label)
            and line[len(label)] in {" ", ",", "&"}
        )

    rows = {
        label: [line for line in lines if belongs(line, label)]
        for label in DISPLAY_ORDER
    }
    positions = [
        i
        for i, line in enumerate(lines)
        if any(belongs(line, label) for label in DISPLAY_ORDER)
    ]
    if not positions:
        return
    clean = [
        line
        for line in lines
        if not any(belongs(line, label) for label in DISPLAY_ORDER)
    ]
    clean[min(positions):min(positions)] = [
        line for label in DISPLAY_ORDER for line in rows[label]
    ]
    path.write_text("\n".join(clean) + "\n", encoding="utf-8")


def reorder_existing_families(path: Path) -> None:
    """Move open-weight column groups before the GPT groups."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if any(
        line.startswith(r"& & & \multicolumn{2}{c}{Qwen3-32B}")
        for line in lines
    ):
        return
    for i, line in enumerate(lines):
        if line.startswith("& & & "):
            lines[i] = (
                r"& & & \multicolumn{2}{c}{Qwen3-32B} & "
                r"\multicolumn{2}{c}{Gemma 4 31B} & "
                r"\multicolumn{3}{c}{GPT-4o} & "
                r"\multicolumn{2}{c}{GPT-5.6-sol} \\"
            )
        elif line.startswith(r"\cmidrule(lr){4-6}"):
            lines[i] = (
                r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} "
                r"\cmidrule(lr){8-10} \cmidrule(lr){11-12}"
            )
        elif line.startswith("Family & Tasks & "):
            cells = line.rsplit("\\\\", 1)[0].rstrip().split(" & ")
            lines[i] = " & ".join(
                cells[:3] + cells[8:12] + cells[3:8]
            ) + r" \\"
        elif line.startswith(r"\texttt{"):
            cells = line.rsplit("\\\\", 1)[0].rstrip().split(" & ")
            lines[i] = " & ".join(
                cells[:3] + cells[8:12] + cells[3:8]
            ) + r" \\"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qwen-suite", type=Path, default=REPO_ROOT / "results/qwen3_32b_test900"
    )
    parser.add_argument(
        "--qwen-tracks",
        type=Path,
        default=REPO_ROOT / "results/qwen3_32b_tracks_test900",
    )
    parser.add_argument(
        "--gemma-suite", type=Path, default=REPO_ROOT / "results/gemma4_31b_test900"
    )
    parser.add_argument(
        "--gemma-tracks",
        type=Path,
        default=REPO_ROOT / "results/gemma4_31b_tracks_test900",
    )
    parser.add_argument(
        "--qwen-amazon-suite",
        type=Path,
        default=REPO_ROOT / "results/amazon_qwen3_32b_test900",
    )
    parser.add_argument(
        "--qwen-amazon-tracks",
        type=Path,
        default=REPO_ROOT / "results/amazon_qwen3_32b_tracks_test900",
    )
    parser.add_argument(
        "--gemma-amazon-suite",
        type=Path,
        default=REPO_ROOT / "results/amazon_gemma4_31b_test900",
    )
    parser.add_argument(
        "--gemma-amazon-tracks",
        type=Path,
        default=REPO_ROOT / "results/amazon_gemma4_31b_tracks_test900",
    )
    parser.add_argument("--reports", type=Path, default=REPO_ROOT / "reports")
    parser.add_argument(
        "--out-dir", type=Path, default=WORKSPACE_ROOT / "MosaicRec_ICLR/generated"
    )
    parser.add_argument(
        "--reorder-only",
        action="store_true",
        help="Reorder checked-in result rows without loading local result caches.",
    )
    args = parser.parse_args()
    if args.reorder_only:
        for name in (
            "tab_main.tex",
            "tab_decomposition.tex",
            "tab_evidence.tex",
            "tab_construction_calibration.tex",
            "tab_solver_handoff.tex",
            "tab_second_domain.tex",
        ):
            reorder_existing_model_rows(args.out_dir / name)
        reorder_existing_families(args.out_dir / "tab_families.tex")
        return

    runs: Dict[str, Dict[str, Any]] = {}
    for model in MODELS:
        runs.update(load_model(args, model))
        runs.update(load_model(args, model, "_amazon"))
    stem = {"qwen": "qwen3_32b", "gemma": "gemma4_31b"}
    sem = {
        f"{model}{domain}_{cell}": load(
            args.reports
            / f"semantic_adequacy_{prefix}{stem[model]}{suffix}.json"
        )
        for model in MODELS
        for domain, prefix in (("", ""), ("_amazon", "amazon_"))
        for cell, suffix in (("hybrid", ""), ("e2e", "_e2e"))
    }
    handoff_rows = {
        (row["model"], row["domain"]): row
        for row in load(args.reports / "solver_handoff.json")
    }
    handoff = {
        f"{model}{domain}": handoff_rows[(LABELS[model], catalog)]
        for model in MODELS
        for domain, catalog in (("", "goodreads"), ("_amazon", "amazon"))
    }
    attribution = {
        (row["model"], row.get("domain", "goodreads")): row
        for row in load(args.reports / "failure_attribution.json")
    }
    strictness = {
        (row["model"], row.get("domain", "goodreads")): row
        for row in load(args.reports / "grounding_strictness.json")
    }

    def cells(model: str) -> Sequence[Dict[str, Any]]:
        return (
            runs[f"{model}_hybrid"],
            runs[f"{model}_e2e"],
            runs[f"{model}_gold"],
        )

    for model in MODELS:
        label = LABELS[model]
        hybrid, e2e, gold = cells(model)
        replace_prefixed_rows(
            args.out_dir / "tab_main.tex",
            (f"{label} parser", f"{label} end", f"{label},"),
            [
                main_row(f"{label} parser + solver", hybrid),
                main_row(f"{label} end-to-end", e2e),
                main_row(f"{label}, gold spec given", gold),
            ],
            "GPT-4o-mini parser",
        )
        attrib = attribution[(label, "goodreads")]
        strict = strictness[(label, "goodreads")]
        replace_prefixed_rows(
            args.out_dir / "tab_decomposition.tex",
            (f"{label} &",),
            [
                f"{label} & "
                f"{num(constraint(hybrid)['overall_pass_rate'])} & "
                f"{num(constraint(gold)['overall_pass_rate'])} & "
                f"{num(constraint(e2e)['overall_pass_rate'])} & "
                f"{num(sem[f'{model}_e2e']['summary']['semantic_soundness'])} & "
                f"{num(sem[f'{model}_e2e']['summary']['semantic_equivalence'])} & "
                f"{num(attrib['grounding_attributed_failure'])} & "
                f"{num(attrib['construction_attributed_failure'])} & "
                f"{num(attrib['fail_given_sound'])} & "
                f"{num(strict['fail_given_equivalent'])} \\\\"
            ],
            "GPT-4o-mini &",
        )
        evidence_rows = []
        for suffix, run, cell in (
            ("parser + solver", hybrid, "hybrid"),
            ("end-to-end", e2e, "e2e"),
        ):
            integration = summary(run)["integration"]
            evidence_rows.append(
                f"{label} {suffix} & "
                f"{num(integration.get('mean_evidence_coverage'))} & "
                f"{num(integration.get('mean_history_meta_coverage'))} & "
                f"{num(integration.get('mean_evidence_operationalized'))} & "
                f"{num(sem[f'{model}_{cell}']['summary']['semantic_soundness'])} \\\\"
            )
        replace_prefixed_rows(
            args.out_dir / "tab_evidence.tex",
            (f"{label} parser", f"{label} end"),
            evidence_rows,
            "GPT-4o-mini parser",
        )
        gold_families = constraint(gold)["per_family_pass_rate"]
        replace_prefixed_rows(
            args.out_dir / "tab_construction_calibration.tex",
            (f"{label} &",),
            [
                f"{label} & 12 & "
                f"{num(constraint(gold)['overall_pass_rate'])} & "
                f"{num(gold_families.get('long_tail'))} & "
                f"{num(gold_families.get('diversity'))} \\\\"
            ],
            "GPT-4o-mini &",
        )
        retitle(
            args.out_dir / "tab_solver_handoff.tex",
            r"\caption{A same-specification constructor counterfactual.",
            f"\\caption{{{HANDOFF}}}",
        )
        handoff_rows_tex = []
        for domain, catalog in (("", "Books"), ("_amazon", "Products")):
            h = handoff[f"{model}{domain}"]
            sound, unsound = h["sound_spec"], h["unsound_spec"]
            handoff_rows_tex.append(
                f"{label} & {catalog} & {sound['tasks']}/{unsound['tasks']} & "
                f"{num(sound['solver_csr'])} & {num(sound['direct_csr'])} & "
                f"{num(unsound['solver_csr'])} & "
                f"{num(unsound['direct_csr'])} & "
                f"{h['overall']['delta_direct_minus_solver']:+.3f} \\\\"
            )
        replace_prefixed_rows(
            args.out_dir / "tab_solver_handoff.tex",
            (f"{label} &",),
            handoff_rows_tex,
            "GPT-4o-mini &",
        )
        amz_attrib = attribution[(label, "amazon")]
        retitle(
            args.out_dir / "tab_second_domain.tex",
            r"\caption{Failure attribution on an independently built products catalog.",
            f"\\caption{{{REPLICATION}}}",
        )
        replace_prefixed_rows(
            args.out_dir / "tab_second_domain.tex",
            (f"{label} &",),
            [
                f"{label} & "
                f"{num(attrib['csr'])} & "
                f"{num(attrib['grounding_attributed_failure'])} & "
                f"{num(attrib['construction_attributed_failure'])} & "
                f"{num(amz_attrib['csr'])} & "
                f"{num(amz_attrib['grounding_attributed_failure'])} & "
                f"{num(amz_attrib['construction_attributed_failure'])} \\\\"
            ],
            "GPT-4o-mini &",
        )

    augment_families(args.out_dir / "tab_families.tex", runs)

    books_macros: List[str] = []
    products_macros: List[str] = []
    for model in MODELS:
        tag, label = MACRO_TAG[model], LABELS[model]
        hybrid, e2e, gold = cells(model)
        books_macros.extend(
            macro_lines(
                tag,
                hybrid,
                e2e,
                gold,
                sem[f"{model}_hybrid"],
                sem[f"{model}_e2e"],
                attribution[(label, "goodreads")],
                handoff[model],
            )
        )
        products_macros.extend(
            replication_macro_lines(
                tag,
                runs[f"{model}_amazon_hybrid"],
                runs[f"{model}_amazon_e2e"],
                runs[f"{model}_amazon_gold"],
                sem[f"{model}_amazon_e2e"],
                attribution[(label, "amazon")],
                handoff[f"{model}_amazon"],
            )
        )
    rewrite_owned_macros(args.out_dir / "macros.tex", books_macros)
    rewrite_owned_macros(args.out_dir / "macros_replication.tex", products_macros)

    for filename in (
        "tab_main.tex",
        "tab_decomposition.tex",
        "tab_families.tex",
        "tab_evidence.tex",
        "tab_construction_calibration.tex",
        "tab_solver_handoff.tex",
        "tab_second_domain.tex",
        "macros.tex",
        "macros_replication.tex",
    ):
        print(f"updated {args.out_dir / filename}")


if __name__ == "__main__":
    main()
