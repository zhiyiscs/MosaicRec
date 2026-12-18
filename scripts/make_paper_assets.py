"""Emit every table, figure and inline number the paper uses.

Each artifact is written as a LaTeX fragment under ``MosaicRec_ICLR/generated``
and pulled in with ``\\input``, so no result is ever transcribed by hand and a
re-run of the experiments propagates everywhere at once. The scaling fragment
references the vector PDF produced by ``MosaicRec_ICLR/scripts/plot_scaling.py``.

Usage::

    python scripts/make_paper_assets.py \
        --suite-dir results/main_test900 \
        --secondary-suite-dir results/mini_test900 \
        --out-dir ../MosaicRec_ICLR/generated
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "AgentRecBench"))

from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.itemstore import FrozenItemStore  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import PREDICATE_META, ConstraintSpec  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402
from scripts.paper_statistics import wilson_interval  # noqa: E402
from scripts.paper_captions import EVIDENCE, HANDOFF, CALIBRATION  # noqa: E402


def _load_sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


decomp = _load_sibling("analyze_error_decomposition")
evidence = _load_sibling("analyze_evidence_grounding")
attribution = _load_sibling("attribute_predicates")

# Display order and captions for the runs in the main table.
RUN_LABELS = [
    ("random-pool", "Random from pool"),
    ("popularity", "Most popular"),
    ("gold-setblind", "Item oracle + greedy cap"),
    ("rule-spec__solver", "Rule parser + solver"),
    ("mini::predicted-spec__solver", "GPT-4o-mini parser + solver"),
    ("mini::predicted-spec__llm", "GPT-4o-mini end-to-end"),
    ("mini::gold-spec__llm", "GPT-4o-mini, gold spec given"),
    ("predicted-spec__solver", "GPT-4o parser + solver"),
    ("predicted-spec__llm", "GPT-4o end-to-end"),
    ("gold-spec__llm", "GPT-4o, gold spec given"),
    ("sol::predicted-spec__solver", "GPT-5.6-sol parser + solver"),
    ("sol::predicted-spec__llm", "GPT-5.6-sol end-to-end"),
    ("sol::gold-spec__llm", "GPT-5.6-sol, gold spec given"),
    ("gold-spec__solver", "Gold spec + solver (oracle)"),
]

FAMILY_ORDER = [
    "preference", "count", "temporal", "interest",
    "keyword", "cross_source", "diversity", "long_tail",
]

TEX_ESCAPES = {"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#"}


def tex(s: str) -> str:
    return "".join(TEX_ESCAPES.get(c, c) for c in str(s))


def mono(s: str) -> str:
    return r"\texttt{" + tex(s) + "}"


def num(value: Optional[float], places: int = 3, dash: str = "--") -> str:
    return dash if value is None else f"{value:.{places}f}"


def _wrap(body: str, caption: str, label: str, spec: str, star: bool = False) -> str:
    del star
    spec = spec.removeprefix("@{}").removesuffix("@{}")
    return "\n".join(
        [
            "\\begin{table*}[!t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\small",
            "\\begin{tabular*}{\\textwidth}"
            f"{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}",
            "\\toprule",
            body,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table*}",
        ]
    )


# --------------------------------------------------------------------------
# T1: what the benchmark contains
# --------------------------------------------------------------------------
def table_benchmark(examples: List[Dict[str, Any]], full: List[Dict[str, Any]]) -> str:
    by_family: Dict[str, List[str]] = {}
    for field, meta in PREDICATE_META.items():
        by_family.setdefault(meta["family"], []).append(field)

    requirement = {
        "preference": "Include or exclude requested genres",
        "temporal": "Respect publication dates and prior reading",
        "interest": "Include or exclude requested shelves",
        "keyword": "Match a requested keyword",
        "cross_source": "Apply author, genre, or shelf facts derived from history",
        "count": "Meet set size and author or genre quotas",
        "diversity": "Limit genre concentration or require genre coverage",
        "long_tail": "Include enough long-tail items",
    }
    level = {
        "preference": "Item",
        "temporal": "Item",
        "interest": "Item",
        "keyword": "Item",
        "cross_source": "Both",
        "count": "Set",
        "diversity": "Set",
        "long_tail": "Set",
    }

    def family_counts(rows: Sequence[Dict[str, Any]]) -> Counter:
        counts: Counter = Counter()
        for ex in rows:
            spec = ex["constraints"]
            for family, fields in by_family.items():
                if any(spec.get(f) not in (None, [], {}, "") for f in fields):
                    counts[family] += 1
        return counts

    test_counts = family_counts(examples)

    lines = [
        "Family & Requirement & Level & Tasks \\\\",
        "\\midrule",
    ]
    display_order = (
        "preference", "temporal", "interest", "keyword",
        "cross_source", "count", "diversity", "long_tail",
    )
    for family in display_order:
        fields = by_family.get(family, [])
        if not fields:
            continue
        lines.append(
            f"{tex(family)} & {requirement[family]} & "
            f"{level[family]} & {test_counts[family]} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        "The eight constraint families in MosaicRec. \\emph{Level} indicates "
        "whether a requirement is checked on each item or on the returned set. "
        "Counts report tasks in the complete test split; one task may contain "
        "several families.",
        "tab:benchmark",
        "@{}lll r@{}",
        star=True,
    )


# --------------------------------------------------------------------------
# T2: main results
# --------------------------------------------------------------------------
def table_main(runs: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        "Agent & CSR & 95\\% CI & Viol. rate & R@10 & Jaccard & Tokens/task \\\\",
        "\\midrule",
    ]
    for name, label in RUN_LABELS:
        data = runs.get(name)
        if data is None:
            continue
        s = data["summary"]
        c = s["constraint"]
        n = s["num_tasks"]
        lo, hi = wilson_interval(round(c["overall_pass_rate"] * n), n)
        eff = s.get("efficiency") or {}
        tokens = eff.get("total_tokens")
        n = s.get("num_tasks") or 1
        tok = "--" if not tokens else f"{tokens / n:,.0f}"
        lines.append(
            f"{tex(label)} & {num(c['overall_pass_rate'])} & "
            f"[{num(lo)}, {num(hi)}] & "
            f"{num(c.get('mean_item_violation_rate'))} & "
            f"{num(s['quality'].get('recall@10'))} & "
            f"{num(s['quality'].get('jaccard'))} & {tok} \\\\"
        )
    n_tasks = max(
        (data.get("summary", {}).get("num_tasks", 0) for data in runs.values()),
        default=0,
    )
    return _wrap(
        "\n".join(lines),
        f"Constraint satisfaction on the complete {n_tasks}-task test split. "
        "CSR is the fraction "
        "of tasks whose returned set satisfies every predicate; the violation "
        "rate is the mean per-task fraction of returned items breaking at least one "
        "item-level predicate. Recall and Jaccard are measured against the "
        "reader's observed future items and are reported for context, not as "
        "the target. CSR intervals are two-sided 95\\% Wilson intervals over tasks.",
        "tab:main",
        "lccccccc"[:7],
        star=True,
    )


# --------------------------------------------------------------------------
# T3: the two-by-two
# --------------------------------------------------------------------------
CALIBRATION_ROWS = [
    ("gold-setblind", "Item oracle + greedy cap", "--"),
    ("gold-spec__greedy-repair", "Greedy + repair tool", "12"),
    ("gold-spec__verifier-search12", "Verifier-guided search", "12"),
    ("gold-spec__verifier-search100", "Verifier-guided search", "100"),
    ("gold-spec__verifier-search500", "Verifier-guided search", "500"),
    ("mini::gold-spec__llm", "GPT-4o-mini", "12"),
    ("gold-spec__llm", "GPT-4o", "12"),
    ("sol::gold-spec__llm", "GPT-5.6-sol", "12"),
    ("gold-spec__solver", "Exact solver (oracle)", "--"),
]


def table_construction_calibration(runs: Dict[str, Dict[str, Any]]) -> str:
    """Calibrate the gold-specification cell against model-free search.

    Agents in that cell can call the verifier, so the cell would be
    uninformative if simply calling it enough times solved the task. These rows
    price that out in verifier calls.
    """
    lines = [
        "Agent & Budget & CSR & \\texttt{long\\_tail} & \\texttt{diversity} \\\\",
        "\\midrule",
    ]
    for key, label, budget in CALIBRATION_ROWS:
        run = runs.get(key)
        if not run:
            continue
        c = run["summary"]["constraint"]
        fam = c["per_family_pass_rate"]
        if key in ("mini::gold-spec__llm", "gold-spec__solver"):
            lines.append("\\addlinespace")
        lines.append(
            f"{label} & {budget} & {num(c['overall_pass_rate'])} & "
            f"{num(fam.get('long_tail'))} & {num(fam.get('diversity'))} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        CALIBRATION,
        "tab:calibration",
        "llccc",
    )


def table_decomposition(
    res: Dict[str, Any],
    mini_res: Optional[Dict[str, Any]],
    semantic: Dict[str, Dict[str, Any]],
    semantic_decomp: Dict[str, Dict[str, Any]],
    sol_res: Optional[Dict[str, Any]] = None,
    failure_attrib: Optional[Dict[str, Dict[str, Any]]] = None,
    strictness: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    failure_attrib = failure_attrib or {}
    strictness = strictness or {}
    lines = [
        "& \\multicolumn{3}{c}{Observed CSR} & "
        "\\multicolumn{6}{c}{End-to-end run} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-10}",
        "Model & Pred+solver & Gold+LLM & End-to-end & Spec. sound & "
        "Spec. equiv & "
        "$F_{\\rm ground}$ & $F_{\\rm build}$ & "
        "$F_{\\rm build\\mid sound}$ & $F_{\\rm build\\mid equiv}$ \\\\",
        "\\midrule",
    ]
    # GPT subset of the shared Qwen, Gemma, mini, 4o, sol display order.
    for label, model_res in (
        ("GPT-4o-mini", mini_res),
        ("GPT-4o", res),
        ("GPT-5.6-sol", sol_res),
    ):
        if not model_res or model_res.get("missing_cells"):
            continue
        csr = model_res["csr"]
        # Every column right of the CSR block describes the same end-to-end
        # rollout, so soundness has to come from that run's specifications too.
        sem = semantic.get(f"{label} E2E") or {}
        att = failure_attrib.get(label) or {}
        strict = strictness.get(label) or {}
        lines.append(
            f"{label} & {num(csr.get('predicted-spec__solver'))} & "
            f"{num(csr.get('gold-spec__llm'))} & "
            f"{num(csr.get('predicted-spec__llm'))} & "
            f"{num(sem.get('semantic_soundness'))} & "
            f"{num(sem.get('semantic_equivalence'))} & "
            f"{num(att.get('grounding_attributed_failure'))} & "
            f"{num(att.get('construction_attributed_failure'))} & "
            f"{num(att.get('fail_given_sound'))} & "
            f"{num(strict.get('fail_given_equivalent'))} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        "Specification grounding versus set construction over the complete test "
        "split. The first three columns are observed CSR for three cells of the "
        "$2\\times2$ design; the omitted gold-specification solver cell is "
        "1.000. The six right-hand columns all describe the end-to-end run. "
        "\\emph{Spec. sound} asks whether \\emph{every} set the predicted "
        "specification admits satisfies gold and the prediction is feasible, $\\varnothing\\ne\\mathcal{S}(P)\\subseteq"
        "\\mathcal{S}(G)$; \\emph{Spec. equiv} additionally requires that no "
        "gold-valid set is excluded, $\\mathcal{S}(P)=\\mathcal{S}(G)$. "
        "$F_{\\rm ground}$ and $F_{\\rm build}$ partition "
        "the failures that run actually produced: $F_{\\rm ground}$ is "
        "the share of tasks that failed with an unsound specification and "
        "$F_{\\rm build}$ the share that failed despite a sound one, so the two "
        "are disjoint and sum to $1-\\mathrm{CSR}$ exactly. "
        "$F_{\\rm build\\mid sound}$ conditions on the specification being "
        "sound; these model-specific subsets need not have equal difficulty. "
        "$F_{\\rm build\\mid equiv}$ "
        "repeats that conditioning under the strict test, and the two agree to "
        "within \\StrictMaxShift{} everywhere "
        "(Table~\\ref{tab:strictness}). One minus soundness is not used "
        "as a loss: an unsound specification can still admit the set the agent "
        "returns, so it is not commensurable with an observed failure rate.",
        "tab:decomposition",
        "lccccccccc",
        star=True,
    )


# --------------------------------------------------------------------------
# T4: same-specification solver handoff
# --------------------------------------------------------------------------
def table_solver_handoff(rows: List[Dict[str, Any]]) -> str:
    """Render the strict constructor counterfactual.

    Each pair freezes the specification cached by the end-to-end rollout and
    changes only who constructs the set. This is stronger than comparing the
    separately sampled hybrid and end-to-end runs.
    """
    lines = [
        "& & & \\multicolumn{2}{c}{Sound specification} & "
        "\\multicolumn{2}{c}{Unsound specification} & \\\\",
        "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "Model & Catalog & $n_S/n_U$ & Solver & Direct & Solver & Direct & "
        "$\\Delta_{\\rm all}$ \\\\",
        "\\midrule",
    ]
    display_order = {
        ("GPT-4o-mini", "goodreads"): 0,
        ("GPT-4o", "goodreads"): 1,
        ("GPT-5.6-sol", "goodreads"): 2,
        ("GPT-5.6-sol", "amazon"): 3,
    }
    for row in sorted(
        rows,
        key=lambda item: display_order.get(
            (item["model"], item["domain"]), len(display_order)
        ),
    ):
        sound = row["sound_spec"]
        unsound = row["unsound_spec"]
        overall = row["overall"]
        catalog = "Books" if row["domain"] == "goodreads" else "Products"
        lines.append(
            f"{row['model']} & {catalog} & "
            f"{sound['tasks']}/{unsound['tasks']} & "
            f"{num(sound['solver_csr'])} & {num(sound['direct_csr'])} & "
            f"{num(unsound['solver_csr'])} & {num(unsound['direct_csr'])} & "
            f"{overall['delta_direct_minus_solver']:+.3f} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        HANDOFF,
        "tab:solver-handoff",
        "llrccccc",
        star=True,
    )


# --------------------------------------------------------------------------
# T5: per-family satisfaction
# --------------------------------------------------------------------------
_FAMILY_COLUMNS = [
    ("rule-spec__solver", "Rule"),
    ("predicted-spec__solver", "Pred+solver"),
    ("predicted-spec__llm", "End-to-end"),
    ("gold-spec__llm", "Gold+LLM"),
    ("sol::predicted-spec__llm", "End-to-end"),
    ("sol::gold-spec__llm", "Gold+LLM"),
]


def table_families(runs: Dict[str, Any], min_tasks: int = 30) -> str:
    def constraint(name):
        return ((runs.get(name) or {}).get("summary") or {}).get("constraint") or {}

    counts = constraint("gold-spec__solver").get("per_family_num_tasks") or {}
    header = " & ".join(label for _, label in _FAMILY_COLUMNS)
    # The two model groups repeat column names, so they need a spanning header.
    n_sol = sum(1 for name, _ in _FAMILY_COLUMNS if name.startswith("sol::"))
    n_main = len(_FAMILY_COLUMNS) - n_sol - 1  # the rule parser stands alone
    first_main = 4
    first_sol = first_main + n_main
    lines = [
        f"& & & \\multicolumn{{{n_main}}}{{c}}{{GPT-4o}} & "
        f"\\multicolumn{{{n_sol}}}{{c}}{{GPT-5.6-sol}} \\\\",
        f"\\cmidrule(lr){{{first_main}-{first_sol - 1}}} "
        f"\\cmidrule(lr){{{first_sol}-{first_sol + n_sol - 1}}}",
        f"Family & Tasks & {header} \\\\",
        "\\midrule",
    ]
    for family in sorted(counts, key=lambda f: -counts[f]):
        if counts[family] < min_tasks:
            continue
        cells = []
        for name, _ in _FAMILY_COLUMNS:
            rate = (constraint(name).get("per_family_pass_rate") or {}).get(family)
            cells.append(num(rate))
        lines.append(
            f"{mono(family)} & {counts[family]} & " + " & ".join(cells) + " \\\\"
        )
    return _wrap(
        "\n".join(lines),
        "Per-family satisfaction. A family counts as satisfied when every one of "
        "its predicates holds, so a task can appear as a failure in several "
        "columns. The gold-specification columns isolate families the agent "
        "cannot satisfy even when told exactly what to satisfy, and the "
        "difference between the two models there is the whole of the "
        "construction gap. Families active "
        f"in fewer than {min_tasks} test tasks are omitted; none are.",
        "tab:families",
        "lr" + "c" * len(_FAMILY_COLUMNS),
    )


# --------------------------------------------------------------------------
# T4: evidence layers
# --------------------------------------------------------------------------
def table_evidence(
    rows: Dict[str, Dict[str, Any]],
    semantic_by_run: Dict[str, Dict[str, Any]],
) -> str:
    lines = [
        "Agent & Source reached & Entities resolved & Operationalized & "
        "Spec. sound \\\\",
        "\\midrule",
    ]
    for name, label in RUN_LABELS:
        stats = rows.get(name)
        if not stats:
            continue
        # An agent handed the gold specification has nothing to operationalize
        # and nothing to be adequate about: both columns are 1.000 by
        # construction. Printing them invites the reader to compare a measured
        # number against a tautology.
        given_gold = "gold-spec__llm" in name
        if given_gold:
            continue
        soundness = num(
            (semantic_by_run.get(name) or {}).get("semantic_soundness")
        )
        lines.append(
            f"{tex(label)} & {num(stats.get('source_coverage'))} & "
            f"{num(stats.get('entities_resolved'))} & "
            f"{num(stats.get('operationalized'))} & {soundness} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        EVIDENCE,
        "tab:evidence",
        "lcccc",
        star=True,
    )


# --------------------------------------------------------------------------
# T5: which predicate errors cost tasks
# --------------------------------------------------------------------------
def table_attribution(res: Dict[str, Any], min_wrong: int = 5) -> str:
    lines = [
        "Predicate & Family & Wrong & Sufficient & Necessary \\\\",
        "\\midrule",
    ]
    for r in res["rows"]:
        if r["wrong"] < min_wrong:
            continue
        s_lo, s_hi = r["sufficiency_ci"]
        nec = "--"
        if r["necessity"] is not None:
            n_lo, n_hi = r["necessity_ci"]
            nec = f"{r['necessity']:.2f} [{n_lo:.2f}, {n_hi:.2f}]"
        lines.append(
            f"{mono(r['predicate'])} & {tex(r['family'])} & {r['wrong']} & "
            f"{r['sufficiency']:.2f} [{s_lo:.2f}, {s_hi:.2f}] & {nec} \\\\"
        )
    return _wrap(
        "\n".join(lines),
        "Not every wrong predicate costs a task. \\emph{Sufficient} is the share "
        "of tasks where injecting the agent's value into an otherwise correct "
        "specification loses the task by itself; \\emph{necessary} is the share "
        "of lost tasks that restoring this predicate alone wins back. Predicates "
        "wrong on fewer than "
        f"{min_wrong} tasks are omitted. Brackets are Wilson intervals.",
        "tab:attribution",
        "llrcc",
    )


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _scaling_figure(
    _runs: Dict[str, Dict[str, Any]],
    _panels: List[tuple],
    caption: str,
    label: str,
) -> str:
    """Reference the vector figure produced by the paper's Matplotlib script."""
    return "\n".join(
        [
            "\\begin{figure*}[t]",
            "\\centering",
            "\\includegraphics[width=\\textwidth]{figures/fig_scaling.pdf}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\end{figure*}",
        ]
    )


STAGE_ORDER = ["success", "understanding", "acquisition", "verification", "execution"]


def figure_failure_stages(runs: Dict[str, Dict[str, Any]]) -> str:
    names = [
        (n, l) for n, l in RUN_LABELS
        if n in runs and (runs[n]["summary"].get("integration") or {}).get("failure_stages")
    ]
    names = [(n, l) for n, l in names if n not in ("random-pool", "popularity", "gold-setblind")]
    coords = {stage: [] for stage in STAGE_ORDER}
    ticks = []
    for i, (name, label) in enumerate(names):
        stages = runs[name]["summary"]["integration"]["failure_stages"]
        total = sum(stages.values()) or 1
        ticks.append(tex(label))
        for stage in STAGE_ORDER:
            coords[stage].append(f"({i},{stages.get(stage, 0) / total:.4f})")
    plots = "\n".join(
        f"\\addplot+[ybar,bar width=14pt] coordinates {{{' '.join(coords[s])}}};\n"
        f"\\addlegendentry{{{s}}}"
        for s in STAGE_ORDER
        if any(float(c.split(',')[1].rstrip(')')) > 0 for c in coords[s])
    )
    return "\n".join(
        [
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{axis}[",
            "  ybar stacked, width=\\columnwidth, height=0.7\\columnwidth,",
            "  ymin=0, ymax=1, ylabel={Share of tasks},",
            f"  symbolic x coords={{{','.join(str(i) for i in range(len(ticks)))}}},",
            "  xtick=data,",
            # Each label is braced: several contain a comma, which pgfplots
            # would otherwise read as a label separator.
            f"  xticklabels={{{','.join('{%s}' % t for t in ticks)}}},",
            "  x tick label style={rotate=25, anchor=east, font=\\scriptsize},",
            "  legend style={font=\\scriptsize, at={(0.5,-0.42)}, anchor=north, "
            "legend columns=3, draw=none},",
            "  label style={font=\\small},",
            "]",
            plots,
            "\\end{axis}",
            "\\end{tikzpicture}",
            "\\caption{Where each pipeline loses tasks. \\emph{Understanding} "
            "means the predicted specification already disagreed with the "
            "request; \\emph{execution} means the specification was right and "
            "the returned set still violated it.}",
            "\\label{fig:stages}",
            "\\end{figure}",
        ]
    )


# --------------------------------------------------------------------------
# Inline macros
# --------------------------------------------------------------------------
def macros(
    runs: Dict[str, Dict[str, Any]],
    res: Dict[str, Any],
    mini_res: Optional[Dict[str, Any]],
    semantic: Dict[str, Dict[str, Any]],
    semantic_decomp: Dict[str, Dict[str, Any]],
    egsa: Dict[str, Any],
    attrib: Dict[str, Any],
    examples: List[Dict[str, Any]],
    sol_res: Optional[Dict[str, Any]] = None,
    failure_attrib: Optional[Dict[str, Dict[str, Any]]] = None,
    solver_handoff: Optional[List[Dict[str, Any]]] = None,
) -> str:
    out: List[str] = [
        "% Generated by scripts/make_paper_assets.py -- do not edit.",
    ]

    def define(name: str, value: str) -> None:
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def csr(name: str) -> Optional[float]:
        data = runs.get(name)
        return None if data is None else data["summary"]["constraint"]["overall_pass_rate"]

    define("NTest", str(len(examples)))
    for name, macro in (
        ("gold-spec__solver", "CsrOracle"),
        ("rule-spec__solver", "CsrRule"),
        ("predicted-spec__solver", "CsrHybrid"),
        ("predicted-spec__llm", "CsrEndToEnd"),
        ("gold-spec__llm", "CsrGoldSpecLLM"),
        ("popularity", "CsrPopularity"),
        ("random-pool", "CsrRandom"),
        ("gold-setblind", "CsrSetBlind"),
    ):
        define(macro, num(csr(name)))

    for name, macro in (
        ("mini::predicted-spec__solver", "CsrMiniHybrid"),
        ("mini::predicted-spec__llm", "CsrMiniEndToEnd"),
        ("mini::gold-spec__llm", "CsrMiniGoldSpecLLM"),
        ("sol::predicted-spec__solver", "CsrSolHybrid"),
        ("sol::predicted-spec__llm", "CsrSolEndToEnd"),
        ("sol::gold-spec__llm", "CsrSolGoldSpecLLM"),
    ):
        define(macro, num(csr(name)))

    terms = res.get("terms") or {}
    if "construction" in terms:
        define("ErrConstruction", num(terms["construction"]["value"]))

    mini_terms = (mini_res or {}).get("terms") or {}
    if "construction" in mini_terms:
        define("ErrMiniConstruction", num(mini_terms["construction"]["value"]))

    sol_terms = (sol_res or {}).get("terms") or {}
    if "construction" in sol_terms:
        define("ErrSolConstruction", num(sol_terms["construction"]["value"]))

    for label, prefix in (
        ("GPT-4o", ""),
        ("GPT-4o-mini", "Mini"),
        ("GPT-5.6-sol", "Sol"),
    ):
        sem = semantic.get(label) or {}
        sem_dec = semantic_decomp.get(label) or {}
        define(f"Spec{prefix}Sound", num(sem.get("semantic_soundness")))
        define(f"Spec{prefix}Equiv", num(sem.get("semantic_equivalence")))
        define(
            f"Err{prefix}Grounding",
            num(sem_dec.get("semantic_grounding_loss")),
        )
        define(
            f"Err{prefix}GroundingLo",
            num((sem_dec.get("semantic_grounding_loss_95_ci") or [None, None])[0]),
        )
        define(
            f"Err{prefix}GroundingHi",
            num((sem_dec.get("semantic_grounding_loss_95_ci") or [None, None])[1]),
        )
        define(
            f"Err{prefix}ConstructionLo",
            num((sem_dec.get("construction_loss_95_ci") or [None, None])[0]),
        )
        define(
            f"Err{prefix}ConstructionHi",
            num((sem_dec.get("construction_loss_95_ci") or [None, None])[1]),
        )
        define(
            f"{prefix}ConstructionGroundingGap",
            num(sem_dec.get("construction_minus_grounding_loss")),
        )
        define(
            f"{prefix}ConstructionGroundingGapLo",
            num((sem_dec.get("paired_bootstrap_95_ci") or [None, None])[0]),
        )
        define(
            f"{prefix}ConstructionGroundingGapHi",
            num((sem_dec.get("paired_bootstrap_95_ci") or [None, None])[1]),
        )
        define(
            f"{prefix}UnsatisfiableSpecs",
            str((sem.get("classification") or {}).get("unsatisfiable", 0)),
        )
        define(
            f"{prefix}UnsoundSpecs",
            str((sem.get("classification") or {}).get("unsound", 0)),
        )
        define(
            f"{prefix}LuckyExecPasses",
            str(sem.get("run_passes_despite_unsound_spec", 0)),
        )
        # Where grounding is the larger loss the prose reads better with the
        # difference stated in the positive direction.
        if prefix and sem_dec.get("construction_minus_grounding_loss") is not None:
            define(
                f"{prefix}GroundingConstructionGap",
                num(-sem_dec["construction_minus_grounding_loss"]),
            )

    # Source coverage counts every source the rollout touched, so a parse-only
    # trajectory scores differently from one that goes on to build the set.
    for key, macro in (
        ("sol::predicted-spec__solver", "EvidenceSolHybridSource"),
        ("sol::predicted-spec__llm", "EvidenceSolEndSource"),
    ):
        run = runs.get(key)
        if run:
            define(
                macro,
                num(run["summary"]["integration"]["mean_evidence_coverage"]),
            )

    # Model-free calibration of the gold-specification cell.
    for key, macro in (
        ("gold-spec__greedy-repair", "CalibRepair"),
        ("gold-spec__verifier-search12", "CalibSearchMatched"),
        ("gold-spec__verifier-search100", "CalibSearchHundred"),
        ("gold-spec__verifier-search500", "CalibSearchFive"),
    ):
        run = runs.get(key)
        if run:
            define(macro, num(run["summary"]["constraint"]["overall_pass_rate"]))

    # Same-scale attribution of the failures the end-to-end run produced. The
    # soundness-based losses above are kept for the appendix discussion of why
    # they cannot be subtracted from an observed rate.
    for label, prefix in (
        ("GPT-4o", ""),
        ("GPT-4o-mini", "Mini"),
        ("GPT-5.6-sol", "Sol"),
    ):
        att = (failure_attrib or {}).get(label) or {}
        for field, macro in (
            ("grounding_attributed_failure", "Ground"),
            ("construction_attributed_failure", "Build"),
            ("fail_given_sound", "BuildGivenSound"),
        ):
            define(f"Attr{prefix}{macro}", num(att.get(field)))
            ci = att.get(f"{field}_95_ci") or [None, None]
            define(f"Attr{prefix}{macro}Lo", num(ci[0]))
            define(f"Attr{prefix}{macro}Hi", num(ci[1]))
        define(f"Attr{prefix}Unsound", num(att.get("unsound_rate")))
        define(f"Attr{prefix}NumSound", str(att.get("num_sound", 0)))
        define(
            f"Attr{prefix}BuildMinusGround",
            num(att.get("construction_minus_grounding")),
        )
        gap_ci = att.get("construction_minus_grounding_95_ci") or [None, None]
        define(f"Attr{prefix}BuildMinusGroundLo", num(gap_ci[0]))
        define(f"Attr{prefix}BuildMinusGroundHi", num(gap_ci[1]))

    for label, prefix in (
        ("GPT-4o E2E", "End"),
        ("GPT-4o-mini E2E", "MiniEnd"),
        ("GPT-5.6-sol E2E", "SolEnd"),
    ):
        sem = semantic.get(label) or {}
        define(f"Spec{prefix}Sound", num(sem.get("semantic_soundness")))
        define(f"Spec{prefix}Equiv", num(sem.get("semantic_equivalence")))

    define("SelfCheckRate", num(egsa.get("offline")))
    define("SelfCheckAgree", str(egsa.get("agree", 0)))
    define("SelfCheckTotal", str(egsa.get("n", 0)))

    define("AttribFailed", str(attrib.get("n_failed", 0)))
    define("AttribRecovered", str(attrib.get("single_fault_recoveries", 0)))

    # Prevalence facts quoted in the introduction. "Compositional" excludes the
    # cardinality and per-author caps, which every task carries, so the count
    # reflects tasks with a genuinely additional set-level requirement.
    compositional = {
        "max_per_genre",
        "min_distinct_genres",
        "min_long_tail_items",
        "min_new_authors",
    }
    cross = {
        "exclude_read_authors",
        "min_new_authors",
        "exclude_history_genres",
        "require_history_shelves",
    }
    n_comp = n_cross = 0
    for ex in examples:
        spec = ConstraintSpec.from_dict(ex["constraints"])
        active = {a["predicate"] for a in spec.source_annotated_constraints()}
        n_comp += bool(active & compositional)
        n_cross += bool(active & cross)
    define("NCompositional", str(n_comp))
    define("NCrossSource", str(n_cross))

    # Provenance facts about the observed-behavior baseline, used in the intro.
    compat = [
        ex["groundtruth"].get("constraint_compatible_future")
        for ex in examples
        if ex["groundtruth"].get("constraint_compatible_future") is not None
    ]
    if compat:
        define("CompatFuture", num(sum(compat) / len(compat)))
    unobs = (
        (runs.get("gold-spec__solver") or {}).get("summary", {})
        .get("behavioral_alignment", {})
        .get("valid_but_unobserved_rate")
    )
    define("ValidUnobserved", num(unobs))

    # Same-specification solver handoff. These values are a strict
    # counterfactual: only the constructor changes after the specification is
    # frozen, unlike the separately sampled hybrid and end-to-end runs.
    handoff_by_key = {
        (row["model"], row["domain"]): row for row in (solver_handoff or [])
    }
    for key, prefix in (
        (("GPT-5.6-sol", "goodreads"), "HandoffSol"),
        (("GPT-5.6-sol", "amazon"), "HandoffAmzSol"),
        (("GPT-4o", "goodreads"), "Handoff"),
        (("GPT-4o-mini", "goodreads"), "HandoffMini"),
    ):
        row = handoff_by_key.get(key) or {}
        overall = row.get("overall") or {}
        sound = row.get("sound_spec") or {}
        unsound = row.get("unsound_spec") or {}
        define(f"{prefix}Solver", num(overall.get("solver_csr")))
        define(f"{prefix}Direct", num(overall.get("direct_csr")))
        define(f"{prefix}Delta", num(overall.get("delta_direct_minus_solver")))
        define(f"{prefix}DirectOnly", str(overall.get("only_direct_passes", 0)))
        define(f"{prefix}SolverOnly", str(overall.get("only_solver_passes", 0)))
        p_value = overall.get("mcnemar_p")
        if p_value:
            exponent = int(f"{p_value:.2e}".split("e")[1])
            mantissa = float(f"{p_value:.2e}".split("e")[0])
            define(f"{prefix}P", f"{mantissa:.2f}\\times 10^{{{exponent}}}")
        define(f"{prefix}SoundSolver", num(sound.get("solver_csr")))
        define(f"{prefix}SoundDirect", num(sound.get("direct_csr")))
        define(f"{prefix}UnsoundSolver", num(unsound.get("solver_csr")))
        define(f"{prefix}UnsoundDirect", num(unsound.get("direct_csr")))
    return "\n".join(out) + "\n"


def egsa_self_check(
    runs: Dict[str, Dict[str, Any]], examples_by_id, get_meta, solver
) -> Dict[str, Any]:
    """Offline replay of the parser's spec vs. the measured hybrid CSR.

    The hybrid agent is exactly "predicted spec, executed by the solver", so
    replaying it offline has to reproduce its online score task by task.
    Anything less means the offline pipeline is not measuring what it claims.
    """
    data = runs.get("predicted-spec__solver")
    if data is None:
        return {}
    agree = n = 0
    offline_hits = online_hits = 0
    for row in data.get("per_task") or []:
        ex = examples_by_id.get(row.get("task_id"))
        predicted = row.get("predicted_spec")
        if ex is None or not predicted:
            continue
        offline = evidence.spec_is_adequate(
            predicted, ex["constraints"], ex["task"]["candidate_list"], get_meta, solver
        )
        online = bool(row.get("constraint_overall_pass"))
        n += 1
        offline_hits += 1 if offline else 0
        online_hits += 1 if online else 0
        agree += 1 if bool(offline) == online else 0
    return {
        "n": n,
        "agree": agree,
        "offline": offline_hits / n if n else None,
        "online": online_hits / n if n else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite-dir", type=Path, default=REPO_ROOT / "results" / "main_test900"
    )
    p.add_argument(
        "--secondary-suite-dir",
        type=Path,
        default=REPO_ROOT / "results" / "mini_test900",
    )
    p.add_argument(
        "--tertiary-suite-dir",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "sol_test900",
    )
    p.add_argument(
        "--split-dir", type=Path, default=REPO_ROOT / "data" / "goodreads"
    )
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--partition", default="test")
    p.add_argument("--limit", type=int, default=900)
    p.add_argument("--attribution-run", default="predicted-spec__llm")
    p.add_argument(
        "--out-dir", type=Path, default=WORKSPACE_ROOT / "MosaicRec_ICLR" / "generated"
    )
    p.add_argument(
        "--semantic-gpt4o",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_gpt4o.json",
    )
    p.add_argument(
        "--semantic-gpt4o-e2e",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_gpt4o_e2e.json",
    )
    p.add_argument(
        "--semantic-mini",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_gpt4o_mini.json",
    )
    p.add_argument(
        "--semantic-mini-e2e",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_gpt4o_mini_e2e.json",
    )
    p.add_argument(
        "--semantic-sol",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_sol.json",
    )
    p.add_argument(
        "--semantic-sol-e2e",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_adequacy_sol_e2e.json",
    )
    p.add_argument(
        "--failure-attribution",
        type=Path,
        default=REPO_ROOT / "reports" / "failure_attribution.json",
    )
    p.add_argument(
        "--semantic-decomposition",
        type=Path,
        default=REPO_ROOT / "reports" / "semantic_decomposition.json",
    )
    p.add_argument(
        "--solver-handoff",
        type=Path,
        default=REPO_ROOT / "reports" / "solver_handoff.json",
    )
    p.add_argument(
        "--grounding-strictness",
        type=Path,
        default=REPO_ROOT / "reports" / "grounding_strictness.json",
    )
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()

    store = FrozenItemStore.load(args.split_dir)
    if store is not None:
        get_meta = store.get
    else:
        from websocietysimulator.tools import CacheInteractionTool

        cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
        meta_cache: Dict[str, Any] = {}

        def get_meta(item_id: str):
            if item_id not in meta_cache:
                meta_cache[item_id] = normalize_item(cache.get_item(item_id=item_id))
            return meta_cache[item_id]

    examples = load_examples(args.split_dir, limit=args.limit, partition=args.partition)
    examples_by_id = {ex["task"]["task_id"]: ex for ex in examples}
    full = load_examples(args.split_dir, limit=None, partition="all")
    solver = ConstrainedSetSolver()

    runs: Dict[str, Dict[str, Any]] = {}
    for path in sorted(args.suite_dir.glob("*.json")):
        if path.name.endswith(".preds.json"):
            continue
        runs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    if args.secondary_suite_dir:
        for path in sorted(args.secondary_suite_dir.glob("*.json")):
            if path.name.endswith(".preds.json"):
                continue
            runs[f"mini::{path.stem}"] = json.loads(path.read_text(encoding="utf-8"))
    if args.tertiary_suite_dir and args.tertiary_suite_dir.exists():
        for path in sorted(args.tertiary_suite_dir.glob("*.json")):
            if path.name.endswith(".preds.json"):
                continue
            runs[f"sol::{path.stem}"] = json.loads(path.read_text(encoding="utf-8"))
    if not runs:
        raise SystemExit(f"no results in {args.suite_dir}")

    main_cells = decomp.load_cells(args.suite_dir)
    res = decomp.decompose(main_cells, args.bootstrap, 20240727)

    def _secondary_decomposition(suite_dir: Optional[Path]):
        # These suites only contain the language-model cells; the feasibility
        # oracle is model-independent and is borrowed from the main suite.
        if not suite_dir or not suite_dir.exists():
            return None
        cells = decomp.load_cells(suite_dir)
        cells["gold-spec__solver"] = main_cells["gold-spec__solver"]
        return decomp.decompose(cells, args.bootstrap, 20240727)

    mini_res = _secondary_decomposition(args.secondary_suite_dir)
    sol_res = _secondary_decomposition(args.tertiary_suite_dir)

    ev_rows: Dict[str, Dict[str, Any]] = {}
    for name, data in runs.items():
        per_task = data.get("per_task") or []
        if not any(r.get("predicted_spec") for r in per_task):
            continue
        stats = evidence.analyze_run(
            per_task, examples_by_id, get_meta, solver, 1.0,
            solver_backed=name.endswith("__solver"),
        )["slices"]["all tasks"]
        integration = data["summary"].get("integration") or {}
        stats["source_coverage"] = integration.get("mean_evidence_coverage")
        stats["entities_resolved"] = integration.get("mean_history_meta_coverage")
        stats["operationalized"] = integration.get("mean_evidence_operationalized")
        ev_rows[name] = stats

    attrib_data = runs.get(args.attribution_run)
    attrib = (
        attribution.analyze(attrib_data.get("per_task") or [], examples_by_id, get_meta, solver)
        if attrib_data
        else {"rows": [], "n_failed": 0, "single_fault_recoveries": 0}
    )

    egsa = egsa_self_check(runs, examples_by_id, get_meta, solver)

    semantic_paths = {
        "GPT-4o": args.semantic_gpt4o,
        "GPT-4o E2E": args.semantic_gpt4o_e2e,
        "GPT-4o-mini": args.semantic_mini,
        "GPT-4o-mini E2E": args.semantic_mini_e2e,
        "GPT-5.6-sol": args.semantic_sol,
        "GPT-5.6-sol E2E": args.semantic_sol_e2e,
    }
    missing_semantic = [str(path) for path in semantic_paths.values() if not path.exists()]
    if missing_semantic or not args.semantic_decomposition.exists():
        missing = missing_semantic + (
            [] if args.semantic_decomposition.exists()
            else [str(args.semantic_decomposition)]
        )
        raise SystemExit(
            "semantic reports are required; generate the missing files first: "
            + ", ".join(missing)
        )
    semantic = {
        label: json.loads(path.read_text(encoding="utf-8"))["summary"]
        for label, path in semantic_paths.items()
    }
    semantic_decomp = {
        row["model"]: row
        for row in json.loads(
            args.semantic_decomposition.read_text(encoding="utf-8")
        )
    }
    if not args.failure_attribution.exists():
        raise SystemExit(
            "failure attribution is required; run "
            "scripts/analyze_failure_attribution.py first"
        )
    failure_attrib = {
        row["model"]: row
        for row in json.loads(args.failure_attribution.read_text(encoding="utf-8"))
        if row.get("domain", "goodreads") == "goodreads"
    }
    if not args.solver_handoff.exists():
        raise SystemExit(
            "same-spec solver handoff report is required; run "
            "scripts/analyze_solver_handoff.py first"
        )
    solver_handoff = json.loads(args.solver_handoff.read_text(encoding="utf-8"))
    if not args.grounding_strictness.exists():
        raise SystemExit(
            "grounding strictness report is required; run "
            "scripts/analyze_grounding_strictness.py first"
        )
    strictness = {
        row["model"]: row
        for row in json.loads(
            args.grounding_strictness.read_text(encoding="utf-8")
        )
        if row.get("domain", "goodreads") == "goodreads"
    }
    semantic_by_run = {
        "predicted-spec__solver": semantic["GPT-4o"],
        "predicted-spec__llm": semantic["GPT-4o E2E"],
        "mini::predicted-spec__solver": semantic["GPT-4o-mini"],
        "mini::predicted-spec__llm": semantic["GPT-4o-mini E2E"],
        "sol::predicted-spec__solver": semantic["GPT-5.6-sol"],
        "sol::predicted-spec__llm": semantic["GPT-5.6-sol E2E"],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    assets = {
        "tab_benchmark.tex": table_benchmark(examples, full),
        "tab_main.tex": table_main(runs),
        "tab_construction_calibration.tex": table_construction_calibration(runs),
        "tab_decomposition.tex": table_decomposition(
            res, mini_res, semantic, semantic_decomp, sol_res, failure_attrib,
            strictness,
        ),
        "tab_solver_handoff.tex": table_solver_handoff(solver_handoff),
        "tab_evidence.tex": table_evidence(ev_rows, semantic_by_run),
        "tab_families.tex": table_families(runs),
        "tab_attribution.tex": table_attribution(attrib),
        "fig_scaling.tex": _scaling_figure(
            runs,
            [
                ("by_num_constraints", "Active constraint families"),
                ("by_num_cross_source_joins", "Cross-source joins"),
            ],
            "Satisfaction against the number of constraint families combined "
            "(left) and the number of cross-source joins required (right). "
            "Curves report end-to-end CSR for all five evaluated models; error "
            "bars are 95\\% Wilson intervals and slices with fewer than ten "
            "tasks are omitted. The intervals quantify task sampling, not "
            "rollout variance. Every task is certified feasible, so the plot "
            "describes an association with task composition rather than a "
            "causal effect of complexity.",
            "fig:scaling",
        ),
        "macros.tex": macros(
            runs, res, mini_res, semantic, semantic_decomp, egsa, attrib, examples,
            sol_res, failure_attrib, solver_handoff,
        ),
    }
    for filename, content in assets.items():
        (args.out_dir / filename).write_text(content.rstrip() + "\n", encoding="utf-8")
        print(f"wrote {args.out_dir / filename}")

    print("\nEGSA self-check:", json.dumps(egsa, indent=1))


if __name__ == "__main__":
    main()
