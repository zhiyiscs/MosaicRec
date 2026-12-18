#!/usr/bin/env python3
"""How do model constructors recover from infeasible predicted specifications?

For every end-to-end rollout whose cached specification is unsatisfiable, the
self-check log records each proposal the constructor sent to the verifier and
the verifier's per-family report. An unsatisfiable specification can never pass
that verifier, so any gold-valid answer on such a task was produced against a
failing report. The script counts, per model and catalog, how many infeasible
specifications there are, how many end in a gold-valid set, how many of those
were the constructor's first proposal, which family of its own specification the
verifier flagged on the submitted set, and which gold family the unrecovered
sets violate.

Usage: python scripts/analyze_recovery.py
Reads results/<suite>/predicted-spec__llm.json and reports/semantic_adequacy_*.json;
writes reports/recovery_mechanism.json and the paper's generated/tab_recovery.tex.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "MosaicRec_ICLR"
SUITES = [
    ("Qwen3-32B", "Books", "qwen3_32b_test900", "qwen3_32b_e2e"),
    ("Gemma 4 31B", "Books", "gemma4_31b_test900", "gemma4_31b_e2e"),
    ("GPT-4o-mini", "Books", "mini_test900", "gpt4o_mini_e2e"),
    ("GPT-4o", "Books", "main_test900", "gpt4o_e2e"),
    ("GPT-5.6-sol", "Books", "sol_test900", "sol_e2e"),
    ("Qwen3-32B", "Products", "amazon_qwen3_32b_test900", "amazon_qwen3_32b_e2e"),
    ("Gemma 4 31B", "Products", "amazon_gemma4_31b_test900", "amazon_gemma4_31b_e2e"),
    ("GPT-4o-mini", "Products", "amazon_mini_test900", "amazon_mini_e2e"),
    ("GPT-4o", "Products", "amazon_main_test900", "amazon_main_e2e"),
    ("GPT-5.6-sol", "Products", "amazon_sol_test900", "amazon_sol_e2e"),
]


def analyze(model, catalog, suite, report):
    run_path = REPO / "results" / suite / "predicted-spec__llm.json"
    if not run_path.exists():
        return None
    run = json.loads(run_path.read_text())
    per_task = {t["task_id"]: t for t in run["per_task"]}
    sem = {s["task_id"]: s for s in json.loads((REPO / "reports" / f"semantic_adequacy_{report}.json").read_text())["per_task"]}
    infeasible = [t for t, s in sem.items() if s["classification"] == "unsatisfiable"]
    recovered = [t for t in infeasible if sem[t]["observed_run_pass"]]
    failed = [t for t in infeasible if not sem[t]["observed_run_pass"]]
    checks = lambda t: per_task[t]["self_checks"]
    verifier_pass = sum(any(c["report"].get("overall_pass") for c in checks(t)) for t in infeasible)
    first_proposal = sum(1 for t in recovered if len(checks(t)) <= 1)
    own_flag = Counter(f for t in recovered if checks(t) for f, v in checks(t)[-1]["report"]["per_family"].items() if not v.get("pass", True))
    gold_fail = Counter(f for t in failed for f, v in per_task[t]["per_family_pass"].items() if not v)
    cause = Counter(sem[t]["reverse_counterexample_predicate"] for t in infeasible)
    return {
        "model": model, "catalog": catalog, "infeasible": len(infeasible), "recovered": len(recovered),
        "verifier_ever_passed": verifier_pass, "recovered_first_proposal": first_proposal,
        "recovered_median_proposals": statistics.median(len(checks(t)) for t in recovered) if recovered else None,
        "recovered_own_family_flagged": dict(own_flag.most_common()),
        "infeasible_cause_predicate": dict(cause.most_common()),
        "unrecovered_gold_family_failed": dict(gold_fail.most_common()),
    }


def main():
    rows = [r for r in (analyze(*s) for s in SUITES) if r]
    (REPO / "reports" / "recovery_mechanism.json").write_text(json.dumps(rows, indent=1))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Recovery from infeasible predicted specifications. An infeasible specification cannot pass the agent's own verifier, so every gold-valid answer on these tasks was submitted against a failing check. First proposal: recovered tasks whose submitted set was the first one checked. Flagged: the family of the agent's own specification that the verifier reported violated on the submitted set. Unrecovered sets are described by the gold family they violate. Open-weight models await cached rollouts.}",
             r"\label{tab:recovery}", r"\begin{tabular}{@{}llrrrll@{}}", r"\toprule",
             r"Model & Catalog & Infeasible & Recovered & First proposal & Flagged & Unrecovered fail on \\", r"\midrule"]
    short = {"preference": "pref.", "long_tail": "long-tail", "cross_source": "cross-src", "diversity": "diversity", "count": "count", "interest": "interest", "temporal": "temporal", "keyword": "keyword"}
    for r in rows:
        flag = ", ".join(f"{short.get(k,k)} {v}" for k, v in list(r["recovered_own_family_flagged"].items())[:2]) or "--"
        gf = ", ".join(f"{short.get(k,k)} {v}" for k, v in list(r["unrecovered_gold_family_failed"].items())[:2]) or "--"
        fp = f"{r['recovered_first_proposal']}/{r['recovered']}" if r["recovered"] else "--"
        lines.append(f"{r['model']} & {r['catalog']} & {r['infeasible']} & {r['recovered']} & {fp} & {flag} & {gf} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "generated" / "tab_recovery.tex").write_text("\n".join(lines) + "\n")
    macros = []
    for r in rows:
        key = {"GPT-5.6-sol": "Sol", "GPT-4o": "", "GPT-4o-mini": "Mini", "Qwen3-32B": "Qwen", "Gemma 4 31B": "Gemma"}[r["model"]] + ("" if r["catalog"] == "Books" else "Amz")
        macros += [f"\\newcommand{{\\Recov{key}Infeasible}}{{{r['infeasible']}}}", f"\\newcommand{{\\Recov{key}Recovered}}{{{r['recovered']}}}",
                   f"\\newcommand{{\\Recov{key}FirstProposal}}{{{r['recovered_first_proposal']}}}"]
    (PAPER / "generated" / "macros_recovery.tex").write_text("\n".join(macros) + "\n")
    for r in rows:
        print(f"{r['model']:12s} {r['catalog']:9s} infeasible={r['infeasible']:3d} recovered={r['recovered']:3d} first={r['recovered_first_proposal']} verifier_pass={r['verifier_ever_passed']}")


if __name__ == "__main__":
    main()
