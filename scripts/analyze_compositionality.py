"""Stage 0 diagnostic: is the compositionality gap real, or an artefact?

The compositionality gap contrasts the globally observed constraint-satisfaction
rate against what an *independent-error* model would predict from the same
per-family marginals::

    P_ind = mean_t( prod_{f active in t} p_f )
    Gap   = P_ind - P_obs

A positive gap is usually read as "constraints interact: satisfying one makes
another harder". That reading is only valid if a second mechanism is ruled out.
Task-difficulty heterogeneity pushes the gap the *other* way: when some tasks are
intrinsically hard, all their families fail together, failures cluster on a few
tasks, and the observed global success rate ends up *above* the independent
prediction. The two mechanisms partially cancel, so a gap near zero is
uninformative on its own.

This script therefore reports the gap together with two discriminators:

``variance ratio``
    Observed variance of the per-task failed-family count against the variance
    predicted by a Poisson-binomial independent-error model (via the law of
    total variance). A ratio above 1 means failures are over-dispersed, i.e.
    clustered on hard tasks, i.e. heterogeneity is present.

``mean pairwise phi``
    Correlation between family failures across tasks. Broadly positive phi is
    direct evidence of clustering.

Everything is recomputed offline from the cached predictions in
``results/<suite>/<run>.preds.json``, so this costs no API calls.

Usage::

    python scripts/analyze_compositionality.py \
        --suite-dir results/standard_tier_full \
        --partition dev --limit 30 \
        --out reports/compositionality_gap.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.constraints import evaluate_set  # noqa: E402
from mosaicrec.itemmeta import normalize_item  # noqa: E402
from mosaicrec.run_mosaicrec import load_examples  # noqa: E402
from mosaicrec.schema import ConstraintSpec  # noqa: E402


# --------------------------------------------------------------------------
# Small statistics helpers (the project is intentionally stdlib-only).
# --------------------------------------------------------------------------
def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _variance(xs: Sequence[float]) -> float:
    """Population variance; the quantity we compare against Poisson-binomial."""
    if len(xs) < 2:
        return 0.0
    mu = _mean(xs)
    return sum((x - mu) ** 2 for x in xs) / len(xs)


def _lower_incomplete_gamma_reg(s: float, x: float) -> float:
    """Regularized lower incomplete gamma P(s, x), for the chi-square CDF."""
    if x <= 0:
        return 0.0
    if x < s + 1.0:  # series expansion
        term = 1.0 / s
        total = term
        n = 1
        while n < 1000:
            term *= x / (s + n)
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
            n += 1
        return total * math.exp(-x + s * math.log(x) - math.lgamma(s))
    # continued fraction for the upper incomplete gamma, then complement
    tiny = 1e-300
    b = x + 1.0 - s
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - s)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    upper = math.exp(-x + s * math.log(x) - math.lgamma(s)) * h
    return 1.0 - upper


def chi2_sf(stat: float, dof: int) -> float:
    """Survival function of the chi-square distribution (upper tail p-value)."""
    if dof <= 0 or stat <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - _lower_incomplete_gamma_reg(dof / 2.0, stat / 2.0)))


def poisson_binomial_pmf(probs: Sequence[float]) -> List[float]:
    """Exact pmf of a sum of independent Bernoulli variables, by convolution."""
    pmf = [1.0]
    for p in probs:
        nxt = [0.0] * (len(pmf) + 1)
        for k, mass in enumerate(pmf):
            nxt[k] += mass * (1.0 - p)
            nxt[k + 1] += mass * p
        pmf = nxt
    return pmf


def phi_coefficient(pairs: Sequence[Tuple[int, int]]) -> Optional[float]:
    """Phi correlation for two binary vectors given as (a, b) pairs."""
    n11 = sum(1 for a, b in pairs if a and b)
    n10 = sum(1 for a, b in pairs if a and not b)
    n01 = sum(1 for a, b in pairs if not a and b)
    n00 = sum(1 for a, b in pairs if not a and not b)
    row1, row0 = n11 + n10, n01 + n00
    col1, col0 = n11 + n01, n10 + n00
    denom = row1 * row0 * col1 * col0
    if denom == 0:  # one variable is constant, correlation undefined
        return None
    return (n11 * n00 - n10 * n01) / math.sqrt(denom)


# --------------------------------------------------------------------------
# Building the task x family outcome matrix
# --------------------------------------------------------------------------
def build_outcome_rows(
    examples: List[Dict[str, Any]],
    preds_by_task: Dict[str, List[str]],
    get_meta,
) -> List[Dict[str, Any]]:
    """Re-evaluate cached predictions to recover per-task, per-family outcomes."""
    rows: List[Dict[str, Any]] = []
    for ex in examples:
        task_id = ex["task"]["task_id"]
        if task_id not in preds_by_task:
            continue
        preds = list(preds_by_task[task_id])
        spec = ConstraintSpec.from_dict(ex["constraints"] or {})
        meta_map = {i: get_meta(i) for i in preds}
        report = evaluate_set(preds, meta_map, spec)
        rows.append(
            {
                "task_id": task_id,
                "overall_pass": bool(report["overall_pass"]),
                "family_pass": {
                    fam: bool(info.get("pass"))
                    for fam, info in report["per_family"].items()
                },
            }
        )
    return rows


def recover_preds_from_results(
    results_path: Path,
    examples: List[Dict[str, Any]],
    get_meta,
) -> Optional[Dict[str, List[str]]]:
    """Reconstruct predictions from a run's recorded ``self_checks``.

    Some suites were written before the prediction cache existed. For agents that
    call ``check_constraints`` before submitting, the final self-check holds the
    submitted set, so predictions can be recovered without re-calling the API.

    The recovery is only accepted if re-evaluating the recovered set reproduces
    the stored ``overall_pass``, ``item_violation_rate`` and active family set for
    *every* task. Anything less and we return ``None`` rather than silently
    analysing a set the agent never actually submitted. Solver-backed agents
    (hybrid, oracle) never self-check, so they always fail this path.
    """
    if not results_path.exists():
        return None
    data = json.loads(results_path.read_text(encoding="utf-8"))
    by_id = {ex["task"]["task_id"]: ex for ex in examples}

    recovered: Dict[str, List[str]] = {}
    for row in data.get("per_task") or []:
        task_id = row.get("task_id")
        checks = row.get("self_checks") or []
        if task_id not in by_id or not checks:
            return None
        item_ids = list(checks[-1].get("item_ids") or [])
        spec = ConstraintSpec.from_dict(by_id[task_id]["constraints"] or {})
        report = evaluate_set(item_ids, {i: get_meta(i) for i in item_ids}, spec)
        reconciles = (
            bool(report["overall_pass"]) == bool(row.get("constraint_overall_pass"))
            and abs(report["item_violation_rate"] - row.get("item_violation_rate", -1))
            < 1e-9
            and sorted(report["active_families"]) == sorted(row.get("active_families") or [])
        )
        if not reconciles:
            return None
        recovered[task_id] = item_ids
    return recovered or None


def marginals(rows: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    """Per-family pass rate, averaged only over tasks where the family is active."""
    acc: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        for fam, passed in r["family_pass"].items():
            acc[fam].append(1.0 if passed else 0.0)
    return {f: _mean(v) for f, v in acc.items()}


def independent_prediction(rows: Sequence[Dict[str, Any]], p_f: Dict[str, float]) -> float:
    """Per-task product of marginals, then averaged.

    Taking the product per task and averaging afterwards is not interchangeable
    with averaging first and exponentiating: the latter is biased by Jensen's
    inequality and also ignores which families are actually active per task.
    """
    per_task = []
    for r in rows:
        prod = 1.0
        for fam in r["family_pass"]:
            prod *= p_f.get(fam, 1.0)
        per_task.append(prod)
    return _mean(per_task)


def gap_point_estimate(rows: Sequence[Dict[str, Any]]) -> Tuple[float, float, float]:
    p_f = marginals(rows)
    p_ind = independent_prediction(rows, p_f)
    p_obs = _mean([1.0 if r["overall_pass"] else 0.0 for r in rows])
    return p_ind, p_obs, p_ind - p_obs


def bootstrap_gap(
    rows: Sequence[Dict[str, Any]],
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 20240727,
) -> Dict[str, float]:
    """Percentile bootstrap over tasks.

    The marginals are recomputed inside every resample so the interval covers
    the whole estimator, not just the observed-CSR term.
    """
    rng = random.Random(seed)
    size = len(rows)
    if size == 0:
        return {"lo": 0.0, "hi": 0.0, "mean": 0.0}
    draws = []
    for _ in range(n):
        sample = [rows[rng.randrange(size)] for _ in range(size)]
        _, _, gap = gap_point_estimate(sample)
        draws.append(gap)
    draws.sort()
    lo = draws[max(0, int((alpha / 2) * n) - 1)]
    hi = draws[min(n - 1, int((1 - alpha / 2) * n))]
    return {"lo": lo, "hi": hi, "mean": _mean(draws)}


# --------------------------------------------------------------------------
# Heterogeneity discriminators
# --------------------------------------------------------------------------
def overdispersion(rows: Sequence[Dict[str, Any]], p_f: Dict[str, float]) -> Dict[str, Any]:
    """Observed vs Poisson-binomial variance of the per-task failure count.

    Under the independent-error model, the number of failed families in task t is
    Poisson-binomial with failure probabilities ``1 - p_f`` over the families
    active in t. Pooling across tasks, the law of total variance gives

        Var_pred = E_t[Var(X_t)] + Var_t[E(X_t)]

    Observed variance materially above this means failures cluster on a subset of
    tasks, which is the signature of task-difficulty heterogeneity rather than
    within-task constraint interaction.
    """
    observed_counts: List[float] = []
    within_var: List[float] = []
    expected_means: List[float] = []
    pmfs: List[List[float]] = []

    for r in rows:
        fail_probs = [1.0 - p_f.get(fam, 1.0) for fam in r["family_pass"]]
        observed_counts.append(
            float(sum(1 for passed in r["family_pass"].values() if not passed))
        )
        within_var.append(sum(p * (1.0 - p) for p in fail_probs))
        expected_means.append(sum(fail_probs))
        pmfs.append(poisson_binomial_pmf(fail_probs))

    var_obs = _variance(observed_counts)
    var_pred = _mean(within_var) + _variance(expected_means)
    ratio = var_obs / var_pred if var_pred > 0 else float("nan")

    # Chi-square goodness of fit on the pooled failure-count histogram.
    max_k = max((len(p) for p in pmfs), default=1)
    expected = [0.0] * max_k
    for pmf in pmfs:
        for k, mass in enumerate(pmf):
            expected[k] += mass
    observed_hist = [0.0] * max_k
    for c in observed_counts:
        observed_hist[int(c)] += 1.0

    # Merge sparse tail cells so the chi-square approximation stays usable.
    merged_obs: List[float] = []
    merged_exp: List[float] = []
    acc_o = acc_e = 0.0
    for o, e in zip(observed_hist, expected):
        acc_o += o
        acc_e += e
        if acc_e >= 5.0:
            merged_obs.append(acc_o)
            merged_exp.append(acc_e)
            acc_o = acc_e = 0.0
    if acc_e > 0:
        if merged_exp:
            merged_obs[-1] += acc_o
            merged_exp[-1] += acc_e
        else:
            merged_obs.append(acc_o)
            merged_exp.append(acc_e)

    stat = sum(
        (o - e) ** 2 / e for o, e in zip(merged_obs, merged_exp) if e > 0
    )
    dof = max(0, len(merged_exp) - 1)
    return {
        "var_observed": var_obs,
        "var_predicted": var_pred,
        "variance_ratio": ratio,
        "mean_failures_observed": _mean(observed_counts),
        "mean_failures_predicted": _mean(expected_means),
        "chi2": stat,
        "chi2_dof": dof,
        "chi2_p": chi2_sf(stat, dof),
        "hist_observed": merged_obs,
        "hist_expected": merged_exp,
    }


def failure_correlations(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pairwise phi between family failures, over tasks where both are active."""
    families = sorted({f for r in rows for f in r["family_pass"]})
    matrix: Dict[str, Dict[str, Optional[float]]] = {}
    values: List[float] = []
    for a in families:
        matrix[a] = {}
        for b in families:
            if a == b:
                matrix[a][b] = 1.0
                continue
            pairs = [
                (
                    0 if r["family_pass"][a] else 1,
                    0 if r["family_pass"][b] else 1,
                )
                for r in rows
                if a in r["family_pass"] and b in r["family_pass"]
            ]
            phi = phi_coefficient(pairs) if len(pairs) >= 5 else None
            matrix[a][b] = phi
            if phi is not None and a < b:
                values.append(phi)
    return {
        "families": families,
        "matrix": matrix,
        "mean_phi": _mean(values) if values else None,
        "num_pairs": len(values),
    }


def naive_aggregate_gap(rows: Sequence[Dict[str, Any]], p_f: Dict[str, float]) -> float:
    """The biased shortcut (mean marginal raised to the mean family count).

    Reported only to show how much the per-task computation differs from it.
    """
    activations = sum(len(r["family_pass"]) for r in rows)
    if not rows or activations == 0:
        return 0.0
    avg_families = activations / len(rows)
    counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        for fam in r["family_pass"]:
            counts[fam] += 1
    weighted = sum(p_f[f] * counts[f] for f in counts) / activations
    p_ind = weighted ** avg_families
    p_obs = _mean([1.0 if r["overall_pass"] else 0.0 for r in rows])
    return p_ind - p_obs


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def verdict(
    gap: float,
    ci: Dict[str, float],
    ratio: float,
    mean_phi: Optional[float] = None,
) -> str:
    gap_positive = ci["lo"] > 0
    gap_negative = ci["hi"] < 0
    gap_null = not gap_positive and not gap_negative
    # At n=30 the variance ratio is a blunt instrument: it pools every family
    # into one count and loses power. Mean pairwise phi looks at co-failure
    # directly and moves earlier, so either signal is enough to call clustering.
    clustered = ratio > 1.15 or (mean_phi is not None and mean_phi > 0.15)

    if gap_positive and not clustered:
        return (
            "GATE A - gap is significantly positive and failures are not "
            "over-dispersed. Constraint interaction is measurable directly on "
            "this data; Stage 1 becomes a robustness check rather than a "
            "prerequisite."
        )
    if gap_null and clustered:
        return (
            "GATE B - gap is indistinguishable from zero while failures are "
            "over-dispersed. The interaction and heterogeneity mechanisms are "
            "cancelling, so this metric cannot be reported as-is. Stage 1 "
            "(matched within-task ablation) is required."
        )
    if gap_negative:
        return (
            "GATE C - gap is significantly negative. Heterogeneity dominates "
            "and the independent-error baseline is the wrong null model here. "
            "Stage 1 is required, and the metric definition must change."
        )
    if gap_positive and clustered:
        return (
            "GATE B' - gap is positive despite over-dispersion, so the true "
            "interaction effect is at least this large (heterogeneity is "
            "biasing it downward). Stage 1 should be run to get an unbiased "
            "magnitude."
        )
    return (
        "GATE B'' - gap is indistinguishable from zero and failures are not "
        "clearly over-dispersed, most likely a power problem at this sample "
        "size. Stage 1 is required."
    )


def format_report(results: Dict[str, Dict[str, Any]], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stage 0: Compositionality Gap Diagnostic")
    lines.append("")
    lines.append(
        f"Suite `{meta['suite']}`, split `{meta['split_dir']}`, partition "
        f"`{meta['partition']}`, {meta['num_tasks']} tasks. Recomputed offline "
        "from cached predictions; no API calls."
    )
    lines.append("")
    lines.append(
        "The gap compares observed global constraint satisfaction against an "
        "independent-error null built from the same per-family marginals. It is "
        "only interpretable alongside the over-dispersion check, because "
        "task-difficulty heterogeneity biases the gap downward while constraint "
        "interaction biases it upward."
    )
    lines.append("")

    for run_name, res in results.items():
        od = res["overdispersion"]
        corr = res["correlations"]
        ci = res["ci"]
        lines.append(f"## {run_name}")
        lines.append("")
        lines.append(f"- Predictions: {res['prediction_source']}")
        lines.append(f"- Tasks evaluated: {res['num_tasks']}")
        lines.append(f"- Mean active families per task: {res['avg_families']:.2f}")
        lines.append(f"- Observed global CSR: {res['p_obs']:.4f}")
        lines.append(f"- Independent-error prediction (per-task product): {res['p_ind']:.4f}")
        lines.append(
            f"- **Compositionality gap: {res['gap']:+.4f}** "
            f"(95% bootstrap CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}])"
        )
        lines.append(
            f"- Naive aggregate shortcut for comparison: {res['naive_gap']:+.4f}"
        )
        lines.append("")
        lines.append("### Heterogeneity discriminators")
        lines.append("")
        lines.append(
            f"- Failed families per task, observed mean {od['mean_failures_observed']:.3f} "
            f"vs predicted {od['mean_failures_predicted']:.3f}"
        )
        lines.append(
            f"- Variance of failure count, observed {od['var_observed']:.4f} "
            f"vs predicted {od['var_predicted']:.4f}"
        )
        lines.append(f"- **Variance ratio: {od['variance_ratio']:.3f}** (>1 means clustering)")
        lines.append(
            f"- Chi-square goodness of fit: {od['chi2']:.3f} on {od['chi2_dof']} dof, "
            f"p = {od['chi2_p']:.4f}"
        )
        mean_phi = corr["mean_phi"]
        phi_txt = f"{mean_phi:+.4f}" if mean_phi is not None else "n/a"
        lines.append(
            f"- Mean pairwise phi between family failures: {phi_txt} "
            f"over {corr['num_pairs']} family pairs"
        )
        lines.append("")
        lines.append("### Per-family marginals")
        lines.append("")
        for fam, p in sorted(res["marginals"].items(), key=lambda kv: kv[1]):
            lines.append(f"- `{fam}`: {p:.4f} ({res['family_counts'][fam]} tasks)")
        lines.append("")
        lines.append("### Verdict")
        lines.append("")
        lines.append(res["verdict"])
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    from websocietysimulator.tools import CacheInteractionTool

    cache = CacheInteractionTool(str(args.data_root / "output_data_all"))
    get_meta = lambda i: normalize_item(cache.get_item(item_id=i))  # noqa: E731

    examples = load_examples(args.split_dir, args.limit, args.partition)
    if not examples:
        raise SystemExit(f"No tasks found under {args.split_dir}")

    split_ids = {ex["task"]["task_id"] for ex in examples}
    run_names = sorted(
        {p.name[: -len(".preds.json")] for p in args.suite_dir.glob("*.preds.json")}
        | {p.stem for p in args.suite_dir.glob("*.json") if not p.name.endswith(".preds.json")}
    )
    if not run_names:
        raise SystemExit(f"No run outputs found in {args.suite_dir}")

    results: Dict[str, Dict[str, Any]] = {}
    for run_name in run_names:
        pf = args.suite_dir / f"{run_name}.preds.json"
        preds_by_task: Optional[Dict[str, List[str]]] = None
        source = ""
        if pf.exists():
            raw = json.loads(pf.read_text(encoding="utf-8"))
            cached = {
                tid: (entry.get("predictions") if isinstance(entry, dict) else entry) or []
                for tid, entry in raw.items()
            }
            overlap = len(set(cached) & split_ids)
            if overlap < len(split_ids):
                # A cache built against a previous build of the dataset. Task ids
                # are reused across rebuilds, so a partial overlap means the
                # constraints behind those ids have changed: unusable.
                print(
                    f"[skip] {run_name}: prediction cache is stale "
                    f"({overlap}/{len(split_ids)} task ids match the current split)"
                )
            else:
                preds_by_task, source = cached, "prediction cache"

        if preds_by_task is None:
            recovered = recover_preds_from_results(
                args.suite_dir / f"{run_name}.json", examples, get_meta
            )
            if recovered and len(set(recovered) & split_ids) == len(split_ids):
                preds_by_task, source = recovered, "recovered from self_checks"

        if preds_by_task is None:
            print(
                f"[skip] {run_name}: no usable predictions "
                "(no fresh cache, and self-check recovery did not reconcile)"
            )
            continue

        rows = build_outcome_rows(examples, preds_by_task, get_meta)
        if not rows:
            print(f"[skip] {run_name}: no overlap between predictions and split")
            continue
        print(f"[{run_name}] predictions via {source}")

        p_f = marginals(rows)
        p_ind, p_obs, gap = gap_point_estimate(rows)
        ci = bootstrap_gap(rows, n=args.bootstrap, seed=args.seed)
        od = overdispersion(rows, p_f)
        corr = failure_correlations(rows)
        counts: Dict[str, int] = defaultdict(int)
        for r in rows:
            for fam in r["family_pass"]:
                counts[fam] += 1

        results[run_name] = {
            "prediction_source": source,
            "num_tasks": len(rows),
            "avg_families": sum(len(r["family_pass"]) for r in rows) / len(rows),
            "marginals": p_f,
            "family_counts": dict(counts),
            "p_ind": p_ind,
            "p_obs": p_obs,
            "gap": gap,
            "ci": ci,
            "naive_gap": naive_aggregate_gap(rows, p_f),
            "overdispersion": od,
            "correlations": corr,
            "verdict": verdict(gap, ci, od["variance_ratio"], corr["mean_phi"]),
        }
        print(
            f"{run_name}: gap {gap:+.4f} CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}] "
            f"var_ratio {od['variance_ratio']:.3f}"
        )

    meta = {
        "suite": args.suite_dir.name,
        "split_dir": str(args.split_dir),
        "partition": args.partition,
        "num_tasks": len(examples),
    }
    report = format_report(results, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")

    json_path = args.out.with_suffix(".json")
    json_path.write_text(
        json.dumps({"meta": meta, "runs": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nWrote {args.out}\nWrote {json_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--suite-dir", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, default=REPO_ROOT / "data" / "goodreads")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--partition", default="dev")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20240727)
    p.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports" / "compositionality_gap.md"
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
