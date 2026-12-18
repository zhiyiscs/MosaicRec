"""MosaicRec evaluation: constraint satisfaction (headline) + set quality.

Design notes (vs. the original metric set):

- MosaicRec is a *set-output* task, so order-sensitive ranking metrics (NDCG)
  are inappropriate and have been dropped. ``recall@k`` is retained only as a
  secondary signal.
- When the target set size is revealed to the model (the default), the predicted
  size equals the positive-set size, which makes set precision == recall == F1.
  Reporting three identical numbers is misleading, so the fixed-size setting
  reports a single set-overlap metric (Jaccard). Precision / recall / F1 are
  reported only in the open-size ablation (``open_size=True``), where they are
  genuinely distinct.
- Constraint satisfaction is the headline: overall pass rate, per-family pass
  rate, and mean item-level violation rate, each with bootstrap confidence
  intervals.
- Difficulty breakdowns slice the headline metrics by number of active
  constraints and by query surface mode (stated_exact / stated_fuzzy /
  inferred), enabling the analysis a benchmark paper needs.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from .constraints import evaluate_set, item_satisfies
from .diagnostics import (
    evidence_coverage,
    final_set_evidence_completeness,
    predicate_evidence,
    tag_failure_stage,
)
from .schema import FAMILY_SOURCE, ConstraintSpec
from .spec_eval import compare_spec_pair


def recall_at_k(pred: List[str], positives: set, k: int) -> float:
    if not positives:
        return 0.0
    hits = sum(1 for i in pred[:k] if i in positives)
    return hits / len(positives)


def jaccard(pred: List[str], positives: set) -> float:
    """Set overlap of the predicted set with the positive set (order-free)."""
    pred_set = set(pred)
    if not pred_set and not positives:
        return 1.0
    union = pred_set | positives
    if not union:
        return 0.0
    return len(pred_set & positives) / len(union)


def set_prf(pred: List[str], positives: set) -> Dict[str, float]:
    pred_set = set(pred)
    if not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(pred_set & positives)
    precision = tp / len(pred_set)
    recall = tp / len(positives) if positives else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _bootstrap_ci(
    values: List[float], n: int = 1000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float]:
    """Percentile bootstrap CI for the mean of ``values`` (seeded)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    size = len(values)
    means: List[float] = []
    for _ in range(n):
        total = 0.0
        for _ in range(size):
            total += values[rng.randrange(size)]
        means.append(total / size)
    means.sort()
    lo_idx = max(0, int((alpha / 2) * n))
    hi_idx = min(n - 1, int((1 - alpha / 2) * n))
    return (means[lo_idx], means[hi_idx])


class MosaicRecEvaluator:
    def __init__(
        self,
        k_values=(5, 10),
        get_meta: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        open_size: bool = False,
        bootstrap: int = 1000,
        ci_alpha: float = 0.05,
        seed: int = 0,
    ):
        self.k_values = tuple(k_values)
        self.get_meta = get_meta or (lambda _i: None)
        self.open_size = open_size
        self.bootstrap = bootstrap
        self.ci_alpha = ci_alpha
        self.seed = seed

    def evaluate(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate a list of examples.

        Each example: ``{task_id, predictions: [item_id], positives: [item_id],
        constraints: {...}}``. ``candidate_list`` is optional for backward
        compatibility; when present, pool membership is part of CSR.
        """
        quality_acc: Dict[str, List[float]] = defaultdict(list)
        constraint_pass: List[float] = []
        violation_rates: List[float] = []
        jaccard_vals: List[float] = []
        family_pass: Dict[str, List[float]] = defaultdict(list)
        # MosaicRec diagnostics accumulators
        source_pass: Dict[str, List[float]] = defaultdict(list)
        evidence_cov: List[float] = []
        fact_cov: List[float] = []
        hist_meta_cov: List[float] = []
        operationalized: List[float] = []
        cond_construct: List[float] = []  # CSR among full fact-evidence tasks
        parser_exact: List[float] = []
        parser_intent_exact: List[float] = []
        parser_predicate_recall: List[float] = []
        usage_totals: Dict[str, float] = defaultdict(float)
        valid_unobserved: List[float] = []
        future_recall_alias: List[float] = []
        fut_pool_cov: List[float] = []
        constraint_compat_fut: List[float] = []
        stage_counts: Dict[str, int] = defaultdict(int)
        per_task: List[Dict[str, Any]] = []

        for ex in examples:
            pred = list(ex.get("predictions") or [])
            positives = set(ex.get("positives") or [])
            spec = ConstraintSpec.from_dict(ex.get("constraints") or {})
            gt = ex.get("groundtruth") or {}
            trace = ex.get("trace")

            task_quality: Dict[str, float] = {}
            jac = jaccard(pred, positives)
            task_quality["jaccard"] = jac
            jaccard_vals.append(jac)
            for k in self.k_values:
                task_quality[f"recall@{k}"] = recall_at_k(pred, positives, k)
            if self.open_size:
                prf = set_prf(pred, positives)
                task_quality["set_precision"] = prf["precision"]
                task_quality["set_recall"] = prf["recall"]
                task_quality["set_f1"] = prf["f1"]
            for key, val in task_quality.items():
                quality_acc[key].append(val)

            meta_map = {i: self.get_meta(i) for i in pred}
            report = evaluate_set(
                pred,
                meta_map,
                spec,
                candidate_list=ex.get("candidate_list"),
            )
            overall = 1.0 if report["overall_pass"] else 0.0
            constraint_pass.append(overall)
            violation_rates.append(report["item_violation_rate"])
            for fam, info in report["per_family"].items():
                passed = 1.0 if info.get("pass") else 0.0
                family_pass[fam].append(passed)
                source_pass[FAMILY_SOURCE.get(fam, "other")].append(passed)

            # --- behavioral alignment (kept separate from CSR) ---
            # valid-but-unobserved: predicted items that are item-level valid but
            # are not in the observed future positive set.
            n_valid_unobs = sum(
                1 for i in pred
                if item_satisfies(meta_map.get(i), spec) and i not in positives
            )
            vbu = n_valid_unobs / len(pred) if pred else 0.0
            valid_unobserved.append(vbu)
            future_recall_alias.append(task_quality.get(f"recall@{max(self.k_values)}", 0.0))
            if "future_pos_candidate_coverage" in gt:
                fut_pool_cov.append(gt["future_pos_candidate_coverage"])
            if "constraint_compatible_future" in gt:
                constraint_compat_fut.append(gt["constraint_compatible_future"])

            # --- evidence coverage + conditional construction success ---
            required_sources = gt.get("required_sources") or spec.required_sources()
            cov = evidence_coverage(required_sources, (trace or {}).get("evidence") if trace else None)
            facts = final_set_evidence_completeness(
                pred,
                spec,
                (trace or {}).get("evidence") if trace else None,
            )
            if cov is not None:
                evidence_cov.append(cov)
            if facts is not None:
                fact_cov.append(facts)
                if facts >= 1.0:
                    cond_construct.append(overall)

            predicted_spec = (trace or {}).get("predicted_spec") if trace else None
            parser_diag = None
            if isinstance(predicted_spec, dict):
                parser_diag = compare_spec_pair(
                    ex.get("constraints") or {},
                    predicted_spec,
                )
                parser_exact.append(1.0 if parser_diag["exact"] else 0.0)
                parser_intent_exact.append(
                    1.0 if parser_diag["intent_exact"] else 0.0
                )
                parser_predicate_recall.append(parser_diag["predicate_recall"])

            pred_evidence = predicate_evidence(
                spec,
                pred,
                (trace or {}).get("evidence") if trace else None,
                [
                    str(h.get("item_id"))
                    for h in (gt.get("history_interactions") or [])
                    if h.get("item_id") is not None
                ],
                predicted_spec=(
                    ConstraintSpec.from_dict(predicted_spec)
                    if isinstance(predicted_spec, dict)
                    else None
                ),
                get_meta=self.get_meta,
            )
            if pred_evidence is not None:
                hist_meta_cov.append(pred_evidence["history_meta_coverage"])
                if pred_evidence["operationalized"] is not None:
                    operationalized.append(pred_evidence["operationalized"])

            for key, value in ((trace or {}).get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    usage_totals[key] += value

            # --- failure-stage decomposition ---
            stage = tag_failure_stage(
                report,
                spec,
                pred,
                trace,
                spec.target_size,
                parser_diagnosis=parser_diag,
                fact_coverage=facts,
            )
            stage_counts[stage] += 1

            active = report["active_families"]
            num_constraints = int(ex.get("num_constraints", len(active)))
            query_modes = ex.get("query_modes") or {}
            per_task.append(
                {
                    "task_id": ex.get("task_id"),
                    "quality": task_quality,
                    "constraint_overall_pass": report["overall_pass"],
                    "item_violation_rate": report["item_violation_rate"],
                    "active_families": active,
                    "per_family_pass": {
                        fam: bool(info.get("pass"))
                        for fam, info in report["per_family"].items()
                    },
                    "num_constraints": num_constraints,
                    "query_modes": query_modes,
                    "num_sources": gt.get("num_sources", len(required_sources)),
                    "num_cross_source_joins": gt.get("num_cross_source_joins", spec.num_cross_source_joins()),
                    "num_set_level_constraints": gt.get("num_set_level_constraints", spec.num_set_level_constraints()),
                    "evidence_coverage": cov,
                    "fact_evidence_completeness": facts,
                    "predicate_evidence": pred_evidence or {},
                    "predicted_spec": predicted_spec or {},
                    "parser_diagnosis": parser_diag or {},
                    "self_checks": (trace or {}).get("self_checks", []) if trace else [],
                    "usage": (trace or {}).get("usage", {}) if trace else {},
                    "failure_stage": stage,
                    "valid_but_unobserved_rate": vbu,
                }
            )

        ci = lambda xs, salt: _bootstrap_ci(  # noqa: E731
            xs, n=self.bootstrap, alpha=self.ci_alpha, seed=self.seed + salt
        )

        summary = {
            "num_tasks": len(examples),
            "quality": {k: _mean(v) for k, v in quality_acc.items()},
            "quality_ci": {"jaccard": ci(jaccard_vals, 1)},
            "constraint": {
                "overall_pass_rate": _mean(constraint_pass),
                "overall_pass_rate_ci": ci(constraint_pass, 2),
                "mean_item_violation_rate": _mean(violation_rates),
                "mean_item_violation_rate_ci": ci(violation_rates, 3),
                "per_family_pass_rate": {f: _mean(v) for f, v in family_pass.items()},
                "per_family_num_tasks": {f: len(v) for f, v in family_pass.items()},
            },
            "integration": {
                "per_source_pass_rate": {s: _mean(v) for s, v in source_pass.items()},
                "mean_source_access_coverage": _mean(evidence_cov) if evidence_cov else None,
                # Backward-compatible alias; new papers should use the explicit
                # source-access vs fact-level names.
                "mean_evidence_coverage": _mean(evidence_cov) if evidence_cov else None,
                "mean_fact_evidence_completeness": _mean(fact_cov) if fact_cov else None,
                "conditional_construction_success": _mean(cond_construct) if cond_construct else None,
                "num_full_evidence_tasks": len(cond_construct),
                # Share of the reader's history the agent actually resolved to
                # metadata: the precondition for instantiating history-derived
                # predicate values at all.
                "mean_history_meta_coverage": (
                    _mean(hist_meta_cov) if hist_meta_cov else None
                ),
                # Layer 3: of the gold facts the agent could derive from what it
                # retrieved, the share it actually wrote into its spec.
                "mean_evidence_operationalized": (
                    _mean(operationalized) if operationalized else None
                ),
                "end_to_end_parser_exact_rate": _mean(parser_exact) if parser_exact else None,
                "end_to_end_parser_intent_exact_rate": (
                    _mean(parser_intent_exact)
                    if parser_intent_exact
                    else None
                ),
                "end_to_end_predicate_recall": (
                    _mean(parser_predicate_recall)
                    if parser_predicate_recall
                    else None
                ),
                "failure_stages": dict(stage_counts),
            },
            "efficiency": {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in usage_totals.items()
            },
            "behavioral_alignment": {
                f"future_recall@{max(self.k_values)}": _mean(future_recall_alias),
                "future_set_jaccard": _mean(jaccard_vals),
                "valid_but_unobserved_rate": _mean(valid_unobserved),
                "future_pos_candidate_coverage": _mean(fut_pool_cov) if fut_pool_cov else None,
                "constraint_compatible_future": _mean(constraint_compat_fut) if constraint_compat_fut else None,
            },
            "breakdowns": self._breakdowns(per_task),
        }
        return {"summary": summary, "per_task": per_task}

    # -- difficulty breakdowns -----------------------------------------
    def _breakdowns(self, per_task: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {
                "num_tasks": len(rows),
                "overall_pass_rate": _mean(
                    [1.0 if r["constraint_overall_pass"] else 0.0 for r in rows]
                ),
                "jaccard": _mean([r["quality"].get("jaccard", 0.0) for r in rows]),
            }

        by_num: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in per_task:
            by_num[str(r["num_constraints"])].append(r)

        # MosaicRec integration-complexity axes.
        by_sources: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_joins: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_setlvl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in per_task:
            by_sources[str(r.get("num_sources", 0))].append(r)
            by_joins[str(r.get("num_cross_source_joins", 0))].append(r)
            by_setlvl[str(r.get("num_set_level_constraints", 0))].append(r)

        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in per_task:
            modes = r.get("query_modes") or {}
            for fam, mode in modes.items():
                by_mode[f"{fam}:{mode}"].append(r)
        # convenience aggregate slices
        has_inferred = [r for r in per_task if "inferred" in (r.get("query_modes") or {}).values()]
        has_fuzzy = [r for r in per_task if "stated_fuzzy" in (r.get("query_modes") or {}).values()]

        return {
            "by_num_constraints": {k: _agg(v) for k, v in sorted(by_num.items(), key=lambda x: int(x[0]))},
            "by_num_sources": {k: _agg(v) for k, v in sorted(by_sources.items(), key=lambda x: int(x[0]))},
            "by_num_cross_source_joins": {k: _agg(v) for k, v in sorted(by_joins.items(), key=lambda x: int(x[0]))},
            "by_num_set_level_constraints": {k: _agg(v) for k, v in sorted(by_setlvl.items(), key=lambda x: int(x[0]))},
            "by_query_mode": {k: _agg(v) for k, v in sorted(by_mode.items())},
            "has_inferred_constraint": _agg(has_inferred) if has_inferred else {},
            "has_fuzzy_constraint": _agg(has_fuzzy) if has_fuzzy else {},
        }
