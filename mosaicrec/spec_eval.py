"""Track A evaluation: constraint understanding (query -> ConstraintSpec).

Scores a *predicted* :class:`ConstraintSpec` against the gold one, independent of
retrieval or recommendation. Reports:

- family precision / recall / F1  : did the parser identify the right families?
- value accuracy                  : among gold-active predicates, are the parsed
                                     values correct (exact for scalars, overlap
                                     for lists / presence for keyword)?
- source identification (Jaccard) : correct set of required information sources.
- scope accuracy                  : item-level vs set-level vs cross-source.
- exact spec match                : every gold predicate recovered exactly.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .itemmeta import normalize_tag
from .schema import PREDICATE_META, ConstraintSpec

SCALAR_FIELDS = {
    "target_size",
    "max_per_author",
    "min_publication_year",
    "max_publication_year",
    "max_per_genre",
    "min_distinct_genres",
    "min_novel_items",
    "min_forgotten_items",
    "min_long_tail_items",
    "min_new_authors",
    "min_total_ratings",
    "max_total_ratings",
}
FLOAT_FIELDS = {"explore_fraction"}
LIST_FIELDS = {
    "include_genres",
    "exclude_genres",
    "include_shelves",
    "exclude_shelves",
    "exclude_read_authors",
    "exclude_read_items",
    "novel_genres",
    "forgotten_genres",
    # Both are short, precisely specified tag lists now that the query states
    # the ranking rule, so they are scored on overlap like any other tag list
    # rather than on literal equality.
    "exclude_history_genres",
    "require_history_shelves",
}
PRESENCE_FIELDS = {"keyword"}
# List fields holding genre / shelf slugs rather than opaque ids, compared on
# the folded tag key so spelling variants of the same tag are not counted as
# different predicates.
TAG_LIST_FIELDS = {
    "include_genres",
    "exclude_genres",
    "include_shelves",
    "exclude_shelves",
    "novel_genres",
    "forgotten_genres",
    "exclude_history_genres",
    "require_history_shelves",
}


def _val(d: Dict[str, Any], k: str):
    return d.get(k)


def as_comparable_set(field: str, value: Any) -> set:
    """Set view of a list-valued predicate, folded when it holds tag slugs."""
    values = value or []
    if field in TAG_LIST_FIELDS:
        return {normalize_tag(v) for v in values}
    return set(values)


def _as_number(value: Any) -> Any:
    """Numeric view of a predicted value, or ``None`` if it is not a number.

    A parser may emit the wrong *type* for a predicate, not just the wrong
    value: we have seen a per-creator cap filled with the list of creator names
    it was supposed to bound. Such a value cannot satisfy a numeric predicate,
    so it is treated as a mismatch rather than allowed to raise.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def values_equal(field: str, left: Any, right: Any) -> bool:
    """Whether two values of the same predicate say the same thing."""
    if field in LIST_FIELDS:
        return as_comparable_set(field, left) == as_comparable_set(field, right)
    if field in FLOAT_FIELDS:
        if left is None or right is None:
            return left is right
        left_num, right_num = _as_number(left), _as_number(right)
        if left_num is None or right_num is None:
            return left == right
        return abs(left_num - right_num) <= 1e-6
    return left == right


def _predicate_value_match(field: str, gold_v: Any, pred_v: Any) -> bool:
    if field in SCALAR_FIELDS or field in FLOAT_FIELDS:
        gold_num, pred_num = _as_number(gold_v), _as_number(pred_v)
        if gold_num is None or pred_num is None:
            return False
        if field in SCALAR_FIELDS:
            return int(gold_num) == int(pred_num)
        return abs(pred_num - gold_num) <= 0.1
    if field in PRESENCE_FIELDS:
        return bool(pred_v)  # keyword: recovering *a* keyword counts
    if field in LIST_FIELDS:
        # history-derived lists (authors/read items/novel/forgotten genres) are
        # scored on whether the parser recovered a non-empty set (the *intent*),
        # since exact membership depends on tool joins scored elsewhere.
        if field in ("exclude_read_authors", "exclude_read_items", "novel_genres", "forgotten_genres"):
            return bool(pred_v)
        gold_set, pred_set = as_comparable_set(field, gold_v), as_comparable_set(field, pred_v)
        if not gold_set:
            return True
        return len(gold_set & pred_set) / len(gold_set) >= 0.5
    return pred_v == gold_v


def compare_spec_pair(
    gold_data: Dict[str, Any], pred_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Per-task strict and intent-level parser diagnosis.

    ``exact`` requires literal equality of every active value. ``intent_exact``
    uses the benchmark's value-matching policy, which treats recovering a
    history-derived predicate separately from resolving every entity in that
    predicate. Both reject unsupported extra predicates.
    """
    gold = ConstraintSpec.from_dict(gold_data)
    pred = ConstraintSpec.from_dict(pred_data)
    gd, pd = gold.to_dict(), pred.to_dict()
    active_gold = [
        f
        for f in PREDICATE_META
        if gd.get(f) not in (None, [], {}, "")
    ]
    active_pred = [
        f
        for f in PREDICATE_META
        if pd.get(f) not in (None, [], {}, "")
    ]
    def _exact_field(field: str) -> bool:
        gv, pv = gd.get(field), pd.get(field)
        if field in LIST_FIELDS:
            return as_comparable_set(field, gv) == as_comparable_set(field, pv)
        if field in FLOAT_FIELDS:
            return pv is not None and abs(float(pv) - float(gv)) <= 1e-6
        return gv == pv

    strict_incorrect = [
        f
        for f in active_gold
        if not _exact_field(f)
    ]
    intent_incorrect = [
        f
        for f in active_gold
        if not _predicate_value_match(f, gd.get(f), pd.get(f))
    ]
    extra = [f for f in active_pred if f not in active_gold]
    gf, pf = set(gold.active_families()), set(pred.active_families())
    return {
        "exact": not strict_incorrect and not extra,
        "intent_exact": not intent_incorrect and not extra,
        "predicate_recall": (
            (len(active_gold) - len(intent_incorrect)) / len(active_gold)
            if active_gold
            else 1.0
        ),
        "missing_or_incorrect_predicates": intent_incorrect,
        "strict_value_mismatches": strict_incorrect,
        "extra_predicates": extra,
        "missing_families": sorted(gf - pf),
        "extra_families": sorted(pf - gf),
    }


class SpecEvaluator:
    def evaluate(self, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
        fam_p, fam_r, fam_f = [], [], []
        value_acc, source_jac, scope_acc = [], [], []
        strict_exact, intent_exact = [], []
        per_family_value: Dict[str, List[float]] = {}

        for pair in pairs:
            gold = ConstraintSpec.from_dict(pair["gold"])
            pred = ConstraintSpec.from_dict(pair["predicted"])
            gfam, pfam = set(gold.active_families()), set(pred.active_families())
            inter = len(gfam & pfam)
            fam_p.append(inter / len(pfam) if pfam else (1.0 if not gfam else 0.0))
            fam_r.append(inter / len(gfam) if gfam else 1.0)
            p, r = fam_p[-1], fam_r[-1]
            fam_f.append(2 * p * r / (p + r) if (p + r) else 0.0)

            gold_d, pred_d = gold.to_dict(), pred.to_dict()
            matches, total = 0, 0
            for field, meta in PREDICATE_META.items():
                gv = _val(gold_d, field)
                if gv in (None, [], {}, ""):
                    continue
                total += 1
                ok = _predicate_value_match(field, gv, _val(pred_d, field))
                matches += 1 if ok else 0
                per_family_value.setdefault(meta["family"], []).append(1.0 if ok else 0.0)
            value_acc.append(matches / total if total else 1.0)
            diagnosis = compare_spec_pair(pair["gold"], pair["predicted"])
            strict_exact.append(1.0 if diagnosis["exact"] else 0.0)
            intent_exact.append(1.0 if diagnosis["intent_exact"] else 0.0)

            gs, ps = set(gold.required_sources()), set(pred.required_sources())
            source_jac.append(len(gs & ps) / len(gs | ps) if (gs | ps) else 1.0)

            # scope accuracy: fraction of gold predicates whose scope the parser
            # would assign correctly (scope is a deterministic function of the
            # predicate, so this measures predicate identification by scope).
            gold_scopes = [PREDICATE_META[f]["scope"] for f in gold_d if f in PREDICATE_META and gold_d[f] not in (None, [], {}, "")]
            pred_scopes = [PREDICATE_META[f]["scope"] for f in pred_d if f in PREDICATE_META and pred_d[f] not in (None, [], {}, "")]
            from collections import Counter

            gc, pc = Counter(gold_scopes), Counter(pred_scopes)
            correct = sum(min(gc[s], pc[s]) for s in gc)
            scope_acc.append(correct / sum(gc.values()) if gc else 1.0)

        def _m(xs):
            return sum(xs) / len(xs) if xs else 0.0

        return {
            "num_tasks": len(pairs),
            "family_precision": _m(fam_p),
            "family_recall": _m(fam_r),
            "family_f1": _m(fam_f),
            "value_accuracy": _m(value_acc),
            "source_identification_jaccard": _m(source_jac),
            "scope_accuracy": _m(scope_acc),
            "exact_spec_match": _m(strict_exact),
            "intent_exact_spec_match": _m(intent_exact),
            "per_family_value_accuracy": {k: _m(v) for k, v in per_family_value.items()},
        }
