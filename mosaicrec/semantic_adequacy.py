"""Constructor-independent comparison of executable specifications.

For a finite candidate pool, specification ``pred`` is semantically sound with
respect to ``gold`` iff it is satisfiable and no set satisfies ``pred`` while
violating ``gold``.  We decide that statement with CP-SAT rather than by asking
one constructor for one set:

    Sol(pred) != empty  and  not exists S: pred(S) and not gold(S).

The checker compiles the same item and set predicates used by
``constraints.evaluate_set``.  An INFEASIBLE CP-SAT result is therefore a proof
that no counterexample exists, not a sample-dependent observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ortools.sat.python import cp_model

from .constraints import (
    _matches_any,
    evaluate_set,
    item_level_predicate_violations,
    item_satisfies,
    primary_genre,
)
from .itemmeta import normalize_tag
from .schema import ConstraintSpec

MetaFn = Callable[[str], Optional[Dict[str, Any]]]


@dataclass
class AdequacyResult:
    satisfiable: bool
    sound: bool
    counterexample_predicate: Optional[str] = None
    counterexample: Optional[List[str]] = None


class SemanticAdequacyChecker:
    """Exact implication and equivalence checks over one candidate pool."""

    def __init__(
        self,
        candidate_ids: Sequence[str],
        get_meta: MetaFn,
        fallback_target_size: int = 5,
    ):
        self.candidate_ids = list(dict.fromkeys(candidate_ids))
        self.metas = {cid: get_meta(cid) for cid in self.candidate_ids}
        self.fallback_target_size = min(fallback_target_size, len(self.candidate_ids))

    def check_soundness(
        self, pred: ConstraintSpec, gold: ConstraintSpec
    ) -> AdequacyResult:
        """Prove ``Sol(pred)`` is nonempty and a subset of ``Sol(gold)``."""
        witness = self._solve(pred)
        if witness is None:
            return AdequacyResult(satisfiable=False, sound=False)

        for name, add_violation in self._gold_violations(gold):
            counterexample = self._solve(pred, add_violation)
            if counterexample is None:
                continue
            # Guard the compiler against semantic drift from the evaluator.
            pred_ok = self._passes(counterexample, pred)
            gold_ok = self._passes(counterexample, gold)
            if not pred_ok or gold_ok:
                pred_report = evaluate_set(
                    counterexample,
                    {cid: self.metas[cid] for cid in counterexample},
                    pred,
                    candidate_list=self.candidate_ids,
                )
                raise AssertionError(
                    f"invalid CP-SAT witness for {name}: "
                    f"pred_ok={pred_ok}, gold_ok={gold_ok}, "
                    f"selected={counterexample}, "
                    f"pred_failures="
                    f"{[(k, v) for k, v in pred_report['per_family'].items() if not v['pass']]}"
                )
            return AdequacyResult(
                satisfiable=True,
                sound=False,
                counterexample_predicate=name,
                counterexample=counterexample,
            )
        return AdequacyResult(satisfiable=True, sound=True)

    def check_equivalence(
        self, pred: ConstraintSpec, gold: ConstraintSpec
    ) -> Tuple[AdequacyResult, AdequacyResult]:
        """Return proofs for ``pred => gold`` and ``gold => pred``."""
        return self.check_soundness(pred, gold), self.check_soundness(gold, pred)

    def construct(self, spec: ConstraintSpec) -> Optional[List[str]]:
        """Return an exact satisfying set for ``spec``, or ``None`` if none exists.

        Uses the same unbounded model as the soundness proof, so a set is
        returned whenever the specification is satisfiable on this pool.
        """
        return self._solve(spec)

    def _passes(self, selected: List[str], spec: ConstraintSpec) -> bool:
        return bool(
            evaluate_set(
                selected,
                {cid: self.metas[cid] for cid in selected},
                spec,
                candidate_list=self.candidate_ids,
            )["overall_pass"]
        )

    def _target_size(self, spec: ConstraintSpec) -> int:
        return (
            int(spec.target_size)
            if spec.target_size is not None
            else self.fallback_target_size
        )

    def _new_model(self, spec: ConstraintSpec):
        model = cp_model.CpModel()
        x = [model.new_bool_var(f"x_{i}") for i in range(len(self.candidate_ids))]
        k = self._target_size(spec)
        model.add(sum(x) == k)

        # Match ConstrainedSetSolver: unknown metadata and items violating any
        # item-level predicate cannot enter the solution.
        for i, cid in enumerate(self.candidate_ids):
            meta = self.metas[cid]
            if meta is None or not item_satisfies(meta, spec):
                model.add(x[i] == 0)

        if spec.max_per_author is not None:
            for author in self._all_authors():
                model.add(
                    sum(
                        x[i]
                        * list(
                            (self.metas[cid] or {}).get("authors", []) or []
                        ).count(author)
                        for i, cid in enumerate(self.candidate_ids)
                        if author
                        in ((self.metas[cid] or {}).get("authors", []) or [])
                    )
                    <= spec.max_per_author
                )

        for genre, minimum in (spec.genre_composition or {}).items():
            model.add(
                sum(
                    x[i]
                    for i, cid in enumerate(self.candidate_ids)
                    if self.metas[cid]
                    and _matches_any(self.metas[cid].get("genres", []) or [], [genre])
                )
                >= minimum
            )

        if spec.min_new_authors is not None:
            read = set(spec.read_author_ids or spec.exclude_read_authors)
            model.add(
                sum(
                    x[i]
                    for i, cid in enumerate(self.candidate_ids)
                    if self.metas[cid]
                    and not (
                        set(self.metas[cid].get("authors", []) or []) & read
                    )
                )
                >= spec.min_new_authors
            )

        genre_counts = self._primary_genre_masks()
        if spec.max_per_genre is not None:
            for indices in genre_counts.values():
                model.add(sum(x[i] for i in indices) <= spec.max_per_genre)

        if spec.min_distinct_genres is not None:
            present = []
            for n, indices in enumerate(genre_counts.values()):
                y = model.new_bool_var(f"genre_present_{n}")
                count = sum(x[i] for i in indices)
                model.add(count >= y)
                model.add(count <= k * y)
                present.append(y)
            model.add(sum(present) >= spec.min_distinct_genres)

        self._add_min_hit(
            model, x, spec.novel_genres, spec.min_novel_items
        )
        self._add_min_hit(
            model, x, spec.forgotten_genres, spec.min_forgotten_items
        )

        if spec.explore_fraction is not None:
            indices = self._primary_genre_hit_indices(spec.novel_genres)
            count = sum(x[i] for i in indices)
            target = round(spec.explore_fraction * k)
            model.add(count >= target - 1)
            model.add(count <= target + 1)

        if spec.min_long_tail_items is not None:
            threshold = spec.pop_threshold if spec.pop_threshold is not None else 0
            indices = [
                i
                for i, cid in enumerate(self.candidate_ids)
                if self.metas[cid]
                and ((self.metas[cid].get("ratings_count", 0) or 0) <= threshold)
            ]
            model.add(sum(x[i] for i in indices) >= spec.min_long_tail_items)

        return model, x

    def _solve(self, spec: ConstraintSpec, extra=None) -> Optional[List[str]]:
        model, x = self._new_model(spec)
        if extra is not None:
            extra(model, x)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        status = solver.solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return [
            cid
            for i, cid in enumerate(self.candidate_ids)
            if solver.value(x[i])
        ]

    def _gold_violations(self, gold: ConstraintSpec):
        """Yield ``(predicate, add_negation)`` for every active gold predicate."""
        k_gold = self._target_size(gold)

        def size_violation(model, x):
            # The source specification fixes size, so this is either tautological
            # or impossible. CP-SAT accepts != on a linear expression.
            model.add(sum(x) != k_gold)

        if gold.target_size is not None:
            yield "target_size", size_violation

        item_predicates = (
            "include_genres",
            "exclude_genres",
            "include_shelves",
            "exclude_shelves",
            "min_publication_year",
            "max_publication_year",
            "exclude_read_items",
            "keyword",
            "exclude_read_authors",
            "exclude_history_genres",
            "require_history_shelves",
        )
        for predicate in item_predicates:
            value = getattr(gold, predicate)
            active = value not in (None, [], {}, "")
            if predicate == "exclude_read_authors" and gold.min_new_authors is not None:
                active = False
            if not active:
                continue
            indices = [
                i
                for i, cid in enumerate(self.candidate_ids)
                if predicate
                in item_level_predicate_violations(self.metas[cid], gold)
            ]
            yield predicate, self._at_least(indices, 1)

        if gold.max_per_author is not None:
            for author in self._all_authors():
                terms = [
                    (
                        i,
                        list(
                            (self.metas[cid] or {}).get("authors", []) or []
                        ).count(author),
                    )
                    for i, cid in enumerate(self.candidate_ids)
                    if author
                    in ((self.metas[cid] or {}).get("authors", []) or [])
                ]
                yield f"max_per_author:{author}", self._weighted_at_least(
                    terms, gold.max_per_author + 1
                )

        for genre, minimum in (gold.genre_composition or {}).items():
            indices = [
                i
                for i, cid in enumerate(self.candidate_ids)
                if self.metas[cid]
                and _matches_any(self.metas[cid].get("genres", []) or [], [genre])
            ]
            yield f"genre_composition:{genre}", self._at_most(indices, minimum - 1)

        if gold.min_new_authors is not None:
            read = set(gold.read_author_ids or gold.exclude_read_authors)
            indices = [
                i
                for i, cid in enumerate(self.candidate_ids)
                if self.metas[cid]
                and not (set(self.metas[cid].get("authors", []) or []) & read)
            ]
            yield "min_new_authors", self._at_most(
                indices, gold.min_new_authors - 1
            )

        genre_counts = self._primary_genre_masks()
        if gold.max_per_genre is not None:
            for genre, indices in genre_counts.items():
                yield f"max_per_genre:{genre}", self._at_least(
                    indices, gold.max_per_genre + 1
                )

        if gold.min_distinct_genres is not None:
            yield "min_distinct_genres", self._distinct_at_most(
                genre_counts, gold.min_distinct_genres - 1
            )

        if gold.min_novel_items is not None:
            yield "min_novel_items", self._at_most(
                self._primary_genre_hit_indices(gold.novel_genres),
                gold.min_novel_items - 1,
            )

        if gold.explore_fraction is not None:
            indices = self._primary_genre_hit_indices(gold.novel_genres)
            target = round(gold.explore_fraction * k_gold)
            yield "explore_fraction:low", self._at_most(indices, target - 2)
            yield "explore_fraction:high", self._at_least(indices, target + 2)

        if gold.min_forgotten_items is not None:
            yield "min_forgotten_items", self._at_most(
                self._primary_genre_hit_indices(gold.forgotten_genres),
                gold.min_forgotten_items - 1,
            )

        if gold.min_long_tail_items is not None:
            threshold = gold.pop_threshold if gold.pop_threshold is not None else 0
            indices = [
                i
                for i, cid in enumerate(self.candidate_ids)
                if self.metas[cid]
                and ((self.metas[cid].get("ratings_count", 0) or 0) <= threshold)
            ]
            yield "min_long_tail_items", self._at_most(
                indices, gold.min_long_tail_items - 1
            )

    def _all_authors(self) -> List[str]:
        return sorted(
            {
                author
                for meta in self.metas.values()
                if meta
                for author in (meta.get("authors", []) or [])
            }
        )

    def _primary_genre_masks(self) -> Dict[str, List[int]]:
        masks: Dict[str, List[int]] = {}
        for i, cid in enumerate(self.candidate_ids):
            meta = self.metas[cid]
            if not meta:
                continue
            genre = primary_genre(meta)
            if genre is not None:
                masks.setdefault(normalize_tag(genre), []).append(i)
        return masks

    def _primary_genre_hit_indices(self, genres: Sequence[str]) -> List[int]:
        target = {normalize_tag(g) for g in genres}
        return [
            i
            for i, cid in enumerate(self.candidate_ids)
            if self.metas[cid]
            and primary_genre(self.metas[cid]) is not None
            and normalize_tag(primary_genre(self.metas[cid])) in target
        ]

    def _add_min_hit(self, model, x, genres, minimum):
        if minimum is not None:
            model.add(
                sum(x[i] for i in self._primary_genre_hit_indices(genres)) >= minimum
            )

    @staticmethod
    def _at_least(indices: Sequence[int], threshold: int):
        def add(model, x):
            model.add(sum(x[i] for i in indices) >= threshold)

        return add

    @staticmethod
    def _at_most(indices: Sequence[int], threshold: int):
        def add(model, x):
            model.add(sum(x[i] for i in indices) <= threshold)

        return add

    @staticmethod
    def _weighted_at_least(
        terms: Sequence[Tuple[int, int]], threshold: int
    ):
        def add(model, x):
            model.add(sum(x[i] * weight for i, weight in terms) >= threshold)

        return add

    @staticmethod
    def _distinct_at_most(
        genre_counts: Dict[str, List[int]], threshold: int
    ):
        def add(model, x):
            present = []
            for n, indices in enumerate(genre_counts.values()):
                y = model.new_bool_var(f"viol_genre_present_{n}")
                count = sum(x[i] for i in indices)
                model.add(count >= y)
                model.add(count <= len(x) * y)
                present.append(y)
            model.add(sum(present) <= threshold)

        return add
