"""Deterministic constrained set solver for MosaicRec.

Given a candidate pool, item metadata, and a :class:`ConstraintSpec`, construct
a recommendation set of exactly ``target_size`` items that satisfies every hard
constraint -- item-level (preference / interest / temporal / keyword /
cross_source) AND set-level (count / diversity / novelty / explore_exploit /
reawaken / long_tail).

The solver is used two ways in the paper:

- as the "gold-spec + solver" upper bound (it should reach ~100% CSR on the
  benchmark, since every task is feasible by construction); and
- as the construction back-end of the hybrid LLM+solver agent, fed a *predicted*
  spec instead of the gold one.

Method: item-level filtering, then a depth-first search over exactly-K subsets
with cap pruning (per-author / per-genre / novelty-upper) and lower-bound
"need" pruning (coverage / composition / novelty / reawaken / long-tail). A node
budget bounds worst-case cost. Failure returns an empty list; certification mode
uses an unbounded search and never substitutes a possibly invalid fallback.
"""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Any, Callable, Dict, Iterator, List, Optional

from .constraints import evaluate_set, item_satisfies
from .schema import ConstraintSpec

MetaFn = Callable[[str], Optional[Dict[str, Any]]]


class ConstrainedSetSolver:
    def __init__(
        self,
        node_budget: Optional[int] = 60000,
        certify: bool = False,
        rng: Optional[Any] = None,
        random_order: bool = False,
    ):
        """Create a solver.

        ``node_budget=None`` or ``certify=True`` performs an unbounded exact
        search suitable for dataset feasibility certification.

        ``rng`` (a ``random.Random``) makes candidate ordering non-deterministic,
        which exists to measure how much a result depends on this particular
        constructor rather than on the specification. With ``rng`` alone the
        heuristic score is kept and only ties are broken randomly; with
        ``random_order`` the score is discarded and the pool is shuffled, which
        samples the solution space far more widely. Both default to off, so the
        solver stays deterministic unless a caller opts in.
        """
        self.node_budget = None if certify else node_budget
        self.rng = rng
        self.random_order = random_order

    # -- public API ----------------------------------------------------
    def solve(
        self,
        candidate_ids: List[str],
        spec: ConstraintSpec,
        get_meta: MetaFn,
        target_size: Optional[int] = None,
        prefer: Optional[set] = None,
    ) -> List[str]:
        """Return a certified-valid set of ``target_size`` ids, or ``[]``.

        ``prefer`` (optional) is a set of item ids to rank first among equally
        need-helpful candidates. Passing the future positive set turns the
        solver into the *alignment oracle*: the max-alignment set that still
        satisfies every hard constraint.
        """
        prepared = self._prepare(candidate_ids, spec, get_meta, target_size, prefer)
        if prepared is None:
            return []
        order, feats, k, needs, novel_max, metas = prepared
        best = self._dfs(order, feats, spec, k, needs, novel_max, metas)
        if best is not None and evaluate_set(
            best, metas, spec, candidate_list=candidate_ids
        )["overall_pass"]:
            return best
        return []

    def _prepare(
        self,
        candidate_ids: List[str],
        spec: ConstraintSpec,
        get_meta: MetaFn,
        target_size: Optional[int] = None,
        prefer: Optional[set] = None,
    ):
        """Filter, featurize and order the pool. ``None`` when infeasible."""
        k = target_size if target_size is not None else spec.target_size
        if not k:
            k = min(5, len(candidate_ids))

        metas: Dict[str, Dict[str, Any]] = {}
        for cid in candidate_ids:
            m = get_meta(cid)
            if m is not None and item_satisfies(m, spec):
                metas[cid] = m
        valid_ids = list(metas.keys())
        if len(valid_ids) < k:
            return None

        # Feature extraction for set-level reasoning.
        novel = set(spec.novel_genres or [])
        forgotten = set(spec.forgotten_genres or [])
        pop_thr = spec.pop_threshold
        read_author_set = set(spec.read_author_ids or spec.exclude_read_authors)
        feats = {}
        for cid, m in metas.items():
            pg = m.get("primary_genre") or (m.get("genres", [None]) or [None])[0]
            item_authors = list(m.get("authors", []) or [])
            feats[cid] = {
                "authors": item_authors,
                "primary_genre": pg,
                "genres": {pg} if pg is not None else set(),
                "novel": pg in novel,
                "forgotten": pg in forgotten,
                "long_tail": pop_thr is not None and (m.get("ratings_count", 0) or 0) <= pop_thr,
                "pop": m.get("ratings_count", 0) or 0,
                "new_author": not (set(item_authors) & read_author_set),
            }

        # Lower-bound "needs".
        needs = self._needs(spec, k)
        # Novelty upper bound for explore_fraction (exact-ish target).
        novel_max = None
        if spec.explore_fraction is not None:
            target = round(spec.explore_fraction * k)
            novel_max = target + 1

        # Order candidates: those that help the scarcest needs first, then by
        # popularity (a sensible default utility) so the upper bound is strong.
        order = self._order(valid_ids, feats, spec, prefer)
        return order, feats, k, needs, novel_max, metas

    def iter_solutions(
        self,
        candidate_ids: List[str],
        spec: ConstraintSpec,
        get_meta: MetaFn,
        target_size: Optional[int] = None,
        max_solutions: Optional[int] = None,
    ) -> Iterator[List[str]]:
        """Yield sets satisfying ``spec``, i.e. walk its solution space.

        ``solve`` returns whichever element the search order reaches first,
        which makes any judgement about a specification partly a judgement
        about the constructor. Enumerating the space instead lets a caller ask
        whether *every* set a specification admits is acceptable, which is a
        property of the specification alone.
        """
        prepared = self._prepare(candidate_ids, spec, get_meta, target_size)
        if prepared is None:
            return
        order, feats, k, needs, novel_max, metas = prepared
        seen = 0
        for found in self._iter_sets(order, feats, spec, k, needs, novel_max, metas):
            if not evaluate_set(found, metas, spec, candidate_list=candidate_ids)[
                "overall_pass"
            ]:
                continue
            yield found
            seen += 1
            if max_solutions is not None and seen >= max_solutions:
                return

    # -- internals -----------------------------------------------------
    @staticmethod
    def _needs(spec: ConstraintSpec, k: int) -> Dict[str, Any]:
        needs: Dict[str, Any] = {}
        if spec.genre_composition:
            needs["genre_composition"] = dict(spec.genre_composition)
        if spec.min_distinct_genres is not None:
            needs["min_distinct_genres"] = spec.min_distinct_genres
        if spec.min_novel_items is not None:
            needs["min_novel"] = spec.min_novel_items
        if spec.min_forgotten_items is not None:
            needs["min_forgotten"] = spec.min_forgotten_items
        if spec.min_long_tail_items is not None:
            needs["min_long_tail"] = spec.min_long_tail_items
        if spec.explore_fraction is not None:
            needs["min_novel"] = max(needs.get("min_novel", 0), round(spec.explore_fraction * k) - 1)
        if spec.min_new_authors is not None:
            needs["min_new_authors"] = spec.min_new_authors
        if spec.min_total_ratings is not None:
            needs["min_total_ratings"] = spec.min_total_ratings
        if spec.max_total_ratings is not None:
            needs["max_total_ratings"] = spec.max_total_ratings
        return needs

    def _order(self, ids, feats, spec, prefer=None):
        prefer = prefer or set()
        ids = list(ids)
        if self.rng is not None:
            self.rng.shuffle(ids)
            if self.random_order:
                return ids

        def score(cid: str) -> tuple:
            f = feats[cid]
            helps = 0
            if spec.min_novel_items is not None and f["novel"]:
                helps += 1
            if spec.explore_fraction is not None and f["novel"]:
                helps += 1
            if spec.min_forgotten_items is not None and f["forgotten"]:
                helps += 1
            if spec.min_long_tail_items is not None and f["long_tail"]:
                helps += 1
            if spec.genre_composition and (f["genres"] & set(spec.genre_composition)):
                helps += 1
            if spec.min_new_authors is not None and f["new_author"]:
                helps += 1
            # preferred (e.g. future-positive) items rank first at equal help.
            return (0 if cid in prefer else 1, -helps, -f["pop"])

        return sorted(ids, key=score)

    def _dfs(
        self,
        order: List[str],
        feats: Dict[str, Dict[str, Any]],
        spec: ConstraintSpec,
        k: int,
        needs: Dict[str, Any],
        novel_max: Optional[int],
        full_metas: Dict[str, Dict[str, Any]],
    ) -> Optional[List[str]]:
        for found in self._iter_sets(order, feats, spec, k, needs, novel_max, full_metas):
            return found
        return None

    def _iter_sets(
        self,
        order: List[str],
        feats: Dict[str, Dict[str, Any]],
        spec: ConstraintSpec,
        k: int,
        needs: Dict[str, Any],
        novel_max: Optional[int],
        full_metas: Dict[str, Dict[str, Any]],
    ) -> Iterator[List[str]]:
        """Yield every valid set in search order, sharing one node budget."""
        n = len(order)
        budget = [self.node_budget]

        def can_still_meet(chosen_stats, start, slots_left) -> bool:
            # For each lower-bound need, ensure enough remaining candidates can help.
            remaining = order[start:]
            if "min_novel" in needs:
                have = chosen_stats["novel"]
                avail = sum(1 for c in remaining if feats[c]["novel"])
                if have + min(avail, slots_left) < needs["min_novel"]:
                    return False
            if "min_forgotten" in needs:
                have = chosen_stats["forgotten"]
                avail = sum(1 for c in remaining if feats[c]["forgotten"])
                if have + min(avail, slots_left) < needs["min_forgotten"]:
                    return False
            if "min_long_tail" in needs:
                have = chosen_stats["long_tail"]
                avail = sum(1 for c in remaining if feats[c]["long_tail"])
                if have + min(avail, slots_left) < needs["min_long_tail"]:
                    return False
            if "min_new_authors" in needs:
                have = chosen_stats["new_authors"]
                avail = sum(1 for c in remaining if feats[c]["new_author"])
                if have + min(avail, slots_left) < needs["min_new_authors"]:
                    return False
            if "min_distinct_genres" in needs:
                cur = set(chosen_stats["genre_count"])
                avail_genres = set()
                for c in remaining:
                    avail_genres |= feats[c]["genres"]
                if len(cur | avail_genres) < needs["min_distinct_genres"]:
                    return False
            if "genre_composition" in needs:
                for g, need_n in needs["genre_composition"].items():
                    have = chosen_stats["genre_count"].get(g, 0)
                    avail = sum(1 for c in remaining if g in feats[c]["genres"])
                    if have + min(avail, slots_left) < need_n:
                        return False
            # A ratings window prunes from both sides: the branch dies if even
            # the heaviest remaining picks cannot reach the floor, or the
            # lightest ones already overshoot the ceiling.
            if "min_total_ratings" in needs or "max_total_ratings" in needs:
                pops = [feats[c]["pop"] for c in remaining]
                have = chosen_stats["ratings_sum"]
                if "min_total_ratings" in needs:
                    best = have + sum(heapq.nlargest(slots_left, pops))
                    if best < needs["min_total_ratings"]:
                        return False
                if "max_total_ratings" in needs:
                    least = have + sum(heapq.nsmallest(slots_left, pops))
                    if least > needs["max_total_ratings"]:
                        return False
            return True

        def final_ok(chosen: List[str]) -> bool:
            # Use the full (untruncated) metadata; items are already item-level
            # valid, so this verifies the set-level families jointly.
            meta_map = {c: full_metas[c] for c in chosen}
            return evaluate_set(chosen, meta_map, spec)["overall_pass"]

        def dfs(start: int, chosen: List[str], stats: Dict[str, Any]) -> Iterator[List[str]]:
            if budget[0] is not None:
                if budget[0] <= 0:
                    return
                budget[0] -= 1
            if len(chosen) == k:
                if final_ok(chosen):
                    yield list(chosen)
                return
            slots_left = k - len(chosen)
            if n - start < slots_left:
                return
            if not can_still_meet(stats, start, slots_left):
                return
            for i in range(start, n):
                if n - i < slots_left:
                    break
                cid = order[i]
                f = feats[cid]
                # cap checks
                if spec.max_per_author is not None:
                    if any(stats["author_count"].get(a, 0) + 1 > spec.max_per_author for a in f["authors"]):
                        continue
                if spec.max_per_genre is not None:
                    if any(stats["genre_count"].get(g, 0) + 1 > spec.max_per_genre for g in f["genres"]):
                        continue
                if novel_max is not None and f["novel"] and stats["novel"] + 1 > novel_max:
                    continue
                if (
                    spec.max_total_ratings is not None
                    and stats["ratings_sum"] + f["pop"] > spec.max_total_ratings
                ):
                    continue
                # apply
                for a in f["authors"]:
                    stats["author_count"][a] += 1
                for g in f["genres"]:
                    stats["genre_count"][g] += 1
                stats["ratings_sum"] += f["pop"]
                if f["novel"]:
                    stats["novel"] += 1
                if f["forgotten"]:
                    stats["forgotten"] += 1
                if f["long_tail"]:
                    stats["long_tail"] += 1
                if f["new_author"]:
                    stats["new_authors"] += 1
                chosen.append(cid)
                yield from dfs(i + 1, chosen, stats)
                # undo
                chosen.pop()
                for a in f["authors"]:
                    stats["author_count"][a] -= 1
                for g in f["genres"]:
                    stats["genre_count"][g] -= 1
                stats["ratings_sum"] -= f["pop"]
                if f["novel"]:
                    stats["novel"] -= 1
                if f["forgotten"]:
                    stats["forgotten"] -= 1
                if f["long_tail"]:
                    stats["long_tail"] -= 1
                if f["new_author"]:
                    stats["new_authors"] -= 1

        stats = {
            "author_count": Counter(),
            "genre_count": Counter(),
            "novel": 0,
            "forgotten": 0,
            "long_tail": 0,
            "new_authors": 0,
            "ratings_sum": 0,
        }
        yield from dfs(0, [], stats)
