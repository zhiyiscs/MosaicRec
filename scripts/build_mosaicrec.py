"""Build the MosaicRec benchmark from Goodreads behavior data.

Pipeline (see the plan):

1. Build a genre -> item index + per-item (year, popularity) from ``item.json``
   (one streaming pass over the Goodreads subset).
2. Stream ``review.json`` (Goodreads reviews are contiguous per user), and for
   each eligible user:
   - split the dated history into a history window and a future window;
   - anchor on a ``focus_genre`` the user habitually reads that also appears in
     future high-rated items;
   - derive a structured :class:`ConstraintSpec` (preference + count + temporal,
     plus optionally interest/keyword), constructed so the future positives
     satisfy it by design;
   - assemble a candidate pool (positives + constraint-violating hard negatives
     + constraint-satisfying distractors + popularity negatives);
   - template a complex NL query from the constraints.
3. Write ``tasks/``, ``groundtruth/`` and ``constraints/`` JSON files.

Item metadata for positives/history comes from the LMDB cache
(``CacheInteractionTool``); negatives are sampled from the in-memory index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
AGENTREC_ROOT = WORKSPACE_ROOT / "AgentRecBench"
DEFAULT_DATA_ROOT = WORKSPACE_ROOT / "AgentRecBench-data"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "goodreads"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AGENTREC_ROOT))

from mosaicrec.itemmeta import (  # noqa: E402
    extract_authors,
    genre_shelves,
    extract_shelves,
    normalize_item,
    parse_goodreads_date,
    parse_review_date,
    review_date_string,
    title_keywords,
)
from mosaicrec.domains import get_domain  # noqa: E402
from mosaicrec.query_gen import plan_query, render_query  # noqa: E402
from mosaicrec.solver import ConstrainedSetSolver  # noqa: E402
from mosaicrec.schema import (  # noqa: E402
    ConstraintSpec,
    GroundTruthRecord,
    TaskRecord,
    validate_example,
)


# --------------------------------------------------------------------------
# Index over the Goodreads item catalog (for sampling negatives).
# --------------------------------------------------------------------------
class ItemIndex:
    def __init__(self):
        self.genre_to_items: Dict[str, List[str]] = defaultdict(list)
        # Items whose *main* genre is the key, used to build negatives for the
        # genre-exploration predicate, which is judged on the main genre.
        self.primary_to_items: Dict[str, List[str]] = defaultdict(list)
        self.item_year: Dict[str, Optional[int]] = {}
        self.item_pop: Dict[str, int] = {}
        self.author_to_items: Dict[str, List[str]] = defaultdict(list)
        self.pop_list: List[str] = []  # popularity-sorted item ids
        self.top_genres: List[str] = []
        self.pop_percentiles: Dict[int, int] = {}  # p -> ratings_count threshold
        self.source: str = "goodreads"

    def build(
        self,
        item_path: Path,
        per_genre_cap: int = 4000,
        pop_keep: int = 8000,
        per_author_cap: int = 200,
        source: str = "goodreads",
    ):
        t0 = time.time()
        self.source = source
        pop_heap: List[Tuple[int, str]] = []
        all_pops: List[int] = []
        n = 0
        with item_path.open("r", encoding="utf-8") as f:
            for line in f:
                if f'"{source}"' not in line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if raw.get("source") != source:
                    continue
                m = normalize_item(raw)
                if m is None:
                    continue
                item_id = m["item_id"]
                genres = m["genres"]
                if not item_id or not genres:
                    continue
                year = m["year"]
                pop = m["ratings_count"] or 0
                added = False
                for g in genres[:6]:
                    bucket = self.genre_to_items[g]
                    if len(bucket) < per_genre_cap:
                        bucket.append(item_id)
                        added = True
                if not added:
                    continue
                primary = self.primary_to_items[genres[0]]
                if len(primary) < per_genre_cap:
                    primary.append(item_id)
                for aid in m["authors"]:
                    bucket = self.author_to_items[aid]
                    if len(bucket) < per_author_cap:
                        bucket.append(item_id)
                self.item_year[item_id] = year
                self.item_pop[item_id] = pop
                pop_heap.append((pop, item_id))
                all_pops.append(pop)
                n += 1
        pop_heap.sort(key=lambda x: x[0], reverse=True)
        self.pop_list = [i for _, i in pop_heap[:pop_keep]]
        self.top_genres = sorted(
            self.genre_to_items.keys(),
            key=lambda g: len(self.genre_to_items[g]),
            reverse=True,
        )
        all_pops.sort()
        for p in (10, 20, 30, 40, 50):
            idx = max(0, int(len(all_pops) * p / 100) - 1)
            self.pop_percentiles[p] = all_pops[idx] if all_pops else 0
        print(
            f"[index] {source} items indexed={n}, genres={len(self.genre_to_items)}, "
            f"authors={len(self.author_to_items)}, p30_pop={self.pop_percentiles.get(30)}, "
            f"elapsed={time.time()-t0:.1f}s"
        )


def _to_int(value: Any) -> Optional[int]:
    try:
        if value is None or value == "":
            return None
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def _dedup_by_id(
    metas: List[Dict[str, Any]], exclude: Optional[set] = None
) -> List[Dict[str, Any]]:
    """Deduplicate item metas by item_id (order-preserving), dropping ``exclude``."""
    seen = set(exclude or set())
    out: List[Dict[str, Any]] = []
    for m in metas:
        iid = m.get("item_id")
        if not iid or iid in seen:
            continue
        seen.add(iid)
        out.append(m)
    return out


# --------------------------------------------------------------------------
# Constraint derivation for a single user.
# --------------------------------------------------------------------------
def derive_constraints(
    history_metas: List[Dict[str, Any]],
    future_positive_metas: List[Dict[str, Any]],
    index: ItemIndex,
    rng: random.Random,
    min_positives: int,
    max_positives: int,
    family_probs: Optional[Dict[str, float]] = None,
    defer_set_level: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return a dict describing the derived task, or None if infeasible.

    Keys: ``spec``, ``positives``, ``focus_genre``, ``exclude_genre``,
    ``focus_is_top_genre``, ``read_authors``, ``soft_preferences``.

    ``defer_set_level`` leaves the set-level families unset. The large-``K``
    build needs them fitted to a gold set that does not exist yet at this
    point, and fitting them twice would re-roll the activation draws, so the
    caller takes responsibility for calling :func:`_derive_set_level` once the
    gold set is final.

    ``focus_is_top_genre`` is True when the focus genre is also the single most
    frequently read genre in the history; only then can the preference
    constraint be phrased as an *inferred* ("your most-read genre") query
    without becoming ambiguous.

    Optional cross-source and set-level families are added opportunistically and
    are always derived so the ground-truth positive set satisfies them by
    construction (guaranteeing feasibility).
    """
    fp = {
        "cross_source": 0.5,
        "min_new_authors": 0.3,
        "exclude_history_genres": 0.35,
        "require_history_shelves": 0.3,
        "diversity": 0.5,
        "novelty": 0.35,
        "explore_exploit": 0.25,
        "reawaken": 0.3,
        # long_tail is not listed here: it is derived after the candidate pool
        # exists, by :func:`derive_long_tail`.
    }
    if family_probs:
        fp.update(family_probs)

    domain = get_domain(index.source)
    history_genre_freq = Counter()
    for m in history_metas:
        for g in domain.topic_vocabulary(m.get("genres", []) or []):
            history_genre_freq[g] += 1
    if not history_genre_freq:
        return None
    ranked_history_genres = history_genre_freq.most_common()
    top_history_genre = ranked_history_genres[0][0]
    top_history_genre_is_unique = (
        len(ranked_history_genres) == 1
        or ranked_history_genres[0][1] > ranked_history_genres[1][1]
    )
    history_genres = set(history_genre_freq)

    # focus genre: habitually read AND present in future positives.
    future_genre_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in future_positive_metas:
        for g in domain.topic_vocabulary(m.get("genres", []) or []):
            future_genre_items[g].append(m)

    candidate_focus = [
        g for g, _ in history_genre_freq.most_common()
        if len(future_genre_items.get(g, [])) >= min_positives
    ]
    if not candidate_focus:
        return None
    focus_genre = candidate_focus[0]

    positives = future_genre_items[focus_genre]
    # If the catalog carries publication years (Goodreads), prefer year-bearing
    # positives so the temporal year constraint can be derived. For sources
    # without years (Amazon/Yelp) keep all positives and skip that predicate.
    positives_with_year = [m for m in positives if m.get("year") is not None]
    has_year = len(positives_with_year) >= min_positives
    if has_year:
        positives = positives_with_year
    if len(positives) < min_positives:
        return None
    if len(positives) > max_positives:
        positives = positives[:max_positives]

    spec = ConstraintSpec()

    # preference (always): include focus genre; exclude a "tired"/unrelated genre.
    spec.include_genres = [focus_genre]
    positive_genres = set()
    for m in positives:
        positive_genres.update(m.get("genres", []) or [])
    history_only_genres = [
        g for g in history_genre_freq if g not in positive_genres and g != focus_genre
    ]
    exclude_genre: Optional[str] = None
    if history_only_genres:
        exclude_genre = rng.choice(history_only_genres)
    else:
        pool = [g for g in index.top_genres[:50] if g not in positive_genres]
        if pool:
            exclude_genre = rng.choice(pool)
    if exclude_genre:
        spec.exclude_genres = [exclude_genre]

    # count (always): exact size + per-author diversity cap.
    spec.target_size = len(positives)
    author_counts = Counter()
    for m in positives:
        for a in m.get("authors", []) or []:
            author_counts[a] += 1
    observed_max = max(author_counts.values()) if author_counts else 1
    spec.max_per_author = max(1, observed_max)

    # temporal: min publication year (only if the catalog has years) + exclude
    # already-read history (available for every source).
    if has_year:
        spec.min_publication_year = min(m["year"] for m in positives if m.get("year") is not None)
    spec.exclude_read_items = sorted({m["item_id"] for m in history_metas if m.get("item_id")})

    # optional: interest (shelf shared by all positives) OR keyword.
    optional = rng.random()
    common_shelves = None
    for m in positives:
        s = set(m.get("shelves", []) or [])
        common_shelves = s if common_shelves is None else (common_shelves & s)
    common_shelves = (common_shelves or set()) - {focus_genre}
    common_shelves = [
        s for s in genre_shelves(sorted(common_shelves))
        if _usable_interest_tag(s)
    ]

    if optional < 0.5 and common_shelves:
        spec.include_shelves = [rng.choice(common_shelves)]
    else:
        # keyword shared by a majority of positives; keep only matching positives
        kw, kept = _majority_keyword(positives, min_positives, focus_genre)
        if kw and len(kept) >= min_positives:
            spec.keyword = kw
            positives = kept
        elif common_shelves:
            spec.include_shelves = [rng.choice(common_shelves)]

    # cross_source (optional): exclude authors the reader already read. This is
    # a history x author-metadata join. Filter positives to non-read authors so
    # the ground-truth set stays feasible.
    read_authors = set()
    for m in history_metas:
        read_authors.update(m.get("authors", []) or [])
    if fp["cross_source"] > 0 and read_authors and rng.random() < fp["cross_source"]:
        kept = [
            m for m in positives
            if not (set(m.get("authors", []) or []) & read_authors)
        ]
        if len(kept) >= min_positives:
            positives = kept
            spec.exclude_read_authors = sorted(read_authors)

    # cross_source: min_new_authors (set-level, softer than exclude_read_authors).
    # Only activate if exclude_read_authors was NOT set (they are alternatives).
    if (
        not spec.exclude_read_authors
        and fp.get("min_new_authors", 0.3) > 0
        and read_authors
        and len(positives) >= 4
        and rng.random() < fp.get("min_new_authors", 0.3)
    ):
        spec.read_author_ids = sorted(read_authors)
        new_author_items = [
            m for m in positives
            if not (set(m.get("authors", []) or []) & read_authors)
        ]
        import math
        spec.min_new_authors = max(2, math.ceil(len(positives) * 0.6))
        if len(new_author_items) < spec.min_new_authors:
            spec.min_new_authors = None
            spec.read_author_ids = []

    # cross_source: exclude_history_genres (genre exploration).
    # The gold value is exactly the rule the query states -- the reader's most
    # frequent history genres, minus the one being recommended. An earlier
    # version narrowed this to genres no positive happened to carry, which kept
    # the task feasible but made the target unrecoverable: nothing in the query
    # told the agent which subset of the reader's genres was the intended one.
    if (
        fp.get("exclude_history_genres", 0.35) > 0
        and len(history_genres) >= 3
        and rng.random() < fp.get("exclude_history_genres", 0.35)
    ):
        hist_genre_freq = Counter(
            pg
            for m in history_metas
            if (pg := _primary_genre(m)) is not None and pg != focus_genre
        )
        top_history_genres = _unambiguous_top_k(hist_genre_freq, max_k=3)
        if top_history_genres:
            kept = [
                m for m in positives
                if _primary_genre(m) not in set(top_history_genres)
            ]
            if len(kept) >= min_positives:
                positives = kept
                spec.exclude_history_genres = top_history_genres

    # cross_source: require_history_shelves (shelf affinity).
    # Same contract: the gold shelves are the top of the history shelf ranking
    # (excluding the recommended genre, which the query says to ignore), and the
    # predicate is only emitted when that ranking has no tie at the cut.
    if (
        fp.get("require_history_shelves", 0.3) > 0
        and rng.random() < fp.get("require_history_shelves", 0.3)
    ):
        # Ranked over topical tags only. The raw shelf list is dominated by
        # shelving status ("to-read", "currently-reading"), which almost every
        # book carries, so ranking over it produces a constraint that any
        # candidate satisfies. ``genres`` is the same list with those removed.
        shelf_freq = Counter()
        for m in history_metas:
            for s in m.get("genres", []) or []:
                if s and s != focus_genre:
                    shelf_freq[s] += 1
        top_shelves = _unambiguous_top_k(shelf_freq, max_k=3, min_count=2)
        if top_shelves:
            kept = [
                m for m in positives
                if _matches_any(m.get("shelves", []) or [], top_shelves)
            ]
            if len(kept) >= min_positives:
                positives = kept
                spec.require_history_shelves = top_shelves

    # final item-level feasibility: positives must satisfy every item-level
    # constraint (now including cross_source).
    from mosaicrec.constraints import item_satisfies

    positives = [m for m in positives if item_satisfies(m, spec)]
    if len(positives) < min_positives:
        return None
    if len(positives) > max_positives:
        positives = positives[:max_positives]
    spec.target_size = len(positives)

    # ---- set-level families, derived from the *final* positive set so the
    # gold set satisfies each by construction (tightest binding value). ----
    if not defer_set_level:
        _derive_set_level(spec, positives, history_metas, history_genres, index, rng, fp)

    soft_preferences: List[str] = []
    # A soft, behavioral-alignment-only signal: "match the reader's recent
    # taste". Never enters CSR; recorded for the alignment analysis.
    if rng.random() < 0.5:
        soft_preferences.append("match_recent_taste")

    focus_is_top_genre = (
        focus_genre == top_history_genre and top_history_genre_is_unique
    )
    return {
        "spec": spec,
        "positives": positives,
        "focus_genre": focus_genre,
        "exclude_genre": exclude_genre,
        "focus_is_top_genre": focus_is_top_genre,
        "read_authors": read_authors,
        "soft_preferences": soft_preferences,
        # Handed back so a deferred set-level fit can run against the same
        # history view and the same activation probabilities.
        "history_genres": history_genres,
        "family_probs": fp,
    }


def _derive_set_level(
    spec: ConstraintSpec,
    positives: List[Dict[str, Any]],
    history_metas: List[Dict[str, Any]],
    history_genres: set,
    index: ItemIndex,
    rng: random.Random,
    fp: Dict[str, float],
) -> None:
    """Attach set-level families that the positive set already satisfies.

    All set-level families are defined over the canonical *primary genre* (one
    per item) so coverage / caps are meaningful rather than dominated by the
    long, noisy raw shelf list.
    """
    size = len(positives)

    def pg(m: Dict[str, Any]) -> Optional[str]:
        return m.get("primary_genre") or (m.get("genres", [None]) or [None])[0]

    genre_counts: Counter = Counter()
    for m in positives:
        g = pg(m)
        if g is not None:
            genre_counts[g] += 1
    distinct_genres = len(genre_counts)

    # diversity: per-genre cap (tightest) + coverage (distinct count).
    if fp["diversity"] > 0 and distinct_genres >= 2 and rng.random() < fp["diversity"]:
        worst = max(genre_counts.values())
        spec.max_per_genre = worst
        if distinct_genres >= 3:
            spec.min_distinct_genres = distinct_genres

    # novel primary genres: those appearing in positives but never in history.
    novel_genres = sorted(set(genre_counts) - history_genres)
    novel_count = sum(1 for m in positives if pg(m) in set(novel_genres))

    # novelty: >= N items in history-external genres.
    if fp["novelty"] > 0 and novel_count >= 1 and rng.random() < fp["novelty"]:
        spec.novel_genres = novel_genres
        spec.min_novel_items = novel_count
    # explore_exploit: target alpha = novel fraction (only if novelty not set,
    # to avoid a redundant pair on the same signal).
    elif fp["explore_exploit"] > 0 and novel_count >= 1 and rng.random() < fp["explore_exploit"]:
        spec.novel_genres = novel_genres
        spec.explore_fraction = round(novel_count / size, 3)

    # reawaken: genres liked in the early history window but absent recently.
    if fp["reawaken"] > 0 and len(history_metas) >= 6 and rng.random() < fp["reawaken"]:
        half = len(history_metas) // 2
        early = history_metas[:half]
        late = history_metas[half:]
        early_genres: Counter = Counter()
        for m in early:
            g = pg(m)
            if g is not None:
                early_genres[g] += 1
        late_genres = {pg(m) for m in late if pg(m) is not None}
        forgotten = [g for g, _ in early_genres.most_common() if g not in late_genres]
        forgotten_hit = sum(1 for m in positives if pg(m) in set(forgotten))
        if forgotten and forgotten_hit >= 1:
            spec.forgotten_genres = forgotten
            spec.min_forgotten_items = forgotten_hit

    # long_tail is derived later, in :func:`derive_long_tail`, because its
    # threshold is relative to the candidate pool and the pool does not exist
    # yet at this point.


def _primary_genre_of(m: Dict[str, Any]) -> Optional[str]:
    return m.get("primary_genre") or (m.get("genres", [None]) or [None])[0]


def grow_witness(
    positives: List[Dict[str, Any]],
    pool: List[str],
    pool_meta: Any,
    spec: ConstraintSpec,
    target_size: int,
    rng: random.Random,
) -> Optional[List[Dict[str, Any]]]:
    """Extend the observed positives into a gold set of exactly ``target_size``.

    Set size is otherwise pinned to the number of future positives a reader
    happened to produce, which caps it at eight and leaves a median of four.
    That is the quantity the bookkeeping load scales with: satisfying six
    simultaneous counting predicates over four slots is nearly determined,
    while over twenty-five it is not. Enlarging the pool does not substitute,
    because an agent that constructs rather than samples never pays for the
    candidates it skips.

    The extension is greedy against the thresholds that get fitted to it
    afterwards: spreading primary genres drives the per-genre cap down and the
    distinct-genre floor up, preferring unread authors raises the new-author
    floor, and preferring low rating counts raises the long-tail floor. A
    uniformly sampled witness would instead fit loose thresholds and produce a
    larger set that is no harder to build.
    """
    from mosaicrec.constraints import item_satisfies

    witness = list(positives)
    if len(witness) >= target_size:
        return witness[:target_size]

    seen = {m["item_id"] for m in witness}
    # Sorted before shuffling: pool order must not depend on the interpreter's
    # per-process string hash seed. See the determinism note in the README.
    valid: List[Dict[str, Any]] = []
    for item_id in sorted(pool):
        if item_id in seen:
            continue
        meta = pool_meta(item_id)
        if meta and item_satisfies(meta, spec):
            valid.append(meta)
    if len(witness) + len(valid) < target_size:
        return None
    rng.shuffle(valid)

    read_authors = set(spec.read_author_ids or spec.exclude_read_authors)
    genre_counts: Counter = Counter()
    author_counts: Counter = Counter()
    for m in witness:
        genre = _primary_genre_of(m)
        if genre is not None:
            genre_counts[genre] += 1
        for a in m.get("authors", []) or []:
            author_counts[a] += 1

    def binding_key(m: Dict[str, Any]) -> tuple:
        authors = m.get("authors", []) or []
        return (
            genre_counts.get(_primary_genre_of(m), 0),
            max((author_counts.get(a, 0) for a in authors), default=0),
            1 if set(authors) & read_authors else 0,
            m.get("ratings_count", 0) or 0,
        )

    while len(witness) < target_size and valid:
        pick = min(valid, key=binding_key)
        valid.remove(pick)
        witness.append(pick)
        genre = _primary_genre_of(pick)
        if genre is not None:
            genre_counts[genre] += 1
        for a in pick.get("authors", []) or []:
            author_counts[a] += 1
    return witness if len(witness) == target_size else None


def refit_count_family(spec: ConstraintSpec, gold_metas: List[Dict[str, Any]]) -> None:
    """Re-fit the gold-set-dependent count predicates after the gold set grew.

    ``max_per_author`` and ``min_new_authors`` were fitted to the positives
    inside :func:`derive_constraints`; a larger gold set makes both stale.
    """
    author_counts: Counter = Counter()
    for m in gold_metas:
        for a in m.get("authors", []) or []:
            author_counts[a] += 1
    spec.target_size = len(gold_metas)
    spec.max_per_author = max(1, max(author_counts.values()) if author_counts else 1)

    if spec.min_new_authors is None:
        return
    read_authors = set(spec.read_author_ids or spec.exclude_read_authors)
    observed_new = sum(
        1 for m in gold_metas if not (set(m.get("authors", []) or []) & read_authors)
    )
    fitted = min(max(2, math.ceil(len(gold_metas) * 0.6)), observed_new)
    if fitted < 2:
        spec.min_new_authors = None
        spec.read_author_ids = []
    else:
        spec.min_new_authors = fitted


def derive_budget(
    spec: ConstraintSpec, gold_metas: List[Dict[str, Any]], band_frac: float
) -> None:
    """Fit a ratings-count window centred on the gold set.

    The window is what makes the predicate bite: a one-sided budget is
    satisfied by always taking the smallest remaining item, so greedy solves
    it, while a band can be overshot from either side and an item that repairs
    the floor can break the ceiling.
    """
    total = sum((m.get("ratings_count", 0) or 0) for m in gold_metas)
    if total <= 0:
        return
    half = max(1, round(total * band_frac))
    spec.min_total_ratings = max(0, total - half)
    spec.max_total_ratings = total + half


LONG_TAIL_PERCENTILE = 30


def pool_pop_threshold(
    pool: List[str], pops: Dict[str, int], percentile: int = LONG_TAIL_PERCENTILE
) -> int:
    """Ratings-count cut separating the long tail of a candidate pool.

    Defined over the pool rather than the whole catalog. The catalog-wide cut
    sits far below anything a reader actually finishes, so almost no ground-truth
    set contained a qualifying item, and the value was not something an agent
    could work out from the sixty items it can see.
    """
    ranked = sorted(pops.get(i, 0) for i in pool)
    if not ranked:
        return 0
    return ranked[max(0, int(len(ranked) * percentile / 100) - 1)]


def derive_long_tail(
    spec: ConstraintSpec,
    positives: List[Dict[str, Any]],
    pool: List[str],
    pops: Dict[str, int],
    rng: random.Random,
    fp: Dict[str, float],
) -> None:
    """Attach the long-tail set-level constraint, sized to the gold set."""
    if fp.get("long_tail", 0.0) <= 0 or rng.random() >= fp["long_tail"]:
        return
    thr = pool_pop_threshold(pool, pops)
    lt_count = sum(1 for m in positives if (m.get("ratings_count", 0) or 0) <= thr)
    # A single long-tail item is often satisfied accidentally. Keep the family
    # only when the gold set supports a meaningful two-item requirement.
    if lt_count >= 2:
        spec.pop_threshold = thr
        spec.min_long_tail_items = max(2, lt_count)


def _keyword_matches(token: str, meta: Dict[str, Any]) -> bool:
    title = (meta.get("title", "") or "").lower()
    shelves = meta.get("shelves", []) or []
    return token in title or any(token in s for s in shelves)


def _usable_interest_tag(tag: str) -> bool:
    """Reject status, numeric, and obviously machine-generated list tags."""
    tag = str(tag).strip().lower()
    if not tag or not re.search(r"[a-z]", tag):
        return False
    if re.fullmatch(r"\d+(?:[-_]\d+)*", tag):
        return False
    if re.match(r"^(?:list|shelf|books?)[-_]?\d+$", tag):
        return False
    return 3 <= len(tag) <= 60


def _matches_any(values: List[str], targets: List[str]) -> bool:
    """True if any value appears in targets."""
    vset = set(values)
    return any(t in vset for t in targets)


def _primary_genre(meta: Dict[str, Any]) -> Optional[str]:
    """The item's single canonical genre, as the constraint checker sees it."""
    return meta.get("primary_genre") or (meta.get("genres") or [None])[0]


def _unambiguous_top_k(
    freq: Counter, max_k: int = 3, min_count: int = 1
) -> List[str]:
    """Return the top-k entries only when that set is uniquely determined.

    A query can say "the reader's three most-read genres" only if exactly one
    set of three answers it. When the k-th and (k+1)-th entries are tied, several
    sets are equally correct and no agent can be expected to pick the one that
    happens to sit in the gold label, so this backs off to a smaller k and gives
    up entirely when even k=2 is tied. ``Counter.most_common`` breaks ties by
    insertion order, which is why the tie has to be excluded explicitly rather
    than relied upon.
    """
    ranked = [(g, c) for g, c in freq.most_common() if c >= min_count]
    if len(ranked) <= 1:
        return [g for g, _ in ranked]
    for k in range(min(max_k, len(ranked)), 1, -1):
        if k == len(ranked) or ranked[k - 1][1] > ranked[k][1]:
            return [g for g, _ in ranked[:k]]
    return []


def _majority_keyword(
    positives: List[Dict[str, Any]], min_keep: int, focus_genre: str
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Pick a search keyword shared by a majority of positives.

    Candidate tokens come from title words plus topical shelves (excluding the
    focus genre). A keyword matches a positive when it appears in the title or
    any shelf, consistent with the constraint checker. Returns (keyword,
    kept_positives).
    """
    if not positives:
        return None, []
    freq: Counter = Counter()
    for m in positives:
        tokens = set(title_keywords(m.get("title", "")))
        tokens |= {g for g in (m.get("genres", []) or []) if g != focus_genre}
        for tok in sorted(tokens):
            if len(tok) >= 4:
                freq[tok] += 1
    for token, count in freq.most_common():
        if count < max(2, min_keep):
            break
        kept = [m for m in positives if _keyword_matches(token, m)]
        if len(kept) >= min_keep:
            return token, kept
    return None, []


# --------------------------------------------------------------------------
# Candidate pool assembly.
# --------------------------------------------------------------------------
def build_candidate_pool(
    positives: List[Dict[str, Any]],
    spec: ConstraintSpec,
    focus_genre: str,
    exclude_genre: Optional[str],
    history_item_ids: List[str],
    index: ItemIndex,
    rng: random.Random,
    pool_size: int,
    read_authors: Optional[set] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Return (pool_item_ids, composition) where ``composition`` counts how many
    items were added for each negative type (plus ``positive``)."""
    positive_ids = {m["item_id"] for m in positives}
    history_set = set(history_item_ids)
    pool = set(positive_ids)
    composition: Dict[str, int] = {"positive": len(positive_ids)}

    def _add(item_ids: List[str], n: int, label: str) -> None:
        pickable = [i for i in item_ids if i not in pool and i not in positive_ids]
        rng.shuffle(pickable)
        added = 0
        for i in pickable[:n]:
            if i not in pool:
                pool.add(i)
                added += 1
        composition[label] = composition.get(label, 0) + added

    n_neg = max(pool_size - len(positive_ids), 0)
    has_author_join = bool(spec.exclude_read_authors and read_authors)
    has_genre_explore = bool(spec.exclude_history_genres)
    # Catalogs without release dates (Amazon, Yelp) can never populate the
    # year-violator class. Left as-is its share would fall through to the
    # popularity top-up and quietly make those pools easier than the Goodreads
    # ones, so it is reassigned to the two hard classes that need no year. The
    # test is a property of the catalog rather than of this task: a Goodreads
    # task that happens not to carry a year window keeps the original budget,
    # which is what the published split was built with.
    has_year_window = get_domain(index.source).supports_year
    year_share = 0.20 if has_year_window else 0.0
    spare = 0.20 - year_share
    budget = {
        "year_violator": int(n_neg * year_share),
        "exclude_violator": int(n_neg * (0.12 + spare * 0.5)),
        "already_read": min(int(n_neg * 0.10), len(history_set)),
        "author_violator": int(n_neg * 0.12) if has_author_join else 0,
        "genre_explore_violator": int(n_neg * 0.10) if has_genre_explore else 0,
        "distractor": int(n_neg * (0.18 + spare * 0.5)),
        "popularity": int(n_neg * 0.13),
    }

    # year violators: focus-genre items published before the min year
    focus_items = index.genre_to_items.get(focus_genre, [])
    year_violators = [
        i for i in focus_items
        if (index.item_year.get(i) is not None
            and spec.min_publication_year is not None
            and index.item_year[i] < spec.min_publication_year)
    ]
    _add(year_violators, budget["year_violator"], "year_violator")

    # exclude-genre violators
    if exclude_genre:
        _add(index.genre_to_items.get(exclude_genre, []), budget["exclude_violator"], "exclude_violator")

    # already-read history items (violate the temporal exclude constraint)
    _add(sorted(history_set), budget["already_read"], "already_read")

    # author violators: other (unread) books by authors the reader has read.
    # These are focus-genre-plausible items that violate the cross-source join.
    if budget["author_violator"] and read_authors:
        author_items: List[str] = []
        for aid in sorted(read_authors):
            author_items.extend(index.author_to_items.get(aid, []))
        _add(author_items, budget["author_violator"], "author_violator")

    # genre exploration violators: items whose main genre is one the reader
    # already reads (violates exclude_history_genres).
    if budget["genre_explore_violator"] and spec.exclude_history_genres:
        genre_explore_items: List[str] = []
        for g in spec.exclude_history_genres:
            genre_explore_items.extend(index.primary_to_items.get(g, []))
        _add(genre_explore_items, budget["genre_explore_violator"], "genre_explore_violator")

    # constraint-satisfying distractors: same focus genre, recent enough. With
    # no year window the focus genre alone is what makes them plausible.
    if has_year_window:
        distractors = [
            i for i in focus_items
            if (index.item_year.get(i) is not None
                and spec.min_publication_year is not None
                and index.item_year[i] >= spec.min_publication_year)
        ]
    else:
        distractors = list(focus_items)
    _add(distractors, budget["distractor"], "distractor")

    # popularity negatives (easy)
    _add(index.pop_list, budget["popularity"], "popularity")

    # top up with popularity if short
    if len(pool) < pool_size:
        _add(index.pop_list, pool_size - len(pool), "popularity")

    # Sorted before shuffling: iterating the set directly would order the pool
    # by string hash, which Python randomizes per process, so the same seed
    # would otherwise yield a different benchmark on every run.
    pool_list = sorted(pool)
    rng.shuffle(pool_list)
    return pool_list, composition


def classify_candidate_pool(
    pool: List[str],
    positive_ids: set,
    spec: ConstraintSpec,
    get_meta,
) -> Dict[str, List[str]]:
    """Post-classify candidates by their actual full item-level specification."""
    from mosaicrec.constraints import item_level_predicate_violations

    buckets = {
        "exact_one_violation": [],
        "multi_violation": [],
        "valid_distractor": [],
    }
    for item_id in pool:
        if item_id in positive_ids:
            continue
        violations = item_level_predicate_violations(get_meta(item_id), spec)
        if len(violations) == 1:
            buckets["exact_one_violation"].append(item_id)
        elif len(violations) > 1:
            buckets["multi_violation"].append(item_id)
        else:
            buckets["valid_distractor"].append(item_id)
    return buckets


def measure_set_pressure(
    pool: List[str],
    spec: ConstraintSpec,
    get_meta,
    rng: random.Random,
    trials: int,
) -> Dict[str, Any]:
    """Measure how often set-blind sampling fails global composition rules."""
    from mosaicrec.constraints import evaluate_set, item_satisfies

    k = spec.target_size or 0
    item_valid = [i for i in pool if item_satisfies(get_meta(i), spec)]
    family_failures: Counter = Counter()
    failures = 0
    attempted = max(0, int(trials))
    if k <= 0 or len(item_valid) < k:
        attempted = 0
    for _ in range(attempted):
        chosen = rng.sample(item_valid, k)
        report = evaluate_set(
            chosen,
            {i: get_meta(i) for i in chosen},
            spec,
            candidate_list=pool,
        )
        if not report["overall_pass"]:
            failures += 1
        for family, detail in report["per_family"].items():
            if family not in {"preference", "interest", "temporal", "keyword"}:
                family_failures[family] += int(not detail.get("pass", False))
    rate = failures / attempted if attempted else 0.0
    return {
        "trials": attempted,
        "item_valid_candidates": len(item_valid),
        "set_blind_failure_rate": round(rate, 4),
        "binding_family_rates": {
            family: round(count / attempted, 4)
            for family, count in sorted(family_failures.items())
            if attempted
        },
    }


# --------------------------------------------------------------------------
# Main build loop.
# --------------------------------------------------------------------------
def build(args) -> None:
    from websocietysimulator.tools import CacheInteractionTool

    data_root: Path = args.data_root
    out_root: Path = args.out_dir
    (out_root / "tasks").mkdir(parents=True, exist_ok=True)
    (out_root / "groundtruth").mkdir(parents=True, exist_ok=True)
    (out_root / "constraints").mkdir(parents=True, exist_ok=True)

    source = getattr(args, "source", "goodreads")
    domain = get_domain(source)
    index = ItemIndex()
    index.build(data_root / "output_data_all" / "item.json", source=source)

    cache = CacheInteractionTool(str(data_root / "output_data_all"))

    review_path = data_root / "output_data_all" / "review.json"
    rng_global = random.Random(args.seed)

    def meta_of(item_id: str) -> Optional[Dict[str, Any]]:
        return normalize_item(cache.get_item(item_id=item_id))

    written = 0
    users_seen = 0
    family_counter: Counter = Counter()
    positive_size_counter: Counter = Counter()
    mode_counter: Counter = Counter()  # "{family}:{mode}" -> count
    bucket_counter: Counter = Counter()
    pressure_rates: List[float] = []
    build_config = {
        "build_version": 2,
        **{
            key: getattr(args, key)
            for key in (
                "seed", "source", "family_scope", "num_tasks", "min_hist",
                "max_history_size", "future_frac", "min_positives",
                "max_positives", "min_pos_stars", "witness_size",
                "ratings_band_frac", "pool_size",
                "set_pressure_threshold", "set_pressure_trials",
            )
        },
        "family_probs": dict(sorted(args.family_probs.items())),
        "long_tail_percentile": LONG_TAIL_PERCENTILE,
    }
    build_fingerprint = hashlib.sha256(
        json.dumps(build_config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    t0 = time.time()

    cur_user: Optional[str] = None
    buffer: List[Dict[str, Any]] = []

    def process_user(user_id: str, reviews: List[Dict[str, Any]]) -> bool:
        nonlocal written
        dated = []
        for r in reviews:
            dt = parse_review_date(r)
            if dt is None:
                continue
            dated.append((dt, r))
        if len(dated) < args.min_hist:
            return False
        dated.sort(key=lambda x: x[0])

        split = int(len(dated) * (1 - args.future_frac))
        split = max(split, 1)
        history = [r for _, r in dated[:split]]
        if args.max_history_size is not None:
            history = history[-max(1, args.max_history_size):]
        future = [r for _, r in dated[split:]]
        if not future:
            return False

        history_metas = _dedup_by_id([m for m in (meta_of(r["item_id"]) for r in history) if m])
        future_pos = [
            r for r in future
            if r.get("stars") is not None and float(r["stars"]) >= args.min_pos_stars
        ]
        # Deduplicate future positives by item_id: some sources (e.g. Amazon)
        # contain repeated reviews of the same item, which would otherwise put
        # duplicate ids in the gold set and make an exact-size distinct set
        # infeasible. Also drop future items already present in history.
        history_ids = {m["item_id"] for m in history_metas}
        future_metas = _dedup_by_id(
            [m for m in (meta_of(r["item_id"]) for r in future_pos) if m],
            exclude=history_ids,
        )
        if len(history_metas) < 3 or len(future_metas) < args.min_positives:
            return False

        rng = random.Random(f"{args.seed}:{user_id}")
        derived = derive_constraints(
            history_metas, future_metas, index, rng,
            args.min_positives, args.max_positives, args.family_probs,
            defer_set_level=args.witness_size is not None,
        )
        if derived is None:
            return False
        spec = derived["spec"]
        positives = derived["positives"]
        focus_genre = derived["focus_genre"]
        exclude_genre = derived["exclude_genre"]
        focus_is_top_genre = derived["focus_is_top_genre"]
        read_authors = derived["read_authors"]

        history_item_ids = [m["item_id"] for m in history_metas]
        pool, pool_composition = build_candidate_pool(
            positives, spec, focus_genre, exclude_genre,
            history_item_ids, index, rng, args.pool_size, read_authors,
        )

        pool_meta_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        def pool_meta(item_id: str) -> Optional[Dict[str, Any]]:
            if item_id not in pool_meta_cache:
                pool_meta_cache[item_id] = meta_of(item_id)
            return pool_meta_cache[item_id]

        # Large-K build: the gold set stops being "whatever the reader liked
        # next" and becomes a certified subset of the pool, so the set-level
        # families are fitted to that instead. Set size is the quantity the
        # counting predicates scale with, and it is the one axis the published
        # probes never moved.
        gold_metas = positives
        if args.witness_size is not None:
            grown = grow_witness(
                positives, pool, pool_meta, spec, args.witness_size, rng
            )
            if grown is None:
                return False
            gold_metas = grown
            refit_count_family(spec, gold_metas)
            _derive_set_level(
                spec,
                gold_metas,
                history_metas,
                derived["history_genres"],
                index,
                rng,
                derived["family_probs"],
            )

        # long_tail is the one family whose threshold is defined over the
        # candidate pool, so it is derived once the pool is fixed. Nothing in
        # pool assembly depends on it, so the ordering is safe.
        pool_pops = dict(index.item_pop)
        for m in gold_metas:
            pool_pops.setdefault(m["item_id"], m.get("ratings_count", 0) or 0)
        derive_long_tail(spec, gold_metas, pool, pool_pops, rng, args.family_probs)
        if args.ratings_band_frac is not None:
            derive_budget(spec, gold_metas, args.ratings_band_frac)

        positive_id_set = {m["item_id"] for m in gold_metas}
        candidate_buckets = classify_candidate_pool(
            pool, positive_id_set, spec, pool_meta
        )
        pressure = measure_set_pressure(
            pool,
            spec,
            pool_meta,
            random.Random(f"{args.seed}:{user_id}:pressure"),
            args.set_pressure_trials,
        )
        # Dropping diversity uses its own threshold. Tying it to the global one
        # makes the two work against each other: raising the global bar to
        # demand harder tasks prunes every family that is not individually
        # dominant, which leaves one family carrying the task and removes the
        # interaction between families that made it hard.
        diversity_floor = (
            args.diversity_drop_threshold
            if args.diversity_drop_threshold is not None
            else args.set_pressure_threshold
        )
        if (
            (spec.max_per_genre is not None or spec.min_distinct_genres is not None)
            and pressure["binding_family_rates"].get("diversity", 0.0)
            < diversity_floor
        ):
            spec.max_per_genre = None
            spec.min_distinct_genres = None
            pressure = measure_set_pressure(
                pool,
                spec,
                pool_meta,
                random.Random(f"{args.seed}:{user_id}:pressure"),
                args.set_pressure_trials,
            )
        meaningful_global = any(
            (
                spec.max_per_author is not None,
                bool(spec.genre_composition),
                spec.min_new_authors is not None,
                spec.max_per_genre is not None,
                spec.min_distinct_genres is not None,
                spec.min_novel_items is not None,
                spec.explore_fraction is not None,
                spec.min_forgotten_items is not None,
                spec.min_long_tail_items is not None,
                spec.max_total_ratings is not None,
            )
        )
        if (
            not meaningful_global
            or pressure["trials"] == 0
            or pressure["set_blind_failure_rate"] < args.set_pressure_threshold
        ):
            return False

        # Coordination difficulty comes from set-level families competing, not
        # from one of them being hard to satisfy on its own. A task can fail
        # nearly every random draw while still admitting a wide feasible region
        # once its single binding quota is respected. Requiring several
        # families to each bind independently is what forces a choice made for
        # one of them to be checked against the others.
        if args.min_binding_families > 1:
            binding = sum(
                1
                for family, rate in pressure["binding_family_rates"].items()
                if family != "count" and rate >= args.per_family_binding_threshold
            )
            if binding < args.min_binding_families:
                return False

        # Unbounded exact search certifies feasibility independently of the
        # observed positive set. In the large-K build the witness already is a
        # feasible subset of the pool, so an unbounded search would only re-find
        # what construction guaranteed -- at a cost that grows with K. What is
        # not guaranteed there is that the *released* solver reaches it inside
        # its node budget, and that is the property the benchmark contract
        # actually rests on, so the budgeted solver is what has to succeed.
        solver = (
            ConstrainedSetSolver()
            if args.witness_size is not None
            else ConstrainedSetSolver(certify=True)
        )
        certified = solver.solve(pool, spec, pool_meta, spec.target_size)
        if not certified:
            return False

        plan = plan_query(spec, focus_genre, focus_is_top_genre, rng)
        query = render_query(spec, focus_genre, plan, rng, domain=domain.name)

        # final set-level feasibility: the gold positive set must satisfy the
        # full spec (item- AND set-level). Guaranteed by construction; assert.
        from mosaicrec.constraints import evaluate_set

        pos_ids = [m["item_id"] for m in gold_metas]
        pos_meta = {m["item_id"]: m for m in gold_metas}
        if not evaluate_set(pos_ids, pos_meta, spec)["overall_pass"]:
            return False

        # Behavioral-alignment provenance: how reachable / constraint-compatible
        # the observed future set is, to interpret CSR-vs-alignment later.
        from mosaicrec.constraints import item_satisfies as _isat

        future_ids = [m["item_id"] for m in future_metas]
        pool_set = set(pool)
        fut_in_pool = [i for i in future_ids if i in pool_set]
        future_meta_by_id = {m["item_id"]: m for m in future_metas}
        compat = [i for i in future_ids if _isat(future_meta_by_id.get(i), spec)]
        fpc_cov = len(fut_in_pool) / len(future_ids) if future_ids else 0.0
        cc_fut = len(compat) / len(future_ids) if future_ids else 0.0

        task_id = f"mosaicrec_{index.source}_{written}"
        task = TaskRecord(
            task_id=task_id,
            user_id=user_id,
            query=query,
            candidate_category=domain.candidate_category,
            candidate_list=pool,
            target_size=spec.target_size,
        )
        positive_ids = pos_ids
        families = spec.active_families()
        task_graph = spec.source_annotated_constraints()
        required_sources = spec.required_sources()
        frozen_history = []
        frozen_seen = set()
        allowed_history_ids = set(history_item_ids)
        for r in history:
            item_id = str(r.get("item_id"))
            if item_id not in allowed_history_ids or item_id in frozen_seen:
                continue
            frozen_seen.add(item_id)
            frozen_history.append(
                {
                    "item_id": item_id,
                    "stars": r.get("stars"),
                    "date": review_date_string(r),
                    **({"timestamp": r.get("timestamp")} if r.get("timestamp") is not None else {}),
                    **({"date_added": r.get("date_added")} if r.get("date_added") is not None else {}),
                }
            )
        gt = GroundTruthRecord(
            task_id=task_id,
            positive_items=positive_ids,
            constraint_families=families,
            history_size=len(history_metas),
            future_size=len(future_metas),
            history_interactions=frozen_history,
            query_modes=plan.to_dict(),
            pool_composition=pool_composition,
            num_constraints=len(families),
            task_graph=task_graph,
            required_sources=required_sources,
            num_sources=len(required_sources),
            num_cross_source_joins=spec.num_cross_source_joins(),
            num_set_level_constraints=spec.num_set_level_constraints(),
            soft_preferences=derived["soft_preferences"],
            future_items=future_ids,
            future_pos_candidate_coverage=round(fpc_cov, 4),
            constraint_compatible_future=round(cc_fut, 4),
            candidate_buckets=candidate_buckets,
            set_pressure=pressure,
            build_version=2,
            build_fingerprint=build_fingerprint,
        )

        # validate before writing
        validate_example(task.to_dict(), gt.to_dict(), spec.to_dict())

        idx = written
        _dump(out_root / "tasks" / f"task_{idx}.json", task.to_dict())
        _dump(out_root / "groundtruth" / f"groundtruth_{idx}.json", gt.to_dict())
        _dump(out_root / "constraints" / f"constraints_{idx}.json", spec.to_dict())

        family_counter.update(families)
        positive_size_counter[len(positive_ids)] += 1
        mode_counter.update(f"{fam}:{mode}" for fam, mode in plan.modes.items())
        bucket_counter.update(
            {name: len(items) for name, items in candidate_buckets.items()}
        )
        pressure_rates.append(pressure["set_blind_failure_rate"])
        written += 1
        return True

    with review_path.open("r", encoding="utf-8") as f:
        for line in f:
            if f'"{source}"' not in line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("source") != source:
                continue
            uid = obj.get("user_id")
            if uid != cur_user:
                if cur_user is not None and buffer:
                    users_seen += 1
                    process_user(cur_user, buffer)
                    if written >= args.num_tasks:
                        cur_user = None
                        buffer = []
                        break
                cur_user = uid
                buffer = [obj]
            else:
                buffer.append(obj)
        else:
            if cur_user is not None and buffer and written < args.num_tasks:
                users_seen += 1
                process_user(cur_user, buffer)

    stats = {
        "written_tasks": written,
        "users_seen": users_seen,
        "elapsed_sec": round(time.time() - t0, 1),
        "constraint_family_counts": dict(family_counter),
        "query_mode_counts": dict(sorted(mode_counter.items())),
        "positive_set_size_distribution": dict(sorted(positive_size_counter.items())),
        "candidate_bucket_counts": dict(sorted(bucket_counter.items())),
        "mean_set_blind_failure_rate": (
            round(sum(pressure_rates) / len(pressure_rates), 4)
            if pressure_rates else 0.0
        ),
        "build_version": 2,
        "build_fingerprint": build_fingerprint,
        "build_config": build_config,
        "out_dir": str(out_root),
    }
    _dump(out_root / "build_stats.json", stats)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Build the MosaicRec benchmark.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--min-hist", type=int, default=12, help="min dated interactions per user")
    p.add_argument(
        "--max-history-size",
        type=int,
        default=100,
        help="maximum frozen history interactions exposed by core tasks",
    )
    p.add_argument("--future-frac", type=float, default=0.3)
    p.add_argument("--min-positives", type=int, default=3)
    p.add_argument("--max-positives", type=int, default=8)
    p.add_argument("--min-pos-stars", type=float, default=4.0)
    p.add_argument(
        "--witness-size",
        type=int,
        default=None,
        help=(
            "Fix the gold set to exactly this many items, growing it beyond the "
            "future positives with a certified subset of the pool. Off by "
            "default, which pins set size to the positives (median 4). Set-level "
            "families are then fitted to the grown set."
        ),
    )
    p.add_argument(
        "--ratings-band-frac",
        type=float,
        default=None,
        help=(
            "Enable the budget family: require the summed ratings_count of the "
            "set to land within this fraction of the gold set's total. Off by "
            "default. 0.02 is a tight window."
        ),
    )
    p.add_argument("--pool-size", type=int, default=60)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--source", default="goodreads", help="catalog source id in the raw data (e.g. goodreads, amazon, yelp).")
    p.add_argument(
        "--family-scope",
        choices=["core", "extended"],
        default="core",
        help=(
            "core (default) uses only clearly-verifiable families and the main "
            "table; extended additionally enables the history-relative intent "
            "families (novelty / explore_exploit / reawaken) for the appendix."
        ),
    )
    # per-family activation probabilities for the optional MosaicRec families.
    p.add_argument("--p-cross-source", type=float, default=0.5)
    p.add_argument("--p-min-new-authors", type=float, default=0.3)
    p.add_argument("--p-diversity", type=float, default=0.5)
    p.add_argument("--p-novelty", type=float, default=0.35)
    p.add_argument("--p-explore", type=float, default=0.25)
    p.add_argument("--p-reawaken", type=float, default=0.3)
    # Offer long-tail whenever the gold set supports a meaningful (>=2 item)
    # requirement. Eligibility, rather than another random draw, should control
    # coverage because this family needs enough test examples to report alone.
    p.add_argument("--p-long-tail", type=float, default=1.0)
    p.add_argument(
        "--set-pressure-threshold",
        type=float,
        default=0.35,
        help="minimum deterministic set-blind failure rate for accepted core tasks",
    )
    p.add_argument("--set-pressure-trials", type=int, default=64)
    p.add_argument(
        "--diversity-drop-threshold",
        type=float,
        default=None,
        help=(
            "minimum solo binding rate for a diversity constraint to be kept; "
            "defaults to --set-pressure-threshold. Set it lower to keep "
            "diversity alive while raising the global bar."
        ),
    )
    p.add_argument(
        "--min-binding-families",
        type=int,
        default=1,
        help=(
            "require at least this many set-level families (excluding "
            "cardinality) to bind independently, which is what puts them in "
            "competition rather than making one of them hard alone."
        ),
    )
    p.add_argument(
        "--per-family-binding-threshold",
        type=float,
        default=0.25,
        help="solo failure rate at which a family counts toward the above.",
    )
    args = p.parse_args()
    # In core scope the history-relative "intent" families are disabled so the
    # main split's CSR rests on explicitly-stated, unambiguous constraints.
    if args.family_scope == "core":
        args.p_novelty = 0.0
        args.p_explore = 0.0
        args.p_reawaken = 0.0
    args.family_probs = {
        "cross_source": args.p_cross_source,
        "min_new_authors": args.p_min_new_authors,
        "diversity": args.p_diversity,
        "novelty": args.p_novelty,
        "explore_exploit": args.p_explore,
        "reawaken": args.p_reawaken,
        "long_tail": args.p_long_tail,
    }
    return args


if __name__ == "__main__":
    build(parse_args())
