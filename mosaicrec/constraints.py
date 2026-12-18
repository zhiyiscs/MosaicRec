"""Machine-checkable validators for MosaicRec :class:`ConstraintSpec`.

Two scopes:

- item-level: must hold for *every* recommended item (preference/interest,
  temporal, keyword). A failing item is a "violation".
- set-level: holds for the recommended set as a whole (count family:
  ``target_size``, ``max_per_author``, ``genre_composition``).

All functions operate on the normalized item view from
:mod:`mosaicrec.itemmeta` (``normalize_item``).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from .itemmeta import normalize_tag
from .schema import ConstraintSpec


def _matches_any(values: List[str], targets: List[str]) -> bool:
    """True if any value matches a target, comparing on the folded tag key."""
    vset = {normalize_tag(v) for v in values}
    return any(normalize_tag(t) in vset for t in targets)


def primary_genre(meta: Dict[str, Any]) -> Optional[str]:
    """Canonical single genre for set-level reasoning.

    Prefers the precomputed ``primary_genre`` field; falls back to the first
    entry of ``genres`` (so hand-built test items work without the field).
    """
    pg = meta.get("primary_genre")
    if pg:
        return pg
    genres = meta.get("genres") or []
    return genres[0] if genres else None


def item_level_violations(item: Optional[Dict[str, Any]], spec: ConstraintSpec) -> List[str]:
    """Return the list of item-level constraint families this item violates.

    A missing item (``None``) violates every active item-level family.
    """
    item_level = {"preference", "interest", "temporal", "keyword", "cross_source"}
    active_item_level = [f for f in spec.active_families() if f in item_level]
    if item is None:
        return active_item_level

    violations: List[str] = []
    shelves = item.get("shelves", []) or []
    genres = item.get("genres", []) or []
    title = (item.get("title") or "").lower()
    year = item.get("year")

    # preference: include >=1 include_genre, and no exclude_genre
    if spec.include_genres or spec.exclude_genres:
        ok = True
        if spec.include_genres and not _matches_any(genres, spec.include_genres):
            ok = False
        if spec.exclude_genres and _matches_any(genres, spec.exclude_genres):
            ok = False
        if not ok:
            violations.append("preference")

    # interest: include >=1 include_shelf, and no exclude_shelf
    if spec.include_shelves or spec.exclude_shelves:
        ok = True
        if spec.include_shelves and not _matches_any(shelves, spec.include_shelves):
            ok = False
        if spec.exclude_shelves and _matches_any(shelves, spec.exclude_shelves):
            ok = False
        if not ok:
            violations.append("interest")

    # temporal: publication-year window + not previously read
    if (
        spec.min_publication_year is not None
        or spec.max_publication_year is not None
        or spec.exclude_read_items
    ):
        ok = True
        if spec.min_publication_year is not None:
            if year is None or year < spec.min_publication_year:
                ok = False
        if spec.max_publication_year is not None:
            if year is None or year > spec.max_publication_year:
                ok = False
        if spec.exclude_read_items and item.get("item_id") in set(spec.exclude_read_items):
            ok = False
        if not ok:
            violations.append("temporal")

    # keyword: appear in title or any shelf
    if spec.keyword:
        kw = spec.keyword.lower()
        in_title = kw in title
        in_shelf = any(kw in s for s in shelves)
        if not (in_title or in_shelf):
            violations.append("keyword")

    # cross_source: multiple sub-checks depending on active predicates.
    if spec.exclude_read_authors or spec.exclude_history_genres or spec.require_history_shelves:
        cs_ok = True
        # Author exclusion: item-level only when min_new_authors is NOT set
        # (when min_new_authors is set, author novelty is checked at set level)
        if spec.exclude_read_authors and spec.min_new_authors is None:
            authors = set(item.get("authors", []) or [])
            if authors & set(spec.exclude_read_authors):
                cs_ok = False
        if spec.exclude_history_genres:
            # Judged on the item's main genre, not its whole tag list. A
            # Goodreads item carries around twenty shelves, so banning every
            # item that mentions a genre anywhere bans almost the entire
            # catalog and leaves no satisfiable set to find.
            pg = primary_genre(item)
            if pg is not None and _matches_any([pg], spec.exclude_history_genres):
                cs_ok = False
        if spec.require_history_shelves:
            if not _matches_any(shelves, spec.require_history_shelves):
                cs_ok = False
        if not cs_ok:
            violations.append("cross_source")

    return violations


def item_satisfies(item: Optional[Dict[str, Any]], spec: ConstraintSpec) -> bool:
    """True iff the item satisfies every active item-level constraint."""
    return not item_level_violations(item, spec)


def item_level_predicate_violations(
    item: Optional[Dict[str, Any]], spec: ConstraintSpec
) -> List[str]:
    """Return violated item-level predicate names, not coarser families.

    This is used for honest negative-pool diagnostics: an item that fails both
    ``include_genres`` and ``exclude_genres`` has two violations even though
    both predicates belong to the same ``preference`` family.
    """
    active = []
    for field in (
        "include_genres", "exclude_genres", "include_shelves",
        "exclude_shelves", "min_publication_year", "max_publication_year",
        "exclude_read_items", "keyword", "exclude_read_authors",
        "exclude_history_genres", "require_history_shelves",
    ):
        value = getattr(spec, field)
        if value not in (None, [], {}, ""):
            if field != "exclude_read_authors" or spec.min_new_authors is None:
                active.append(field)
    if item is None:
        return active

    shelves = item.get("shelves", []) or []
    genres = item.get("genres", []) or []
    authors = set(item.get("authors", []) or [])
    year = item.get("year")
    violations = []
    if spec.include_genres and not _matches_any(genres, spec.include_genres):
        violations.append("include_genres")
    if spec.exclude_genres and _matches_any(genres, spec.exclude_genres):
        violations.append("exclude_genres")
    if spec.include_shelves and not _matches_any(shelves, spec.include_shelves):
        violations.append("include_shelves")
    if spec.exclude_shelves and _matches_any(shelves, spec.exclude_shelves):
        violations.append("exclude_shelves")
    if spec.min_publication_year is not None and (
        year is None or year < spec.min_publication_year
    ):
        violations.append("min_publication_year")
    if spec.max_publication_year is not None and (
        year is None or year > spec.max_publication_year
    ):
        violations.append("max_publication_year")
    if spec.exclude_read_items and item.get("item_id") in set(spec.exclude_read_items):
        violations.append("exclude_read_items")
    if spec.keyword:
        kw = spec.keyword.lower()
        if kw not in (item.get("title") or "").lower() and not any(
            kw in shelf for shelf in shelves
        ):
            violations.append("keyword")
    if (
        spec.exclude_read_authors
        and spec.min_new_authors is None
        and authors & set(spec.exclude_read_authors)
    ):
        violations.append("exclude_read_authors")
    if spec.exclude_history_genres:
        pg = primary_genre(item)
        if pg is not None and _matches_any([pg], spec.exclude_history_genres):
            violations.append("exclude_history_genres")
    if spec.require_history_shelves and not _matches_any(
        shelves, spec.require_history_shelves
    ):
        violations.append("require_history_shelves")
    return violations


def evaluate_set(
    rec_item_ids: List[str],
    items_meta: Dict[str, Optional[Dict[str, Any]]],
    spec: ConstraintSpec,
    candidate_list: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a recommended set against the constraint spec.

    ``items_meta`` maps item_id -> normalized item (or ``None`` if unknown).
    Returns a structured report with per-family pass flags, the overall pass
    flag, and the item-level violation rate.
    """
    rec_metas = [items_meta.get(i) for i in rec_item_ids]
    per_family: Dict[str, Dict[str, Any]] = {}

    # --- item-level families (incl. cross_source: the history x catalog join) ---
    item_level_family_names = {"preference", "interest", "temporal", "keyword", "cross_source"}
    active_item_level = [f for f in spec.active_families() if f in item_level_family_names]
    violations_by_item: Dict[str, List[str]] = {}
    for item_id, meta in zip(rec_item_ids, rec_metas):
        v = item_level_violations(meta, spec)
        if v:
            violations_by_item[item_id] = v

    for fam in active_item_level:
        offenders = [i for i, v in violations_by_item.items() if fam in v]
        per_family[fam] = {
            "pass": len(offenders) == 0,
            "num_violating_items": len(offenders),
        }

    # --- set-level cross_source: min_new_authors ---
    if spec.min_new_authors is not None:
        # Provenance is stored separately so a minimum-new-author rule does not
        # silently become a hard exclusion.
        read_author_set = set(spec.read_author_ids or spec.exclude_read_authors)
        new_author_count = 0
        for meta in rec_metas:
            if meta:
                item_authors = set(meta.get("authors", []) or [])
                if not (item_authors & read_author_set):
                    new_author_count += 1
        na_ok = new_author_count >= spec.min_new_authors
        cs_entry = per_family.get("cross_source")
        if cs_entry is not None:
            cs_entry["pass"] = cs_entry["pass"] and na_ok
            cs_entry.setdefault("detail", {})["min_new_authors"] = {
                "required": spec.min_new_authors,
                "actual": new_author_count,
                "pass": na_ok,
            }
        else:
            per_family["cross_source"] = {
                "pass": na_ok,
                "num_violating_items": 0,
                "detail": {"min_new_authors": {
                    "required": spec.min_new_authors,
                    "actual": new_author_count,
                    "pass": na_ok,
                }},
            }

    # --- set-level: count family ---
    if (
        spec.target_size is not None
        or spec.max_per_author is not None
        or spec.genre_composition
        or candidate_list is not None
    ):
        detail: Dict[str, Any] = {}
        ok = True
        distinct = len(set(rec_item_ids)) == len(rec_item_ids)
        in_pool = (
            True
            if candidate_list is None
            else all(i in set(candidate_list) for i in rec_item_ids)
        )
        detail["prediction_integrity"] = {
            "distinct": distinct,
            "in_candidate_pool": in_pool,
            "pass": distinct and in_pool,
        }
        ok = ok and distinct and in_pool
        if spec.target_size is not None:
            size_ok = len(rec_item_ids) == spec.target_size and distinct and in_pool
            detail["target_size"] = {
                "expected": spec.target_size,
                "actual": len(rec_item_ids),
                "distinct": distinct,
                "in_candidate_pool": in_pool,
                "pass": size_ok,
            }
            ok = ok and size_ok
        if spec.max_per_author is not None:
            author_counts: Counter = Counter()
            for meta in rec_metas:
                if meta:
                    for a in meta.get("authors", []) or []:
                        author_counts[a] += 1
            worst = max(author_counts.values()) if author_counts else 0
            author_ok = worst <= spec.max_per_author
            detail["max_per_author"] = {
                "limit": spec.max_per_author,
                "worst": worst,
                "pass": author_ok,
            }
            ok = ok and author_ok
        if spec.genre_composition:
            comp_detail = {}
            comp_ok = True
            for genre, min_n in spec.genre_composition.items():
                cnt = sum(
                    1
                    for meta in rec_metas
                    if meta and _matches_any(meta.get("genres", []) or [], [genre])
                )
                g_ok = cnt >= min_n
                comp_detail[genre] = {"required": min_n, "actual": cnt, "pass": g_ok}
                comp_ok = comp_ok and g_ok
            detail["genre_composition"] = comp_detail
            ok = ok and comp_ok
        per_family["count"] = {"pass": ok, "detail": detail}

    present_metas = [m for m in rec_metas if m]

    def _genre_counts() -> Counter:
        """Count over the canonical primary genre (one per item)."""
        counts: Counter = Counter()
        for meta in present_metas:
            pg = primary_genre(meta)
            if pg is not None:
                counts[pg] += 1
        return counts

    def _count_items_hitting(genres: List[str]) -> int:
        """Number of items whose primary genre is in ``genres``."""
        target = {normalize_tag(g) for g in genres}
        return sum(
            1
            for meta in present_metas
            if primary_genre(meta) is not None
            and normalize_tag(primary_genre(meta)) in target
        )

    # --- set-level: diversity (per-genre cap + coverage) ---
    if spec.max_per_genre is not None or spec.min_distinct_genres is not None:
        detail = {}
        ok = True
        gcounts = _genre_counts()
        if spec.max_per_genre is not None:
            worst = max(gcounts.values()) if gcounts else 0
            cap_ok = worst <= spec.max_per_genre
            detail["max_per_genre"] = {"limit": spec.max_per_genre, "worst": worst, "pass": cap_ok}
            ok = ok and cap_ok
        if spec.min_distinct_genres is not None:
            distinct = len(gcounts)
            cov_ok = distinct >= spec.min_distinct_genres
            detail["min_distinct_genres"] = {
                "required": spec.min_distinct_genres,
                "actual": distinct,
                "pass": cov_ok,
            }
            ok = ok and cov_ok
        per_family["diversity"] = {"pass": ok, "detail": detail}

    # --- set-level: novelty (items in history-external genres) ---
    if spec.min_novel_items is not None:
        novel_cnt = _count_items_hitting(spec.novel_genres)
        n_ok = novel_cnt >= spec.min_novel_items
        per_family["novelty"] = {
            "pass": n_ok,
            "detail": {"required": spec.min_novel_items, "actual": novel_cnt},
        }

    # --- set-level: explore_exploit (novel fraction ~ alpha) ---
    if spec.explore_fraction is not None:
        size = len(rec_item_ids)
        target = round(spec.explore_fraction * size)
        novel_cnt = _count_items_hitting(spec.novel_genres)
        e_ok = abs(novel_cnt - target) <= 1  # +/-1 tolerance
        per_family["explore_exploit"] = {
            "pass": e_ok,
            "detail": {"target": target, "actual": novel_cnt, "alpha": spec.explore_fraction},
        }

    # --- set-level: reawaken (items in dormant early-liked genres) ---
    if spec.min_forgotten_items is not None:
        forgotten_cnt = _count_items_hitting(spec.forgotten_genres)
        f_ok = forgotten_cnt >= spec.min_forgotten_items
        per_family["reawaken"] = {
            "pass": f_ok,
            "detail": {"required": spec.min_forgotten_items, "actual": forgotten_cnt},
        }

    # --- set-level: long_tail (low-popularity items) ---
    if spec.min_long_tail_items is not None:
        thr = spec.pop_threshold if spec.pop_threshold is not None else 0
        lt_cnt = sum(
            1 for meta in present_metas if (meta.get("ratings_count", 0) or 0) <= thr
        )
        lt_ok = lt_cnt >= spec.min_long_tail_items
        per_family["long_tail"] = {
            "pass": lt_ok,
            "detail": {"required": spec.min_long_tail_items, "threshold": thr, "actual": lt_cnt},
        }

    # --- set-level: budget (total audience size inside a window) ---
    if spec.min_total_ratings is not None or spec.max_total_ratings is not None:
        total = sum((meta.get("ratings_count", 0) or 0) for meta in present_metas)
        lo_ok = spec.min_total_ratings is None or total >= spec.min_total_ratings
        hi_ok = spec.max_total_ratings is None or total <= spec.max_total_ratings
        per_family["budget"] = {
            "pass": lo_ok and hi_ok,
            "detail": {
                "min": spec.min_total_ratings,
                "max": spec.max_total_ratings,
                "actual": total,
            },
        }

    overall_pass = all(v.get("pass", False) for v in per_family.values())
    num_violating = len(violations_by_item)
    violation_rate = num_violating / len(rec_item_ids) if rec_item_ids else 1.0

    return {
        "per_family": per_family,
        "overall_pass": overall_pass,
        "item_violation_rate": violation_rate,
        "violations_by_item": violations_by_item,
        "active_families": spec.active_families(),
    }
