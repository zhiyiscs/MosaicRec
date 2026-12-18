"""Agent tool suite for MosaicRec.

The agent only interacts with the user once (the NL query), but must call
these tools across multiple internal steps to retrieve history, search/filter
the candidate pool, and self-check before emitting the final set.

Tools are backed by the AgentRecBench interaction tool (LMDB cache or the
in-memory tool) for item/user/review lookups. Catalog "search" is scoped to
the task's candidate pool, which is the agent's working retrieval set.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from .constraints import evaluate_set, item_satisfies
from .itemmeta import normalize_item, parse_goodreads_date, parse_review_date, review_date_string
from .schema import ConstraintSpec


class MosaicRecTools:
    def __init__(self, interaction_tool: Any, item_store: Any = None):
        """Back the tools with a frozen store, an upstream corpus, or both.

        ``item_store`` is a :class:`~mosaicrec.itemstore.FrozenItemStore` that
        ships with a split and makes it runnable without the upstream corpus.
        When present it serves every metadata lookup. ``interaction_tool`` must
        expose get_item / get_user / get_reviews and may be ``None`` once a
        store is supplied.
        """
        if interaction_tool is None and item_store is None:
            raise ValueError(
                "MosaicRecTools needs an interaction tool or a frozen item store"
            )
        self.interaction = interaction_tool
        self.item_store = item_store
        self._meta_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self.candidate_pool: List[str] = []
        # The benchmark history is a task-specific frozen prefix H_u.  Never
        # expose the backing store's full user stream: it also contains the
        # held-out future used for behavioral-alignment evaluation.
        self._history_user_id: Optional[str] = None
        self._history_item_ids: Optional[set[str]] = None
        self._history_interactions: Optional[List[Dict[str, Any]]] = None
        # lightweight call accounting for agentic process metrics
        self.call_counts: Dict[str, int] = {}
        # Ordered trajectory of tool calls for MosaicRec diagnostics
        # (Evidence Coverage, failure-stage decomposition). Each entry:
        # ``{"tool", "args_summary", "result_summary"}``.
        self.trajectory: List[Dict[str, Any]] = []
        # Facts the agent has actually acquired, keyed for Evidence Coverage:
        #   ``history``       -> True once get_user_history was called
        #   ``item_meta``     -> set of item ids whose metadata was retrieved
        #   ``searched``      -> True once search_items was called
        self.acquired: Dict[str, Any] = {"history": False, "item_meta": set(), "searched": False}

    # -- task binding ---------------------------------------------------
    def bind_candidate_pool(self, candidate_list: List[str]) -> None:
        self.candidate_pool = list(candidate_list)

    def bind_task_context(
        self,
        task: Dict[str, Any],
        constraints: Dict[str, Any],
        groundtruth: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Bind all server-side data views for one benchmark task."""
        self.bind_candidate_pool(list(task["candidate_list"]))
        snapshot = list((groundtruth or {}).get("history_interactions") or [])
        past_ids = [str(item_id) for item_id in constraints.get("exclude_read_items", [])]
        if snapshot:
            snapshot_ids = {
                str(entry.get("item_id"))
                for entry in snapshot
                if entry.get("item_id") is not None
            }
            future_ids = {
                str(item_id)
                for item_id in (groundtruth or {}).get("future_items", [])
            }
            leaked = snapshot_ids & future_ids
            if leaked:
                raise ValueError(
                    f"frozen history overlaps held-out future: {sorted(leaked)[:5]}"
                )
            if set(past_ids) != snapshot_ids:
                raise ValueError(
                    "frozen history item ids do not match exclude_read_items"
                )
            self.bind_user_history(
                user_id=str(task["user_id"]),
                interactions=snapshot,
            )
        else:
            self.bind_user_history(
                user_id=str(task["user_id"]),
                item_ids=past_ids,
            )

    def bind_user_history(
        self,
        user_id: str,
        item_ids: Optional[List[str]] = None,
        interactions: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Bind the tool to one task's frozen past-history snapshot.

        New datasets persist ``interactions`` exactly.  Existing datasets can
        be replayed safely from the hidden past-item allowlist: the earliest
        dated review for each allowed item is used, so future interactions can
        never become tool-visible.
        """
        if interactions is None and item_ids is None:
            raise ValueError("frozen history interactions or item_ids are required")
        self._history_user_id = str(user_id)
        self._history_item_ids = (
            {str(item_id) for item_id in item_ids or []}
            if interactions is None
            else None
        )
        self._history_interactions = (
            [dict(entry) for entry in interactions]
            if interactions is not None
            else None
        )

    def reset_trace(self) -> None:
        """Clear per-task accounting so a fresh task starts clean."""
        self.call_counts = {}
        self.trajectory = []
        self.acquired = {"history": False, "item_meta": set(), "searched": False}
        self._history_user_id = None
        self._history_item_ids = None
        self._history_interactions = None

    def evidence_snapshot(self) -> Dict[str, Any]:
        """Return a JSON-serializable copy of the acquired-evidence state."""
        return {
            "history": self.acquired["history"],
            "item_meta": sorted(self.acquired["item_meta"]),
            "searched": self.acquired["searched"],
        }

    # -- internal helpers ----------------------------------------------
    def _count(self, name: str) -> None:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1

    def _trace(self, name: str, args_summary: str, result_summary: str) -> None:
        self.trajectory.append(
            {"tool": name, "args": args_summary, "result": result_summary}
        )

    def _meta(self, item_id: str) -> Optional[Dict[str, Any]]:
        if item_id not in self._meta_cache:
            if self.item_store is not None:
                # Already normalized at freeze time, so the split's scores do
                # not move if normalization later changes.
                self._meta_cache[item_id] = self.item_store.get(item_id)
            else:
                raw = self.interaction.get_item(item_id=item_id)
                self._meta_cache[item_id] = normalize_item(raw)
        return self._meta_cache[item_id]

    def items_meta_map(self, item_ids: List[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        return {i: self._meta(i) for i in item_ids}

    # -- tool: user history --------------------------------------------
    def get_user_history(
        self,
        user_id: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        max_items: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return the user's interaction history as a list of dicts.

        Each entry: ``{item_id, stars, date}`` where ``date`` is the parseable
        Goodreads ``date_added`` (kept as the original string). ``start``/``end``
        are ISO date strings (``YYYY-MM-DD``) used to window the history.
        """
        self._count("get_user_history")
        self.acquired["history"] = True
        if self._history_user_id is None:
            raise RuntimeError(
                "user history is not bound to a task; refusing to expose the "
                "backing store's full interaction stream"
            )
        if str(user_id) != self._history_user_id:
            raise ValueError(
                f"history bound for user {self._history_user_id}, not {user_id}"
            )
        if self._history_interactions is not None:
            reviews = [dict(entry) for entry in self._history_interactions]
        elif self.interaction is None:
            raise RuntimeError(
                f"task for user {user_id} stores no history snapshot, so it "
                "needs the upstream corpus to reconstruct one. Splits frozen "
                "with a history_interactions field do not."
            )
        else:
            allowed = self._history_item_ids or set()
            all_reviews = self.interaction.get_reviews(user_id=user_id) or []
            # Reconstruct legacy snapshots from the exact build-time past-item
            # allowlist.  Keep only the earliest dated interaction per item to
            # avoid admitting a future re-read of an item seen in the past.
            eligible = [
                r
                for r in all_reviews
                if str(r.get("item_id")) in allowed
            ]
            eligible.sort(key=lambda r: parse_review_date(r) or _min_dt())
            reviews = []
            seen = set()
            for review in eligible:
                item_id = str(review.get("item_id"))
                if item_id in seen:
                    continue
                seen.add(item_id)
                reviews.append(review)
        from datetime import datetime, timezone

        def _iso(d: Optional[str]):
            return datetime.fromisoformat(d).replace(tzinfo=timezone.utc) if d else None

        start_dt = _iso(start)
        end_dt = _iso(end)
        out: List[Dict[str, Any]] = []
        for r in reviews:
            raw_date = review_date_string(r)
            dt = parse_review_date(r)
            if start_dt and dt and dt < start_dt:
                continue
            if end_dt and dt and dt > end_dt:
                continue
            out.append(
                {
                    "item_id": r.get("item_id"),
                    "stars": r.get("stars"),
                    "date": raw_date,
                    "_dt": dt,
                }
            )
        out.sort(key=lambda x: x.get("_dt") or _min_dt())
        for e in out:
            e.pop("_dt", None)
        if max_items is not None:
            out = out[:max_items]
        self._trace("get_user_history", f"user={user_id}", f"{len(out)} interactions")
        return out

    # -- tool: item metadata -------------------------------------------
    def get_item_metadata(self, item_ids: List[str]) -> List[Dict[str, Any]]:
        """Return full metadata (internal deterministic pipelines only)."""
        self._count("get_item_metadata")
        result = []
        for i in item_ids:
            meta = self._meta(i)
            if meta is not None:
                self.acquired["item_meta"].add(i)
                result.append(meta)
        self._trace("get_item_metadata", f"{len(item_ids)} ids", f"{len(result)} found")
        return result

    def get_item_metadata_page(
        self,
        item_ids: List[str],
        offset: int = 0,
        limit: int = 10,
        max_limit: int = 10,
    ) -> Dict[str, Any]:
        """Return a bounded compact page for LLM tool calls.

        The prior tool accepted the whole 60-item pool and silently truncated a
        40K+ JSON response to 6K characters. Pagination makes evidence access
        explicit and measurable instead of pretending the model saw all items.

        ``max_limit`` is controlled by the tier configuration (10 for all
        paginated tiers).
        """
        self._count("get_item_metadata")
        offset = max(0, int(offset or 0))
        limit = min(max_limit, max(1, int(limit or max_limit)))
        requested = list(item_ids)
        page_ids = requested[offset : offset + limit]
        items: List[Dict[str, Any]] = []
        for item_id in page_ids:
            meta = self._meta(item_id)
            if meta is None:
                continue
            self.acquired["item_meta"].add(item_id)
            items.append(
                {
                    "item_id": meta.get("item_id"),
                    "title": (meta.get("title") or "")[:160],
                    "authors": list(meta.get("authors", []) or [])[:5],
                    "year": meta.get("year"),
                    "primary_genre": meta.get("primary_genre"),
                    "genres": list(meta.get("genres", []) or [])[:8],
                    "shelves": list(meta.get("shelves", []) or [])[:8],
                    "ratings_count": meta.get("ratings_count", 0),
                }
            )
        next_offset = offset + len(page_ids)
        result = {
            "items": items,
            "offset": offset,
            "limit": limit,
            "total_requested": len(requested),
            "has_more": next_offset < len(requested),
            "next_offset": next_offset if next_offset < len(requested) else None,
        }
        self._trace(
            "get_item_metadata",
            f"page offset={offset} limit={limit} total={len(requested)}",
            f"{len(items)} found has_more={result['has_more']}",
        )
        return result

    # -- tool: search within candidate pool ----------------------------
    def search_items(
        self,
        keyword: Optional[str] = None,
        shelves: Optional[List[str]] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[str]:
        """Search the bound candidate pool by keyword / shelves / year window.

        Results are ranked by ``ratings_count`` (popularity) descending.
        """
        self._count("search_items")
        kw = keyword.lower() if keyword else None
        shelf_set = set(s.lower() for s in shelves) if shelves else None
        scored: List[tuple] = []
        for item_id in self.candidate_pool:
            meta = self._meta(item_id)
            if meta is None:
                continue
            title = (meta.get("title") or "").lower()
            item_shelves = set(meta.get("shelves", []) or [])
            year = meta.get("year")
            if kw and kw not in title and not any(kw in s for s in item_shelves):
                continue
            if shelf_set and not (shelf_set & item_shelves):
                continue
            if min_year is not None and (year is None or year < min_year):
                continue
            if max_year is not None and (year is None or year > max_year):
                continue
            scored.append((meta.get("ratings_count", 0), item_id))
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [i for _, i in scored]
        self.acquired["searched"] = True
        out = ranked[:top_k] if top_k is not None else ranked
        self._trace(
            "search_items",
            f"kw={keyword} shelves={shelves} yr=[{min_year},{max_year}]",
            f"{len(out)} hits",
        )
        return out

    # -- tool: filter by constraints -----------------------------------
    def filter_by_constraints(
        self, item_ids: List[str], constraints: Dict[str, Any]
    ) -> List[str]:
        """Keep only items satisfying every item-level constraint."""
        self._count("filter_by_constraints")
        spec = ConstraintSpec.from_dict(constraints)
        kept = [i for i in item_ids if item_satisfies(self._meta(i), spec)]
        self._trace(
            "filter_by_constraints", f"{len(item_ids)} in", f"{len(kept)} kept"
        )
        return kept

    # -- tool: self-check ----------------------------------------------
    def check_constraints(
        self, item_ids: List[str], constraints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return the full constraint-satisfaction report for a candidate set."""
        self._count("check_constraints")
        spec = ConstraintSpec.from_dict(constraints)
        report = evaluate_set(item_ids, self.items_meta_map(item_ids), spec)
        self._trace(
            "check_constraints",
            f"{len(item_ids)} items",
            f"overall_pass={report['overall_pass']}",
        )
        return report

    # -- tool: check with repair suggestions (Tier 2+) -----------------
    def check_constraints_with_repair(
        self, item_ids: List[str], constraints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check constraints and suggest item swaps to fix violations."""
        self._count("check_constraints")
        spec = ConstraintSpec.from_dict(constraints)
        report = evaluate_set(item_ids, self.items_meta_map(item_ids), spec)
        self._trace(
            "check_constraints",
            f"{len(item_ids)} items (with repair)",
            f"overall_pass={report['overall_pass']}",
        )
        if report["overall_pass"]:
            return report
        violating = list(report.get("violations_by_item", {}).keys())
        current_set = set(item_ids)
        pool_remaining = [c for c in self.candidate_pool if c not in current_set]
        valid_replacements = [
            c for c in pool_remaining if item_satisfies(self._meta(c), spec)
        ]
        suggestions = []
        for vid in violating[:3]:
            candidates = valid_replacements[:5]
            suggestions.append({
                "remove": vid,
                "violations": report["violations_by_item"][vid],
                "candidate_replacements": [
                    {
                        "item_id": c,
                        "primary_genre": (self._meta(c) or {}).get("primary_genre"),
                        "year": (self._meta(c) or {}).get("year"),
                    }
                    for c in candidates
                ],
            })
        report["repair_suggestions"] = suggestions
        return report

    # -- tool: candidate pool summary (Tier 2+) ------------------------
    def get_candidate_pool_summary(self) -> Dict[str, Any]:
        """Return aggregate statistics over the full candidate pool."""
        self._count("get_candidate_pool_summary")
        genre_counts: Counter = Counter()
        author_counts: Counter = Counter()
        years: List[int] = []
        shelf_counts: Counter = Counter()
        for item_id in self.candidate_pool:
            meta = self._meta(item_id)
            if meta is None:
                continue
            pg = meta.get("primary_genre") or (meta.get("genres") or [None])[0]
            if pg:
                genre_counts[pg] += 1
            for a in (meta.get("authors") or []):
                author_counts[a] += 1
            if meta.get("year"):
                years.append(meta["year"])
            for s in (meta.get("shelves") or [])[:5]:
                shelf_counts[s] += 1
        sorted_years = sorted(years) if years else []
        result = {
            "pool_size": len(self.candidate_pool),
            "genre_distribution": dict(genre_counts.most_common()),
            "top_authors": dict(author_counts.most_common(15)),
            "top_shelves": dict(shelf_counts.most_common(15)),
            "year_range": {
                "min": sorted_years[0],
                "max": sorted_years[-1],
                "median": sorted_years[len(sorted_years) // 2],
            } if sorted_years else None,
            "num_distinct_genres": len(genre_counts),
            "num_distinct_authors": len(author_counts),
        }
        self._trace(
            "get_candidate_pool_summary",
            f"pool={len(self.candidate_pool)}",
            f"genres={len(genre_counts)} authors={len(author_counts)}",
        )
        return result

    # -- tool: rich search (Tier 2+) -----------------------------------
    def search_items_rich(
        self,
        keyword: Optional[str] = None,
        shelves: Optional[List[str]] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Search the candidate pool and return compact metadata inline."""
        self._count("search_items")
        kw = keyword.lower() if keyword else None
        shelf_set = set(s.lower() for s in shelves) if shelves else None
        scored: List[tuple] = []
        for item_id in self.candidate_pool:
            meta = self._meta(item_id)
            if meta is None:
                continue
            title = (meta.get("title") or "").lower()
            item_shelves = set(meta.get("shelves", []) or [])
            year = meta.get("year")
            if kw and kw not in title and not any(kw in s for s in item_shelves):
                continue
            if shelf_set and not (shelf_set & item_shelves):
                continue
            if min_year is not None and (year is None or year < min_year):
                continue
            if max_year is not None and (year is None or year > max_year):
                continue
            scored.append((meta.get("ratings_count", 0), item_id, meta))
        scored.sort(key=lambda x: x[0], reverse=True)
        self.acquired["searched"] = True
        ranked = scored[:top_k] if top_k is not None else scored
        results = []
        for _, item_id, meta in ranked:
            self.acquired["item_meta"].add(item_id)
            results.append({
                "item_id": item_id,
                "title": (meta.get("title") or "")[:120],
                "year": meta.get("year"),
                "primary_genre": meta.get("primary_genre"),
                "genres": list(meta.get("genres", []) or [])[:5],
                "authors": list(meta.get("authors", []) or [])[:3],
                "ratings_count": meta.get("ratings_count", 0),
            })
        self._trace(
            "search_items",
            f"kw={keyword} shelves={shelves} yr=[{min_year},{max_year}]",
            f"{len(results)} hits (rich)",
        )
        return {"items": results, "total_matches": len(scored)}

    # -- tool: full candidate metadata (Tier 3) ------------------------
    def get_all_candidate_metadata(self) -> Dict[str, Any]:
        """Return complete metadata for every item in the candidate pool."""
        self._count("get_all_candidate_metadata")
        items: List[Dict[str, Any]] = []
        for item_id in self.candidate_pool:
            meta = self._meta(item_id)
            if meta is None:
                continue
            self.acquired["item_meta"].add(item_id)
            items.append({
                "item_id": meta.get("item_id"),
                "title": (meta.get("title") or "")[:160],
                "authors": list(meta.get("authors", []) or [])[:5],
                "year": meta.get("year"),
                "primary_genre": meta.get("primary_genre"),
                "genres": list(meta.get("genres", []) or [])[:8],
                "shelves": list(meta.get("shelves", []) or [])[:8],
                "ratings_count": meta.get("ratings_count", 0),
            })
        self._trace(
            "get_all_candidate_metadata",
            f"pool={len(self.candidate_pool)}",
            f"{len(items)} items returned",
        )
        return {"items": items, "pool_size": len(self.candidate_pool)}


def _min_dt():
    from datetime import datetime, timezone

    return datetime.min.replace(tzinfo=timezone.utc)
