"""Deterministic rule-based NL -> ConstraintSpec parser.

This is the non-LLM parser used by the "rule-parser + solver" pipeline baseline.
It recovers the machine-checkable constraints from the surface text with regexes
matched to the phrasing bank, and resolves history-dependent / cross-source
fields (already-read items and authors, history-external "novel" genres, dormant
"forgotten" genres, long-tail popularity threshold) by calling the tool suite.

It is intentionally imperfect: fuzzy phrasings ("keep it varied", "spread it
around") cannot always be recovered to an exact value, so the pipeline exhibits
realistic parser-error propagation -- exactly the effect the paper measures when
comparing agents to structured pipelines.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional

from .domains import DEFAULT_DOMAIN, Domain, get_domain
from .schema import ConstraintSpec

REFERENCE_YEAR = 2025  # must match query_gen.REFERENCE_YEAR


def _split_list(text: str) -> List[str]:
    """Split a comma-joined tag list rendered into the query back into slugs."""
    return [part.strip() for part in text.split(",") if part.strip()]


# A few clauses in the phrasing bank are idiomatic rather than a noun swap: a
# reader "re-reads" a book while a shopper makes a "repeat purchase". Those are
# listed per domain; everything else is assembled from the domain nouns.
_IDIOMS: Dict[str, Dict[str, Any]] = {
    "goodreads": {
        "consumed_extra": ("re-read", "finished before"),
        "inferred_preference": (
            "reads most often",
            "most-read genre from their history",
            "favorite genre",
        ),
        "reawaken_early": r"genres the reader liked early",
    },
    "amazon": {
        "consumed_extra": ("repeat purchases", "bought before"),
        "inferred_preference": (
            "buys from most often",
            "most-purchased category from their history",
            "favorite category",
        ),
        "reawaken_early": r"categories the shopper bought early",
    },
}


class RuleParser:
    def __init__(self, use_history: bool = True, domain: str = DEFAULT_DOMAIN.name):
        # When False, the parser cannot resolve history-dependent / cross-source
        # predicates (already-read items/authors, most-read genre, novel /
        # forgotten genres) -- the drop-history ablation.
        self.use_history = use_history
        # The regexes below track the phrasing bank, which is written in the
        # domain's own nouns: a product request says "brand" where a book
        # request says "author". Nothing else about the parse differs, so the
        # patterns are assembled from the domain vocabulary rather than
        # duplicated per domain.
        self.domain: Domain = get_domain(domain) if isinstance(domain, str) else domain

    # -- domain nouns as they appear in the phrasing bank -----------------
    @property
    def _entity(self) -> str:
        return self.domain.entity

    @property
    def _creator(self) -> str:
        return self.domain.creator

    @property
    def _consumer(self) -> str:
        return self.domain.consumer

    @property
    def _genre(self) -> str:
        """The word the bank uses for a catalog tag: "genre" or "category"."""
        return "genre" if self.domain.name == "goodreads" else "category"

    @property
    def _genres(self) -> str:
        return "genres" if self.domain.name == "goodreads" else "categories"

    @property
    def _consumed(self) -> str:
        """Past participle of the consumption verb: "read" or "bought"."""
        return self.domain.consumed

    def parse(self, query: str, user_id: str, tools: Any) -> ConstraintSpec:
        spec = ConstraintSpec()
        q = query
        ql = query.lower()
        ent, cre, con = self._entity, self._creator, self._consumer
        gen, gens, done = self._genre, self._genres, self._consumed

        idioms = _IDIOMS[self.domain.name]
        cres = self.domain.creators

        # -- count: exact size --
        m = re.search(rf"exactly (\d+) {ent}", ql)
        if m:
            spec.target_size = int(m.group(1))

        # -- per-creator cap --
        m = re.search(
            rf"(?:at most|no more than) (\d+) {ent}\(?s?\)? "
            rf"(?:per {cre}|from any single {cre})",
            ql,
        )
        if m:
            spec.max_per_author = int(m.group(1))
        elif (
            f"same {cre}" in ql
            or f"{cre} should appear twice" in ql
            or f"{cres} varied" in ql
        ):
            spec.max_per_author = 1

        # -- publication year (exact or relative) --
        m = re.search(r"(?:in or after|no earlier than) (\d{4})", ql)
        if m:
            spec.min_publication_year = int(m.group(1))
        else:
            m = re.search(r"last (\d+) years", ql)
            if m:
                spec.min_publication_year = REFERENCE_YEAR - int(m.group(1))

        # -- already consumed (temporal) --
        if self.use_history and (
            f"already {done}" in ql
            or f"already in the {con}" in ql
            or any(t in ql for t in idioms["consumed_extra"])
        ):
            hist = tools.get_user_history(user_id=user_id)
            spec.exclude_read_items = sorted({h["item_id"] for h in hist if h.get("item_id")})

        # -- preference include: stated genre or inferred most-consumed --
        gm = re.search(rf"recommend (?:more )?(?:exactly \d+ )?([a-z][\w-]*) (?:{ent}s|reads)", ql)
        gm2 = re.search(rf"mood for ([a-z][\w-]*) {ent}s", ql)
        gm3 = re.search(r"put together ([a-z][\w-]*) reads", ql)
        gm4 = re.search(
            rf"(?:catalog {gen} tag|{ent}s tagged) ([a-z][\w-]*)", ql
        )
        # Matched against the preference templates only. A looser test on
        # "most-read genre" also fires on the genre-exploration clause ("the
        # reader's 3 most-read genres"), which would overwrite an explicitly
        # named genre with the history's top genre.
        if self.use_history and any(t in ql for t in idioms["inferred_preference"]):
            spec.include_genres = [self._top_history_genre(user_id, tools)] if self._top_history_genre(user_id, tools) else []
        elif gm:
            spec.include_genres = [gm.group(1)]
        elif gm2:
            spec.include_genres = [gm2.group(1)]
        elif gm3:
            spec.include_genres = [gm3.group(1)]
        elif gm4:
            spec.include_genres = [gm4.group(1)]

        # -- preference exclude --
        m = re.search(
            rf"(?:avoid anything in the|no|skip) ([\w, -]+?) (?:category|{ent}s|titles|items)",
            ql,
        )
        if m and cre not in m.group(1):
            ex = [g.strip() for g in m.group(1).split(",") if g.strip()]
            # avoid capturing generic words
            spec.exclude_genres = [g for g in ex if len(g) >= 3][:3]

        # -- interest shelf / keyword (quoted) --
        shelf = re.search(r"(?:shelve as|tagged|catalog tag) '([^']+)'", q)
        if shelf:
            spec.include_shelves = [shelf.group(1)]
        kw = re.search(
            r"(?:related to|theme|literal text|title-or-tag substring match for) '([^']+)'",
            q,
        )
        if kw:
            spec.keyword = kw.group(1)

        # -- cross_source: exclude previously used creators --
        if self.use_history and (
            (f"already {done}" in ql and cre in ql)
            or f"repeat {cre}" in ql
            or f"exclude every {cre}" in ql
        ):
            spec.exclude_read_authors = self._read_authors(user_id, tools)

        # -- cross_source: min_new_authors --
        m_new = re.search(
            rf"(?:at least|ensure(?: at least)?) (\d+) (?:or more )?(?:picks|{ent}s?) "
            rf"(?:must be by |(?:should be |come )?from |use )(?:completely )?new {cres}",
            ql,
        )
        if not m_new:
            m_new = re.search(
                rf"(\d+) (?:or more )?(?:picks|{ent}s?) from {cres}.*(?:never|haven't) {done}", ql
            )
        if not m_new:
            m_new = re.search(
                rf"at least (\d+) {ent}s must be (?:by|from) {cres} "
                rf"absent from the {con}'s history",
                ql,
            )
        if m_new and self.use_history:
            spec.min_new_authors = int(m_new.group(1))
            spec.read_author_ids = self._read_authors(user_id, tools)

        # -- cross_source: exclude_history_genres (genre exploration) --
        # Stated form enumerates the genres; inferred form states the ranking
        # rule and the cut-off, which is reproduced here against the history.
        recommended_genre = spec.include_genres[0] if spec.include_genres else None
        listed = re.search(
            rf"whose main {gen} is one of ([\w, -]+)\.", ql
        ) or re.search(rf"well-trodden {gens} \(([^)]+)\)", ql)
        n_genres = re.search(
            rf"main {gen} falls in the top (\d+)", ql
        ) or re.search(rf"the (\d+) main {gens} this {con}", ql)
        if listed:
            spec.exclude_history_genres = _split_list(listed.group(1))
        elif n_genres and self.use_history:
            spec.exclude_history_genres = self._history_top_genres(
                user_id, tools, int(n_genres.group(1)), exclude=recommended_genre
            )

        # -- cross_source: require_history_shelves (shelf affinity) --
        listed_shelves = re.search(
            r"tagged with at least one of: ([\w, -]+?) \(", ql
        ) or re.search(r"look for items tagged ([\w, -]+)\.", ql)
        n_shelves = re.search(
            r"carries at least one of the top (\d+)", ql
        ) or re.search(rf"{con}'s (\d+) most-used", ql)
        if listed_shelves:
            spec.require_history_shelves = _split_list(listed_shelves.group(1))
        elif n_shelves and self.use_history:
            spec.require_history_shelves = self._history_top_shelves(
                user_id, tools, int(n_shelves.group(1)), exclude=recommended_genre
            )

        # -- diversity: per-genre cap + coverage --
        m = re.search(
            rf"at most (\d+) {ent}s? from any single (?:canonical main )?{gen}",
            ql,
        )
        if m:
            spec.max_per_genre = int(m.group(1))
        elif f"{gen} occupy more than" in ql:
            m2 = re.search(r"more than (\d+) places", ql)
            if m2:
                spec.max_per_genre = int(m2.group(1))
        elif "spread it around" in ql or f"clustering in one {gen}" in ql or "same kind" in ql:
            spec.max_per_genre = 2  # fuzzy: best-effort guess (parser error source)
        m = re.search(
            rf"(?:at least|no fewer than) (\d+) (?:distinct|different) "
            rf"(?:canonical main )?{gens}",
            ql,
        )
        if m:
            spec.min_distinct_genres = int(m.group(1))

        # -- novelty / explore --
        m = re.search(
            rf"(?:at least|work in) (\d+) (?:or more )?{ent}\(?s?\)? "
            rf"from {gens} the {con} (?:has )?never {done}",
            ql,
        )
        novel_needed = None
        if m:
            novel_needed = int(m.group(1))
        elif (
            f"break the {con} out" in ql
            or "new directions" in ql
            or f"{gens} this {con} hasn't explored" in ql
            or f"{gens} the {con} hasn't explored" in ql
        ):
            novel_needed = 1
        em = re.search(rf"(\d+)% (?:of the set should be exploratory|new-{gen} exploration)", ql)
        if self.use_history and (novel_needed is not None or em):
            novel_genres = self._novel_genres(user_id, tools)
            spec.novel_genres = novel_genres
            if em:
                spec.explore_fraction = int(em.group(1)) / 100.0
            if novel_needed is not None:
                spec.min_novel_items = novel_needed

        # -- reawaken --
        m = re.search(
            rf"(?:at least|bring back) (\d+) (?:or more )?{ent}\(?s?\)? "
            rf"from (?:the {con}'s )?(?:{idioms['reawaken_early']}|older)",
            ql,
        )
        forgotten_needed = None
        if m:
            forgotten_needed = int(m.group(1))
        elif "revive some interests" in ql or "reawaken" in ql or "dormant" in ql or "drifted away" in ql:
            forgotten_needed = 1
        if self.use_history and forgotten_needed is not None:
            spec.forgotten_genres = self._forgotten_genres(user_id, tools)
            spec.min_forgotten_items = forgotten_needed

        # -- long tail --
        m = re.search(r"(?:at least|make room for) (\d+) (?:or more )?(?:lesser-known|under-the-radar)", ql)
        if m:
            spec.min_long_tail_items = int(m.group(1))
            thr = re.search(r"(?:no more than|with) ([\d,]+) ratings", ql)
            spec.pop_threshold = (
                int(thr.group(1).replace(",", ""))
                if thr
                else self._pop_threshold(tools)
            )

        return spec

    # -- history / catalog helpers (the cross-source joins) ------------
    def _history_metas(self, user_id: str, tools: Any) -> List[Dict[str, Any]]:
        hist = tools.get_user_history(user_id=user_id)
        ids = [h["item_id"] for h in hist if h.get("item_id")]
        return tools.get_item_metadata(ids) if ids else []

    def _top_history_genre(self, user_id: str, tools: Any) -> Optional[str]:
        freq: Counter = Counter()
        for m in self._history_metas(user_id, tools):
            for g in m.get("genres", []) or []:
                freq[g] += 1
        ranked = freq.most_common(2)
        if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
            return None
        return ranked[0][0]

    def _read_authors(self, user_id: str, tools: Any) -> List[str]:
        authors = set()
        for m in self._history_metas(user_id, tools):
            authors.update(m.get("authors", []) or [])
        return sorted(authors)

    def _history_genres(self, user_id: str, tools: Any) -> set:
        genres = set()
        for m in self._history_metas(user_id, tools):
            genres.update(m.get("genres", []) or [])
        return genres

    def _history_top_genres(
        self, user_id: str, tools: Any, n: int, exclude: Optional[str] = None
    ) -> List[str]:
        """Rank history by each item's main genre, as the query describes."""
        freq: Counter = Counter()
        for m in self._history_metas(user_id, tools):
            pg = m.get("primary_genre") or (m.get("genres") or [None])[0]
            if pg and pg != exclude:
                freq[pg] += 1
        return [g for g, _ in freq.most_common(n)]

    def _history_top_shelves(
        self, user_id: str, tools: Any, n: int, exclude: Optional[str] = None
    ) -> List[str]:
        """Rank topical tags only, as the query says (``genres`` drops status tags)."""
        freq: Counter = Counter()
        for m in self._history_metas(user_id, tools):
            for s in m.get("genres", []) or []:
                if s and s != exclude:
                    freq[s] += 1
        return [s for s, c in freq.most_common(n) if c >= 2]

    def _candidate_genres(self, tools: Any) -> set:
        genres = set()
        for cid in tools.candidate_pool:
            m = tools._meta(cid)
            if m:
                genres.update(m.get("genres", []) or [])
        return genres

    def _novel_genres(self, user_id: str, tools: Any) -> List[str]:
        hist = self._history_genres(user_id, tools)
        return sorted(self._candidate_genres(tools) - hist)

    def _forgotten_genres(self, user_id: str, tools: Any) -> List[str]:
        # early vs late history split; genres present early but absent late.
        metas = self._history_metas(user_id, tools)
        if len(metas) < 4:
            return []
        half = len(metas) // 2
        early, late = metas[:half], metas[half:]
        early_g: Counter = Counter()
        for m in early:
            for g in m.get("genres", []) or []:
                early_g[g] += 1
        late_g = set()
        for m in late:
            late_g.update(m.get("genres", []) or [])
        return [g for g, _ in early_g.most_common() if g not in late_g]

    def _pop_threshold(self, tools: Any) -> int:
        pops = []
        for cid in tools.candidate_pool:
            m = tools._meta(cid)
            if m:
                pops.append(m.get("ratings_count", 0) or 0)
        pops.sort()
        if not pops:
            return 0
        return pops[max(0, int(len(pops) * 0.3) - 1)]
