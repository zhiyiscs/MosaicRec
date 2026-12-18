"""The two history-derived cross-source predicates must be recoverable.

Gold values for ``exclude_history_genres`` and ``require_history_shelves`` are
computed from the reader's history at build time. The query has to state the
rule that produced them precisely enough that a parser reading only the query
and the history arrives at the same list, otherwise a wrong prediction measures
the ambiguity of the task rather than the ability of the agent.
"""

import importlib.util
import random
from pathlib import Path

import pytest

from mosaicrec.domains import DOMAINS
from mosaicrec.query_gen import (
    MODE_INFERRED,
    MODE_STATED_EXACT,
    QueryPlan,
    render_query,
)
from mosaicrec.rule_parser import RuleParser
from mosaicrec.schema import ConstraintSpec

# Every domain ships its own phrasing bank and its own parser vocabulary, and a
# request is only well posed if the two agree. Running the recoverability tests
# across the registry keeps a new domain from being added with a bank the parser
# cannot read back.
ALL_DOMAINS = sorted(DOMAINS)

_BUILD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_mosaicrec.py"
_spec = importlib.util.spec_from_file_location("_build_mosaicrec", _BUILD_PATH)
build_mosaicrec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_mosaicrec)

unambiguous_top_k = build_mosaicrec._unambiguous_top_k


# Main genres: fantasy 8, romance 5, mystery 4, horror 2. Two extra subject
# tags ride along on a prefix of the history so that, once the recommended
# genre is set aside, the topical-tag ranking (series 7, epic 6) and the
# main-genre ranking (romance 5, mystery 4) give different, untied answers.
HISTORY_GENRES = ["fantasy"] * 8 + ["romance"] * 5 + ["mystery"] * 4 + ["horror"] * 2
N_SERIES, N_EPIC = 7, 6


class _StubTools:
    """Minimal stand-in for the tool backend the rule parser calls."""

    candidate_pool: list = []

    def __init__(self, genres):
        self._items = []
        for i, g in enumerate(genres):
            tags = [g]
            if i < N_SERIES:
                tags.append("series")
            if i < N_EPIC:
                tags.append("epic")
            self._items.append(
                {
                    "item_id": f"h{i}",
                    "genres": tags,
                    "primary_genre": g,
                    # Raw shelves also carry shelving status, which the ranking
                    # rule must ignore.
                    "shelves": tags + ["to-read", "currently-reading"],
                    "authors": [f"a{i}"],
                }
            )

    def get_user_history(self, user_id):
        return [{"item_id": m["item_id"]} for m in self._items]

    def get_item_metadata(self, ids):
        by_id = {m["item_id"]: m for m in self._items}
        return [by_id[i] for i in ids if i in by_id]


def _render_all(field, gold, preference_mode, cross_source_mode, domain, seeds=30):
    """Every distinct surface form the phrasing bank can produce for one spec."""
    queries = set()
    for seed in range(seeds):
        spec = ConstraintSpec(include_genres=["fantasy"], **{field: gold})
        queries.add(
            render_query(
                spec,
                "fantasy",
                QueryPlan(
                    modes={
                        "preference": preference_mode,
                        "cross_source": cross_source_mode,
                    }
                ),
                random.Random(seed),
                domain=domain,
            )
        )
    return queries


def test_unambiguous_top_k_backs_off_on_a_tie():
    from collections import Counter

    assert unambiguous_top_k(Counter({"a": 5, "b": 3, "c": 2, "d": 1})) == ["a", "b", "c"]
    # A tie spanning the k=3 boundary still leaves the top 3 well defined only
    # if the tied entries are all inside it.
    assert unambiguous_top_k(Counter({"a": 5, "b": 3, "c": 3, "d": 1})) == ["a", "b", "c"]
    # Tied across the boundary: three different sets of three are equally
    # correct, so it falls back to the unambiguous pair.
    assert unambiguous_top_k(Counter({"a": 5, "b": 4, "c": 3, "d": 3})) == ["a", "b"]
    # All tied but nothing left outside the cut: "the top 3" of exactly three
    # entries is still one set.
    assert unambiguous_top_k(Counter({"a": 3, "b": 3, "c": 3})) == ["a", "b", "c"]
    # Ambiguous at every cut.
    assert unambiguous_top_k(Counter({"a": 3, "b": 3, "c": 3, "d": 3})) == []


def test_unambiguous_top_k_respects_min_count():
    from collections import Counter

    assert unambiguous_top_k(Counter({"a": 4, "b": 1}), min_count=2) == ["a"]


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_history_predicates_round_trip_through_the_query(domain):
    tools = _StubTools(HISTORY_GENRES)
    cases = [
        # Ranked over each history item's main genre, fantasy set aside.
        ("exclude_history_genres", ["romance", "mystery"]),
        # Ranked over topical tags, fantasy and shelving status set aside.
        ("require_history_shelves", ["series", "epic"]),
    ]
    parser = RuleParser(domain=domain)
    checked = 0
    for field, gold in cases:
        for preference_mode in (MODE_STATED_EXACT, MODE_INFERRED):
            for cross_source_mode in (MODE_STATED_EXACT, MODE_INFERRED):
                for query in _render_all(
                    field, gold, preference_mode, cross_source_mode, domain
                ):
                    parsed = parser.parse(query, "u1", tools)
                    assert set(getattr(parsed, field)) == set(gold), (
                        f"[{domain}] {field} not recoverable under "
                        f"preference={preference_mode}, "
                        f"cross_source={cross_source_mode}: {query}"
                    )
                    checked += 1
    assert checked > 100, "phrasing bank coverage collapsed"


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_long_tail_threshold_round_trips(domain):
    """The popularity cut is stated, so it must survive rendering and parsing."""
    tools = _StubTools(HISTORY_GENRES)
    spec = ConstraintSpec(
        include_genres=["fantasy"], min_long_tail_items=2, pop_threshold=1473
    )
    parser = RuleParser(domain=domain)
    forms = set()
    for seed in range(20):
        query = render_query(
            spec,
            "fantasy",
            QueryPlan(
                modes={"preference": MODE_STATED_EXACT, "long_tail": MODE_STATED_EXACT}
            ),
            random.Random(seed),
            domain=domain,
        )
        forms.add(next(c for c in query.split(". ") if "rating" in c))
        parsed = parser.parse(query, "u1", tools)
        assert parsed.min_long_tail_items == 2
        assert parsed.pop_threshold == 1473
    assert len(forms) == 2, "both long-tail phrasings should be reachable"


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_named_genre_survives_the_genre_exploration_clause(domain):
    """The exploration clause mentions most-read genres; it is not the request."""
    tools = _StubTools(HISTORY_GENRES)
    spec = ConstraintSpec(
        include_genres=["horror"], exclude_history_genres=["romance", "mystery"]
    )
    parser = RuleParser(domain=domain)
    for seed in range(20):
        query = render_query(
            spec,
            "horror",
            QueryPlan(
                modes={"preference": MODE_STATED_EXACT, "cross_source": MODE_INFERRED}
            ),
            random.Random(seed),
            domain=domain,
        )
        assert parser.parse(query, "u1", tools).include_genres == ["horror"]


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_stated_predicates_round_trip_through_the_query(domain):
    """The values a request states outright must come back exactly.

    These are the predicates an agent has no way to guess, so a bank whose
    wording the parser cannot read would silently turn a grounding task into an
    unanswerable one.
    """
    tools = _StubTools(HISTORY_GENRES)
    spec = ConstraintSpec(
        include_genres=["fantasy"],
        target_size=5,
        max_per_author=1,
        max_per_genre=2,
        min_distinct_genres=3,
        keyword="dragon",
    )
    parser = RuleParser(domain=domain)
    for seed in range(30):
        query = render_query(
            spec,
            "fantasy",
            QueryPlan(
                modes={
                    "preference": MODE_STATED_EXACT,
                    "count": MODE_STATED_EXACT,
                    "diversity": MODE_STATED_EXACT,
                    "keyword": MODE_STATED_EXACT,
                }
            ),
            random.Random(seed),
            domain=domain,
        )
        parsed = parser.parse(query, "u1", tools)
        assert parsed.target_size == 5, query
        assert parsed.max_per_author == 1, query
        assert parsed.max_per_genre == 2, query
        assert parsed.min_distinct_genres == 3, query
        assert parsed.keyword == "dragon", query
        assert parsed.include_genres == ["fantasy"], query


@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_fuzzy_per_creator_cap_is_recovered(domain):
    """"No repeats from the same author/brand" has to reach max_per_author=1."""
    tools = _StubTools(HISTORY_GENRES)
    spec = ConstraintSpec(include_genres=["fantasy"], target_size=4, max_per_author=1)
    parser = RuleParser(domain=domain)
    seen = set()
    for seed in range(30):
        query = render_query(
            spec,
            "fantasy",
            QueryPlan(
                modes={"preference": MODE_STATED_EXACT, "count": "stated_fuzzy"}
            ),
            random.Random(seed),
            domain=domain,
        )
        seen.add(query)
        assert parser.parse(query, "u1", tools).max_per_author == 1, query
    assert len(seen) > 1
