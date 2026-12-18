"""Natural-language query generation for MosaicRec tasks.

The original builder emitted one fixed template that recited every derived
constraint value verbatim (exact target size, exact min year, exact genre,
majority keyword). That made the task degenerate into "parse the template and
apply filters", and it leaked the hidden label because each constraint is a
sufficient statistic of the positives.

This module fixes that by:

- a *phrasing bank* with several surface forms per constraint family, sampled
  per task (seeded), so a single regex cannot parse every query;
- per-family *modes* that control how much is revealed:

  - ``stated_exact``  : the value is stated literally (e.g. "published in or
    after 2010"). Legitimate for explicit asks (count, keyword, exclude genre).
  - ``stated_fuzzy``  : a qualitative / relative paraphrase that is still
    well-posed against a known reference (e.g. "published within the last 15
    years, as of 2025" instead of ">= 2010", or "don't repeat authors" instead
    of "max 1 per author").
  - ``inferred``      : the value is NOT stated and must be derived from the
    reader's history via tools (e.g. "the genre you read most" instead of
    naming the focus genre). Only used when it is provably well-posed.

The exact machine-checkable values always live in the hidden
``constraints_{i}.json`` label; this module only controls the *surface text* the
agent sees. An optional offline LLM rewrite hook is provided but disabled by
default so building and running deterministic baselines needs no API key.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .schema import ConstraintSpec

# Reference "current year" used to phrase relative temporal constraints. Kept
# explicit (and surfaced in the query) so "within the last N years" is
# deterministic and fair rather than dependent on wall-clock time.
REFERENCE_YEAR = 2025

# Allowed mode values per family.
MODE_STATED_EXACT = "stated_exact"
MODE_STATED_FUZZY = "stated_fuzzy"
MODE_INFERRED = "inferred"


@dataclass
class QueryPlan:
    """The chosen surface mode for every active constraint family."""

    modes: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, str]:
        return dict(self.modes)


# --------------------------------------------------------------------------
# Phrasing bank. Each entry is a list of templates (str.format placeholders).
# --------------------------------------------------------------------------
GOODREADS_PREAMBLES = [
    "You are a book recommendation agent serving a returning reader.",
    "Act as a personalized book recommender for a returning reader.",
    "You help a returning reader find their next books.",
]

GOODREADS_TOOL_HINTS = [
    "Use the available tools to inspect the reader's history and the candidate books before deciding.",
    "Inspect the reader's reading history and the candidates with the tools provided, then decide.",
    "Look up the reader's history and the candidate metadata with the tools before you answer.",
]

GOODREADS_CLOSERS = [
    "Return only the final set of distinct book ids.",
    "Reply with just the final set of book ids.",
    "Output only the chosen book ids as a set.",
]

GOODREADS_PHRASES: Dict[str, Dict[str, List[str]]] = {
    "preference_include": {
        MODE_STATED_EXACT: [
            "Recommend books carrying the catalog genre tag {genre} that fit this reader's long-term taste.",
            "I'm in the mood for books tagged {genre} in the catalog \u2014 surface the best fits for this reader.",
            "Put together reads with catalog genre tag {genre}, aligned with what this reader usually enjoys.",
        ],
        MODE_INFERRED: [
            "Recommend more books in the single genre this reader reads most often.",
            "Figure out the reader's most-read genre from their history and recommend books in it.",
            "Stick to this reader's favorite genre \u2014 the one they read most \u2014 when choosing books.",
        ],
    },
    "preference_exclude": {
        MODE_STATED_EXACT: [
            "Avoid anything in the {ex} category.",
            "No {ex} books, please.",
            "Skip {ex} titles entirely.",
        ],
    },
    "count_size": {
        MODE_STATED_EXACT: [
            "Return exactly {n} books.",
            "I want a shortlist of exactly {n} books \u2014 no more, no less.",
            "The final set must contain exactly {n} books.",
        ],
    },
    "count_author": {
        MODE_STATED_EXACT: [
            "Include at most {m} books per author.",
            "Allow no more than {m} books from any single author.",
        ],
        MODE_STATED_FUZZY: [  # only valid when m == 1
            "Don't recommend more than one book by the same author.",
            "Keep the authors varied \u2014 no author should appear twice.",
        ],
    },
    "temporal_year": {
        MODE_STATED_EXACT: [
            "Only include books published in or after {year}.",
            "Every book must have been published no earlier than {year}.",
        ],
        MODE_STATED_FUZZY: [  # relative to REFERENCE_YEAR
            "As of {ref}, only include books published within the last {span} years.",
            "Keep it recent: as of {ref}, nothing older than {span} years.",
        ],
    },
    "temporal_read": {
        MODE_STATED_EXACT: [
            "Exclude anything the reader has already read.",
            "Don't recommend books that are already in the reader's history.",
            "No re-reads \u2014 leave out books the reader has finished before.",
        ],
    },
    "interest_shelf": {
        MODE_STATED_EXACT: [
            "Every book must carry the catalog tag '{shelf}'.",
            "Stick to titles tagged '{shelf}' in the catalog.",
        ],
    },
    "keyword": {
        MODE_STATED_EXACT: [
            "Every book must contain the literal text '{kw}' in its title or one of its catalog tags.",
            "Require a literal title-or-tag substring match for '{kw}' in every pick.",
        ],
    },
    "cross_source_authors": {
        MODE_STATED_EXACT: [
            "Do not recommend any author the reader has already read before.",
            "Exclude every author who appears anywhere in the reader's history.",
        ],
        MODE_INFERRED: [
            "Steer clear of authors this reader has read before \u2014 only bring new authors.",
            "No repeat authors: leave out anyone whose books the reader has already finished.",
        ],
    },
    "cross_source_new_authors": {
        MODE_STATED_EXACT: [
            "At least {n} books must be by authors absent from the reader's history; infer the read-author identities from that history.",
            "Ensure at least {n} picks use new authors; infer the read-author identities by joining the reader's history with its book-author metadata.",
        ],
    },
    "cross_source_genre_explore": {
        MODE_STATED_EXACT: [
            "Avoid genres the reader has already explored \u2014 skip anything whose main genre is one of {genres}.",
            "Stay away from the reader's well-trodden genres ({genres}): no pick may have one of them as its main genre.",
        ],
        # The inferred phrasing must spell out the ranking rule, because the
        # hidden label is exactly that rule's output. Vaguer wording ("avoid
        # everything they've already covered") points at the reader's whole
        # genre set and makes the label unrecoverable.
        MODE_INFERRED: [
            "Rank the reader's history by each book's main genre, set aside the genre you are recommending, and rule out picks whose main genre falls in the top {n} of what remains.",
            "Work out the {n} main genres this reader reads most, ignoring the genre you are recommending, and skip any pick whose own main genre is one of them.",
        ],
    },
    "cross_source_shelf_affinity": {
        MODE_STATED_EXACT: [
            "Each book should share at least one tag with the reader's favorites \u2014 look for items tagged {shelves}.",
            "Only recommend books tagged with at least one of: {shelves} (derived from the reader's history).",
        ],
        MODE_INFERRED: [
            "Rank the subject tags in the reader's history by how often they appear, ignoring shelving-status tags such as 'to-read' and the genre you are recommending, and make sure every pick carries at least one of the top {n}.",
            "Every pick must carry at least one of the reader's {n} most-used subject tags, ranked across their history, counting neither shelving-status tags like 'to-read' nor the genre you are recommending.",
        ],
    },
    "diversity_genre_cap": {
        MODE_STATED_EXACT: [
            "Include at most {m} books from any single canonical main genre.",
            "Don't let any canonical main genre occupy more than {m} places in the set.",
        ],
    },
    "diversity_coverage": {
        MODE_STATED_EXACT: [
            "The set should span at least {n} distinct canonical main genres.",
            "Cover no fewer than {n} different canonical main genres across the picks.",
        ],
    },
    "novelty": {
        MODE_STATED_EXACT: [
            "Include at least {n} books from genres the reader has never read.",
            "Work in {n} or more books from genres new to this reader.",
        ],
        MODE_INFERRED: [
            "Include a few books that break the reader out of their usual genres.",
            "Add some genuinely new directions \u2014 genres this reader hasn't explored.",
        ],
    },
    "explore": {
        MODE_STATED_EXACT: [
            "About {pct}% of the set should be exploratory (new-genre) picks.",
            "Aim for roughly {pct}% new-genre exploration in the final set.",
        ],
    },
    "reawaken": {
        MODE_STATED_EXACT: [
            "Include at least {n} books from genres the reader liked early on but stopped reading.",
            "Bring back {n} or more books from the reader's older, now-dormant interests.",
        ],
        MODE_INFERRED: [
            "Revive some interests the reader loved earlier but hasn't touched recently.",
            "Reawaken a couple of the reader's old favorites they've drifted away from.",
        ],
    },
    # The popularity cut is named outright. It is a property of the candidate
    # pool, not of the reader, so leaving it implicit would ask the agent to
    # guess a number rather than to compose a set that meets it.
    "long_tail": {
        MODE_STATED_EXACT: [
            "Include at least {n} lesser-known books \u2014 titles with no more than {thr} ratings.",
            "Make room for {n} or more under-the-radar titles, counting anything with {thr} ratings or fewer as under-the-radar.",
        ],
    },
    # Stated with both ends and no rounding. Unlike every other set-level rule,
    # this one cannot be checked by looking at the shortlist -- the numbers have
    # to be added up -- so a vague phrasing would test arithmetic against a
    # target the reader cannot pin down.
    "budget": {
        MODE_STATED_EXACT: [
            "Add up the ratings counts of everything you pick: the total has to land between {lo} and {hi}.",
            "The combined ratings count across the whole shortlist must come to at least {lo} and no more than {hi}.",
        ],
    },
}

# Amazon products. A shopper asking for "three things from different brands,
# nothing I've bought before" is the same request structure as the Goodreads
# one, so this bank mirrors the one above key for key and mode for mode, with
# the same number of surface forms in every list. Keeping the shapes aligned
# means a build consumes the random stream identically whichever domain it
# targets, so the frozen Goodreads split stays reproducible.
#
# The wording is not a noun substitution of the book bank. Each inferred
# phrasing has to spell out the exact ranking rule that produced the hidden
# label, and those rules read differently here: an Amazon record's tag list is
# its category path, with no shelving-status tags to discount.
AMAZON_PREAMBLES = [
    "You are a product recommendation agent serving a returning shopper.",
    "Act as a personalized product recommender for a returning shopper.",
    "You help a returning shopper find their next purchases.",
]

AMAZON_TOOL_HINTS = [
    "Use the available tools to inspect the shopper's history and the candidate products before deciding.",
    "Inspect the shopper's purchase history and the candidates with the tools provided, then decide.",
    "Look up the shopper's history and the candidate metadata with the tools before you answer.",
]

AMAZON_CLOSERS = [
    "Return only the final set of distinct product ids.",
    "Reply with just the final set of product ids.",
    "Output only the chosen product ids as a set.",
]

AMAZON_PHRASES: Dict[str, Dict[str, List[str]]] = {
    "preference_include": {
        MODE_STATED_EXACT: [
            "Recommend products carrying the catalog category tag {genre} that fit this shopper's long-term taste.",
            "I'm shopping for products tagged {genre} in the catalog \u2014 surface the best fits for this shopper.",
            "Put together picks with catalog category tag {genre}, aligned with what this shopper usually buys.",
        ],
        MODE_INFERRED: [
            "Recommend more products in the single category this shopper buys from most often.",
            "Figure out the shopper's most-purchased category from their history and recommend products in it.",
            "Stick to this shopper's favorite category \u2014 the one they buy from most \u2014 when choosing products.",
        ],
    },
    "preference_exclude": {
        MODE_STATED_EXACT: [
            "Avoid anything in the {ex} category.",
            "No {ex} products, please.",
            "Skip {ex} items entirely.",
        ],
    },
    "count_size": {
        MODE_STATED_EXACT: [
            "Return exactly {n} products.",
            "I want a shortlist of exactly {n} products \u2014 no more, no less.",
            "The final set must contain exactly {n} products.",
        ],
    },
    "count_author": {
        MODE_STATED_EXACT: [
            "Include at most {m} products per brand.",
            "Allow no more than {m} products from any single brand.",
        ],
        MODE_STATED_FUZZY: [  # only valid when m == 1
            "Don't recommend more than one product from the same brand.",
            "Keep the brands varied \u2014 no brand should appear twice.",
        ],
    },
    # Amazon records carry no release date, so the builder never activates the
    # year window. These entries exist to keep the bank total.
    "temporal_year": {
        MODE_STATED_EXACT: [
            "Only include products released in or after {year}.",
            "Every product must have been released no earlier than {year}.",
        ],
        MODE_STATED_FUZZY: [
            "As of {ref}, only include products released within the last {span} years.",
            "Keep it recent: as of {ref}, nothing older than {span} years.",
        ],
    },
    "temporal_read": {
        MODE_STATED_EXACT: [
            "Exclude anything the shopper has already bought.",
            "Don't recommend products that are already in the shopper's history.",
            "No repeat purchases \u2014 leave out products the shopper has bought before.",
        ],
    },
    "interest_shelf": {
        MODE_STATED_EXACT: [
            "Every product must carry the catalog tag '{shelf}'.",
            "Stick to items tagged '{shelf}' in the catalog.",
        ],
    },
    "keyword": {
        MODE_STATED_EXACT: [
            "Every product must contain the literal text '{kw}' in its title or one of its catalog tags.",
            "Require a literal title-or-tag substring match for '{kw}' in every pick.",
        ],
    },
    "cross_source_authors": {
        MODE_STATED_EXACT: [
            "Do not recommend any brand the shopper has already bought from.",
            "Exclude every brand that appears anywhere in the shopper's history.",
        ],
        MODE_INFERRED: [
            "Steer clear of brands this shopper has bought from before \u2014 only bring new brands.",
            "No repeat brands: leave out any brand whose products the shopper has already purchased.",
        ],
    },
    "cross_source_new_authors": {
        MODE_STATED_EXACT: [
            "At least {n} products must be from brands absent from the shopper's history; infer the purchased-brand identities from that history.",
            "Ensure at least {n} picks use new brands; infer the purchased-brand identities by joining the shopper's history with its product-brand metadata.",
        ],
    },
    "cross_source_genre_explore": {
        MODE_STATED_EXACT: [
            "Avoid categories the shopper has already explored \u2014 skip anything whose main category is one of {genres}.",
            "Stay away from the shopper's well-trodden categories ({genres}): no pick may have one of them as its main category.",
        ],
        MODE_INFERRED: [
            "Rank the shopper's history by each product's main category, set aside the category you are recommending, and rule out picks whose main category falls in the top {n} of what remains.",
            "Work out the {n} main categories this shopper buys from most, ignoring the category you are recommending, and skip any pick whose own main category is one of them.",
        ],
    },
    "cross_source_shelf_affinity": {
        MODE_STATED_EXACT: [
            "Each product should share at least one tag with the shopper's favorites \u2014 look for items tagged {shelves}.",
            "Only recommend products tagged with at least one of: {shelves} (derived from the shopper's history).",
        ],
        MODE_INFERRED: [
            "Rank the catalog category tags in the shopper's history by how often they appear, ignoring the category you are recommending, and make sure every pick carries at least one of the top {n}.",
            "Every pick must carry at least one of the shopper's {n} most-used catalog category tags, ranked across their history, not counting the category you are recommending.",
        ],
    },
    "diversity_genre_cap": {
        MODE_STATED_EXACT: [
            "Include at most {m} products from any single canonical main category.",
            "Don't let any canonical main category occupy more than {m} places in the set.",
        ],
    },
    "diversity_coverage": {
        MODE_STATED_EXACT: [
            "The set should span at least {n} distinct canonical main categories.",
            "Cover no fewer than {n} different canonical main categories across the picks.",
        ],
    },
    "novelty": {
        MODE_STATED_EXACT: [
            "Include at least {n} products from categories the shopper has never bought from.",
            "Work in {n} or more products from categories new to this shopper.",
        ],
        MODE_INFERRED: [
            "Include a few products that break the shopper out of their usual categories.",
            "Add some genuinely new directions \u2014 categories this shopper hasn't explored.",
        ],
    },
    "explore": {
        MODE_STATED_EXACT: [
            "About {pct}% of the set should be exploratory (new-category) picks.",
            "Aim for roughly {pct}% new-category exploration in the final set.",
        ],
    },
    "reawaken": {
        MODE_STATED_EXACT: [
            "Include at least {n} products from categories the shopper bought early on but stopped returning to.",
            "Bring back {n} or more products from the shopper's older, now-dormant interests.",
        ],
        MODE_INFERRED: [
            "Revive some interests the shopper bought into earlier but hasn't touched recently.",
            "Reawaken a couple of the shopper's old favorites they've drifted away from.",
        ],
    },
    "long_tail": {
        MODE_STATED_EXACT: [
            "Include at least {n} lesser-known products \u2014 items with no more than {thr} ratings.",
            "Make room for {n} or more under-the-radar items, counting anything with {thr} ratings or fewer as under-the-radar.",
        ],
    },
    "budget": {
        MODE_STATED_EXACT: [
            "Add up the ratings counts of everything you pick: the total has to land between {lo} and {hi}.",
            "The combined ratings count across the whole shortlist must come to at least {lo} and no more than {hi}.",
        ],
    },
}


@dataclass(frozen=True)
class PhraseBank:
    """The surface forms available to one domain."""

    preambles: List[str]
    tool_hints: List[str]
    closers: List[str]
    phrases: Dict[str, Dict[str, List[str]]]


PHRASE_BANKS: Dict[str, PhraseBank] = {
    "goodreads": PhraseBank(
        preambles=GOODREADS_PREAMBLES,
        tool_hints=GOODREADS_TOOL_HINTS,
        closers=GOODREADS_CLOSERS,
        phrases=GOODREADS_PHRASES,
    ),
    "amazon": PhraseBank(
        preambles=AMAZON_PREAMBLES,
        tool_hints=AMAZON_TOOL_HINTS,
        closers=AMAZON_CLOSERS,
        phrases=AMAZON_PHRASES,
    ),
}

# Backwards-compatible aliases for callers that predate multi-domain builds.
PREAMBLES = GOODREADS_PREAMBLES
TOOL_HINTS = GOODREADS_TOOL_HINTS
CLOSERS = GOODREADS_CLOSERS
PHRASES = GOODREADS_PHRASES


def get_phrase_bank(domain: str) -> PhraseBank:
    try:
        return PHRASE_BANKS[domain]
    except KeyError:
        raise KeyError(
            f"no phrasing bank for domain {domain!r}; known: {sorted(PHRASE_BANKS)}"
        ) from None


def _pick(rng: random.Random, key: str, mode: str, bank: Optional[PhraseBank] = None) -> str:
    phrases = (bank or PHRASE_BANKS["goodreads"]).phrases
    return rng.choice(phrases[key][mode])


def plan_query(
    spec: ConstraintSpec,
    focus_genre: str,
    focus_is_top_genre: bool,
    rng: random.Random,
    p_inferred: float = 0.5,
    p_fuzzy: float = 0.5,
) -> QueryPlan:
    """Choose a surface mode for every active constraint family.

    ``focus_is_top_genre`` must be True for the preference family to be eligible
    for ``inferred`` mode (otherwise "the genre you read most" would be
    ambiguous / ill-posed).
    """
    modes: Dict[str, str] = {}

    if spec.include_genres or spec.exclude_genres:
        if spec.include_genres and focus_is_top_genre and rng.random() < p_inferred:
            modes["preference"] = MODE_INFERRED
        else:
            modes["preference"] = MODE_STATED_EXACT

    if (
        spec.target_size is not None
        or spec.max_per_author is not None
        or spec.genre_composition
    ):
        # count "size" is always stated; the per-author cap can go fuzzy at m==1.
        if spec.max_per_author == 1 and rng.random() < p_fuzzy:
            modes["count"] = MODE_STATED_FUZZY
        else:
            modes["count"] = MODE_STATED_EXACT

    if (
        spec.min_publication_year is not None
        or spec.max_publication_year is not None
        or spec.exclude_read_items
    ):
        if spec.min_publication_year is not None and rng.random() < p_fuzzy:
            modes["temporal"] = MODE_STATED_FUZZY
        else:
            modes["temporal"] = MODE_STATED_EXACT

    if spec.include_shelves or spec.exclude_shelves:
        modes["interest"] = MODE_STATED_EXACT

    if spec.keyword:
        modes["keyword"] = MODE_STATED_EXACT

    # cross_source: "don't repeat authors I've read" is well-posed as inferred
    # (the reader never names the authors; the agent must join history x authors).
    if spec.exclude_read_authors or spec.min_new_authors is not None:
        modes["cross_source"] = (
            MODE_STATED_EXACT
            if spec.min_new_authors is not None
            else (MODE_INFERRED if rng.random() < p_inferred else MODE_STATED_EXACT)
        )
    if spec.exclude_history_genres:
        modes.setdefault("cross_source", MODE_INFERRED if rng.random() < p_inferred else MODE_STATED_EXACT)
    if spec.require_history_shelves:
        modes.setdefault("cross_source", MODE_INFERRED if rng.random() < p_inferred else MODE_STATED_EXACT)

    if spec.max_per_genre is not None or spec.min_distinct_genres is not None:
        modes["diversity"] = MODE_STATED_EXACT

    # novelty / reawaken are the strongest agentic families: inferred mode forces
    # the agent to read history and reason about what is new / dormant.
    if spec.min_novel_items is not None:
        modes["novelty"] = MODE_INFERRED if rng.random() < p_inferred else MODE_STATED_EXACT

    if spec.explore_fraction is not None:
        modes["explore_exploit"] = MODE_STATED_EXACT

    if spec.min_forgotten_items is not None:
        modes["reawaken"] = MODE_INFERRED if rng.random() < p_inferred else MODE_STATED_EXACT

    if spec.min_long_tail_items is not None:
        modes["long_tail"] = MODE_STATED_EXACT

    if spec.min_total_ratings is not None or spec.max_total_ratings is not None:
        modes["budget"] = MODE_STATED_EXACT

    return QueryPlan(modes=modes)


def render_query(
    spec: ConstraintSpec,
    focus_genre: str,
    plan: QueryPlan,
    rng: random.Random,
    reference_year: int = REFERENCE_YEAR,
    rewrite_fn: Optional[Callable[[str], str]] = None,
    domain: str = "goodreads",
) -> str:
    """Render an NL query from the spec under the chosen phrasing plan.

    ``domain`` selects the phrasing bank, so the same spec reads as a book
    request or a product request. Every bank offers the same keys, modes and
    number of surface forms, so the choice does not change how much of the
    random stream the render consumes.

    ``rewrite_fn`` is an optional offline paraphraser (e.g. an LLM) applied to
    the assembled query. Disabled (``None``) by default.
    """
    bank = get_phrase_bank(domain)

    def pick(key: str, mode: str) -> str:
        return rng.choice(bank.phrases[key][mode])

    modes = plan.modes
    head = [rng.choice(bank.preambles), rng.choice(bank.tool_hints)]

    # The preference clause leads (it sets the topic) and is not shuffled.
    lead_clauses: List[str] = []
    pref_mode = modes.get("preference")
    if pref_mode == MODE_INFERRED:
        lead_clauses.append(pick("preference_include", MODE_INFERRED))
    elif pref_mode == MODE_STATED_EXACT and spec.include_genres:
        lead_clauses.append(
            pick("preference_include", MODE_STATED_EXACT).format(genre=focus_genre)
        )

    # The remaining constraint clauses are order-shuffled for surface diversity.
    middle: List[str] = []
    if "count" in modes and spec.target_size is not None:
        middle.append(
            pick("count_size", MODE_STATED_EXACT).format(n=spec.target_size)
        )
    if spec.max_per_author is not None:
        cmode = modes.get("count", MODE_STATED_EXACT)
        if cmode == MODE_STATED_FUZZY and spec.max_per_author == 1:
            middle.append(pick("count_author", MODE_STATED_FUZZY))
        else:
            middle.append(
                pick("count_author", MODE_STATED_EXACT).format(m=spec.max_per_author)
            )
    if spec.min_publication_year is not None:
        tmode = modes.get("temporal", MODE_STATED_EXACT)
        if tmode == MODE_STATED_FUZZY:
            span = max(1, reference_year - spec.min_publication_year)
            middle.append(
                pick("temporal_year", MODE_STATED_FUZZY).format(
                    ref=reference_year, span=span
                )
            )
        else:
            middle.append(
                pick("temporal_year", MODE_STATED_EXACT).format(
                    year=spec.min_publication_year
                )
            )
    if spec.exclude_read_items:
        middle.append(pick("temporal_read", MODE_STATED_EXACT))
    if spec.exclude_genres:
        middle.append(
            pick("preference_exclude", MODE_STATED_EXACT).format(
                ex=", ".join(spec.exclude_genres)
            )
        )
    if spec.include_shelves:
        middle.append(
            pick("interest_shelf", MODE_STATED_EXACT).format(
                shelf=", ".join(spec.include_shelves)
            )
        )
    if spec.keyword:
        middle.append(pick("keyword", MODE_STATED_EXACT).format(kw=spec.keyword))

    if spec.exclude_read_authors or spec.min_new_authors is not None:
        cs_mode = modes.get("cross_source", MODE_STATED_EXACT)
        if spec.min_new_authors is not None:
            middle.append(
                pick("cross_source_new_authors", cs_mode).format(
                    n=spec.min_new_authors
                )
            )
        else:
            middle.append(pick("cross_source_authors", cs_mode))

    if spec.exclude_history_genres:
        cs_mode = modes.get("cross_source", MODE_STATED_EXACT)
        middle.append(
            pick("cross_source_genre_explore", cs_mode).format(
                genres=", ".join(spec.exclude_history_genres),
                n=len(spec.exclude_history_genres),
            )
        )

    if spec.require_history_shelves:
        cs_mode = modes.get("cross_source", MODE_STATED_EXACT)
        middle.append(
            pick("cross_source_shelf_affinity", cs_mode).format(
                shelves=", ".join(spec.require_history_shelves),
                n=len(spec.require_history_shelves),
            )
        )

    if spec.max_per_genre is not None or spec.min_distinct_genres is not None:
        dmode = modes.get("diversity", MODE_STATED_EXACT)
        if spec.max_per_genre is not None:
            middle.append(
                pick("diversity_genre_cap", MODE_STATED_EXACT).format(m=spec.max_per_genre)
            )
        if spec.min_distinct_genres is not None:
            middle.append(
                pick("diversity_coverage", MODE_STATED_EXACT).format(n=spec.min_distinct_genres)
            )

    if spec.min_novel_items is not None:
        nmode = modes.get("novelty", MODE_STATED_EXACT)
        if nmode == MODE_INFERRED:
            middle.append(pick("novelty", MODE_INFERRED))
        else:
            middle.append(pick("novelty", MODE_STATED_EXACT).format(n=spec.min_novel_items))

    if spec.explore_fraction is not None:
        pct = int(round(spec.explore_fraction * 100))
        middle.append(pick("explore", MODE_STATED_EXACT).format(pct=pct))

    if spec.min_forgotten_items is not None:
        rmode = modes.get("reawaken", MODE_STATED_EXACT)
        if rmode == MODE_INFERRED:
            middle.append(pick("reawaken", MODE_INFERRED))
        else:
            middle.append(pick("reawaken", MODE_STATED_EXACT).format(n=spec.min_forgotten_items))

    if spec.min_long_tail_items is not None:
        middle.append(
            pick("long_tail", MODE_STATED_EXACT).format(
                n=spec.min_long_tail_items, thr=spec.pop_threshold or 0
            )
        )

    if spec.min_total_ratings is not None or spec.max_total_ratings is not None:
        middle.append(
            pick("budget", MODE_STATED_EXACT).format(
                lo=spec.min_total_ratings or 0,
                hi=spec.max_total_ratings if spec.max_total_ratings is not None else "no cap",
            )
        )

    rng.shuffle(middle)

    parts = head + lead_clauses + middle + [rng.choice(bank.closers)]
    query = " ".join(p for p in parts if p)
    if rewrite_fn is not None:
        query = rewrite_fn(query)
    return query
