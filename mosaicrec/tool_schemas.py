"""OpenAI-compatible function-calling schemas for the MosaicRec tool suite.

These wrap the methods on :class:`mosaicrec.tools.MosaicRecTools` into the
``tools=[...]`` format accepted by OpenAI / Infinigence chat-completions, plus a
``dispatch`` helper that routes a model-emitted tool call back to the bound tool
instance.

Three tool tiers are supported as experimental conditions:

- ``basic``    : original paginated design (10 items/page, IDs-only search)
- ``standard`` : adds pool summary, rich search, repair hints, 10 items/page
- ``oracle``   : adds get_all_candidate_metadata (full info in one call)

Design note on non-leakage:
  ``filter_by_constraints`` / ``check_constraints`` take a ``constraints`` object
  that the *agent* fills in from its own reading of the natural-language query.
  We never inject the hidden ground-truth constraints here, so using these tools
  is legitimate self-checking, not answer leakage.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

# JSON-schema fragment describing the ConstraintSpec object the agent builds.
_CONSTRAINTS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": (
        "Machine-checkable constraints the agent has parsed from the query. "
        "All fields are optional; only set the ones the query implies."
    ),
    "properties": {
        "target_size": {"type": "integer", "description": "Exact number of items the set must contain."},
        "max_per_author": {"type": "integer", "description": "Max items allowed per author id (diversity cap)."},
        "genre_composition": {
            "type": "object",
            "description": "Map of genre -> minimum count required in the set.",
            "additionalProperties": {"type": "integer"},
        },
        "min_publication_year": {
            "type": "integer",
            "description": (
                "Items must be published in or after this year. Phrases like "
                "'nothing older than N years as of 2025' map here as 2025-N."
            ),
        },
        "max_publication_year": {
            "type": "integer",
            "description": (
                "Items must be published in or before this year. Do not use for "
                "'recent', 'newer than', or 'nothing older than' requests."
            ),
        },
        "exclude_read_items": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Every item id in the user's complete paginated history when "
                "the request excludes already-read items; none may appear."
            ),
        },
        "include_genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Each item must match one requested catalog genre. Preserve the "
                "exact metadata slug; do not put 'tagged/shelve as' values here."
            ),
        },
        "exclude_genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": "No item may match any of these genres.",
        },
        "include_shelves": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Each item must match an explicit semantic shelf/tag. Phrases "
                "'tagged X' and 'shelve as X' map here, not include_genres."
            ),
        },
        "exclude_shelves": {
            "type": "array",
            "items": {"type": "string"},
            "description": "No item may match any of these interest shelves.",
        },
        "keyword": {
            "type": "string",
            "description": (
                "Each item's title or shelves must literally contain this substring."
            ),
        },
        "exclude_read_authors": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Author ids the reader has already read (derive by joining the "
                "reader's history with each read item's authors); none may appear."
            ),
        },
        "min_new_authors": {
            "type": "integer",
            "description": (
                "At least this many items must be from authors the reader has "
                "NEVER read (requires knowing read authors from history x catalog join)."
            ),
        },
        "read_author_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Author ids derived from history solely to evaluate "
                "min_new_authors; this does not independently exclude items."
            ),
        },
        "exclude_history_genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Genres the reader has already explored (derived from history x "
                "catalog join); no item may belong to these genres."
            ),
        },
        "require_history_shelves": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Shelves/tags derived from the reader's history; each item must "
                "share at least one of these shelves (history-based affinity)."
            ),
        },
        "max_per_genre": {"type": "integer", "description": "Max items allowed per genre (anti-homogeneity cap)."},
        "min_distinct_genres": {"type": "integer", "description": "The set must cover at least this many distinct genres."},
        "novel_genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Genres the reader has NOT read before (history-external).",
        },
        "min_novel_items": {"type": "integer", "description": "At least this many items must hit a novel genre."},
        "explore_fraction": {"type": "number", "description": "Target fraction of the set that should be novel items (0-1)."},
        "forgotten_genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Genres the reader liked early on but has not read recently.",
        },
        "min_forgotten_items": {"type": "integer", "description": "At least this many items must hit a forgotten genre."},
        "pop_threshold": {"type": "integer", "description": "Items with ratings_count <= this are long-tail."},
        "min_long_tail_items": {"type": "integer", "description": "At least this many long-tail items required."},
        "min_total_ratings": {"type": "integer", "description": "Summed ratings_count over the whole set must be at least this."},
        "max_total_ratings": {"type": "integer", "description": "Summed ratings_count over the whole set must be at most this."},
    },
    "additionalProperties": False,
}

# =====================================================================
# Individual tool schemas
# =====================================================================

_SCHEMA_GET_USER_HISTORY: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_user_history",
        "description": (
            "Return the reader's past interactions as a list of "
            "{item_id, stars, date}, oldest first. Use it to infer the "
            "reader's long-term taste and which items were already read."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "The reader's user id (from the task)."},
                "start": {"type": "string", "description": "Optional ISO date (YYYY-MM-DD) lower bound."},
                "end": {"type": "string", "description": "Optional ISO date (YYYY-MM-DD) upper bound."},
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Pagination offset (default 0).",
                },
                "max_items": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "Page size, at most 50 (default 50).",
                },
            },
            "required": ["user_id"],
        },
    },
}

_SCHEMA_GET_ITEM_METADATA_BASIC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_item_metadata",
        "description": (
            "Return ONE PAGE of compact normalized metadata. At most 10 "
            "items are returned per call; use offset/next_offset until "
            "has_more=false. Fields: item_id, title, authors, year, "
            "primary_genre, compact genres/shelves, ratings_count."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Item ids to look up (usually from the candidate pool).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Pagination offset into item_ids (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Page size, at most 10 (default 10).",
                },
            },
            "required": ["item_ids"],
        },
    },
}

_SCHEMA_GET_ITEM_METADATA_STANDARD: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_item_metadata",
        "description": (
            "Return ONE PAGE of compact normalized metadata. Up to 10 "
            "items per call; use offset/next_offset until has_more=false. "
            "Fields: item_id, title, authors, year, primary_genre, "
            "compact genres/shelves, ratings_count."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Item ids to look up (usually from the candidate pool).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Pagination offset into item_ids (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Page size, at most 10 (default 10).",
                },
            },
            "required": ["item_ids"],
        },
    },
}

_SCHEMA_SEARCH_ITEMS_BASIC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_items",
        "description": (
            "Search WITHIN the task's candidate pool by keyword / shelves / "
            "publication-year window. Returns item ids ranked by popularity."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "Substring matched in title or shelves."},
                "shelves": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keep items matching at least one of these shelves.",
                },
                "min_year": {"type": "integer", "description": "Keep items published in or after this year."},
                "max_year": {"type": "integer", "description": "Keep items published in or before this year."},
                "top_k": {"type": "integer", "description": "Optional cap on number of returned ids."},
            },
            "required": [],
        },
    },
}

_SCHEMA_SEARCH_ITEMS_RICH: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_items",
        "description": (
            "Search WITHIN the task's candidate pool by keyword / shelves / "
            "publication-year window. Returns items with inline compact "
            "metadata (item_id, title, year, primary_genre, genres, authors, "
            "ratings_count), ranked by popularity."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "Substring matched in title or shelves."},
                "shelves": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keep items matching at least one of these shelves.",
                },
                "min_year": {"type": "integer", "description": "Keep items published in or after this year."},
                "max_year": {"type": "integer", "description": "Keep items published in or before this year."},
                "top_k": {"type": "integer", "description": "Optional cap on number of returned items."},
            },
            "required": [],
        },
    },
}

_SCHEMA_FILTER_BY_CONSTRAINTS: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "filter_by_constraints",
        "description": (
            "Return the subset of item_ids that satisfy EVERY item-level "
            "constraint in the provided constraints object (the agent's own "
            "parse of the query). Set-level rules (size, per-author) are not "
            "applied here."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_ids": {"type": "array", "items": {"type": "string"}},
                "constraints": _CONSTRAINTS_SCHEMA,
            },
            "required": ["item_ids", "constraints"],
        },
    },
}

_SCHEMA_CHECK_CONSTRAINTS_BASIC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "check_constraints",
        "description": (
            "Self-check a candidate set against the provided constraints. "
            "Returns a report with overall_pass, per-item violations, and "
            "set-level checks (size, per-author). Call this before submitting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_ids": {"type": "array", "items": {"type": "string"}},
                "constraints": _CONSTRAINTS_SCHEMA,
            },
            "required": ["item_ids", "constraints"],
        },
    },
}

_SCHEMA_CHECK_CONSTRAINTS_REPAIR: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "check_constraints",
        "description": (
            "Self-check a candidate set against the provided constraints. "
            "Returns a report with overall_pass, per-item violations, "
            "set-level checks, AND repair_suggestions: for each violating "
            "item, up to 5 valid replacement candidates from the pool. "
            "Call this before submitting."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_ids": {"type": "array", "items": {"type": "string"}},
                "constraints": _CONSTRAINTS_SCHEMA,
            },
            "required": ["item_ids", "constraints"],
        },
    },
}

_SCHEMA_GET_CANDIDATE_POOL_SUMMARY: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_candidate_pool_summary",
        "description": (
            "Return aggregate statistics over the full candidate pool: "
            "genre distribution, top authors, top shelves, year range, "
            "and counts. Use this first to plan which genres/authors are "
            "available before fetching individual items."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

_SCHEMA_GET_ALL_CANDIDATE_METADATA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_all_candidate_metadata",
        "description": (
            "Return compact metadata for ALL items in the candidate pool "
            "in a single call (no pagination). Fields: item_id, title, "
            "authors, year, primary_genre, genres, shelves, ratings_count."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

# =====================================================================
# Tier definitions
# =====================================================================

TOOL_SCHEMAS_BASIC: List[Dict[str, Any]] = [
    _SCHEMA_GET_USER_HISTORY,
    _SCHEMA_GET_ITEM_METADATA_BASIC,
    _SCHEMA_SEARCH_ITEMS_BASIC,
    _SCHEMA_FILTER_BY_CONSTRAINTS,
    _SCHEMA_CHECK_CONSTRAINTS_BASIC,
]

TOOL_SCHEMAS_STANDARD: List[Dict[str, Any]] = [
    _SCHEMA_GET_USER_HISTORY,
    _SCHEMA_GET_ITEM_METADATA_STANDARD,
    _SCHEMA_GET_CANDIDATE_POOL_SUMMARY,
    _SCHEMA_SEARCH_ITEMS_RICH,
    _SCHEMA_FILTER_BY_CONSTRAINTS,
    _SCHEMA_CHECK_CONSTRAINTS_REPAIR,
]

TOOL_SCHEMAS_ORACLE: List[Dict[str, Any]] = [
    _SCHEMA_GET_USER_HISTORY,
    _SCHEMA_GET_ALL_CANDIDATE_METADATA,
    _SCHEMA_GET_ITEM_METADATA_STANDARD,
    _SCHEMA_GET_CANDIDATE_POOL_SUMMARY,
    _SCHEMA_SEARCH_ITEMS_RICH,
    _SCHEMA_FILTER_BY_CONSTRAINTS,
    _SCHEMA_CHECK_CONSTRAINTS_REPAIR,
]

TOOL_SCHEMAS_BY_TIER: Dict[str, List[Dict[str, Any]]] = {
    "basic": TOOL_SCHEMAS_BASIC,
    "standard": TOOL_SCHEMAS_STANDARD,
    "oracle": TOOL_SCHEMAS_ORACLE,
}

# Default (backward-compatible) is the basic tier.
TOOL_SCHEMAS: List[Dict[str, Any]] = TOOL_SCHEMAS_BASIC

# Max page sizes per tier for get_item_metadata dispatch.
_MAX_LIMIT_BY_TIER: Dict[str, int] = {
    "basic": 10,
    "standard": 10,
    "oracle": 10,
}

# Parsing has a dedicated terminal action. This prevents the parser from
# "implicitly" defining the spec inside arbitrary filter/check calls.
SUBMIT_CONSTRAINT_SPEC_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_constraint_spec",
        "description": (
            "Finish constraint parsing. Submit the COMPLETE ConstraintSpec "
            "covering every explicit request clause. Call this exactly once "
            "after resolving any history-dependent values."
        ),
        "parameters": {
            "type": "object",
            "properties": {"constraints": _CONSTRAINTS_SCHEMA},
            "required": ["constraints"],
        },
    },
}

PARSER_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    t
    for t in TOOL_SCHEMAS
    if t["function"]["name"] in {"get_user_history", "get_item_metadata"}
] + [SUBMIT_CONSTRAINT_SPEC_SCHEMA]


def get_parser_tool_schemas(tier: str = "basic") -> List[Dict[str, Any]]:
    """Return parser-stage tool schemas appropriate for the tier."""
    schemas = TOOL_SCHEMAS_BY_TIER.get(tier, TOOL_SCHEMAS_BASIC)
    return [
        t for t in schemas
        if t["function"]["name"] in {"get_user_history", "get_item_metadata"}
    ] + [SUBMIT_CONSTRAINT_SPEC_SCHEMA]


# =====================================================================
# Dispatch: routes model tool calls to bound MosaicRecTools methods
# =====================================================================

def dispatch(tools: Any, name: str, arguments: Dict[str, Any], tier: str = "basic") -> Any:
    """Route a model tool call to the matching MosaicRecTools method.

    ``arguments`` is the parsed JSON object the model produced for the call.
    ``tier`` controls page-size limits and which tools are available.
    Returns a JSON-serializable Python object (the tool result).
    """
    max_limit = _MAX_LIMIT_BY_TIER.get(tier, 10)

    if name == "get_user_history":
        history = tools.get_user_history(
            user_id=arguments["user_id"],
            start=arguments.get("start"),
            end=arguments.get("end"),
            max_items=None,
        )
        offset = max(0, int(arguments.get("offset", 0)))
        limit = min(50, max(1, int(arguments.get("max_items", 50))))
        page = history[offset : offset + limit]
        next_offset = offset + len(page)
        return {
            "items": page,
            "offset": offset,
            "limit": limit,
            "total": len(history),
            "has_more": next_offset < len(history),
            "next_offset": next_offset if next_offset < len(history) else None,
        }

    if name == "get_item_metadata":
        return tools.get_item_metadata_page(
            item_ids=list(arguments.get("item_ids", [])),
            offset=arguments.get("offset", 0),
            limit=arguments.get("limit", max_limit),
            max_limit=max_limit,
        )

    if name == "get_candidate_pool_summary":
        if tier == "basic":
            raise KeyError("get_candidate_pool_summary is not available in basic tier")
        return tools.get_candidate_pool_summary()

    if name == "get_all_candidate_metadata":
        if tier != "oracle":
            raise KeyError("get_all_candidate_metadata is only available in oracle tier")
        return tools.get_all_candidate_metadata()

    if name == "search_items":
        if tier in ("standard", "oracle"):
            return tools.search_items_rich(
                keyword=arguments.get("keyword"),
                shelves=arguments.get("shelves"),
                min_year=arguments.get("min_year"),
                max_year=arguments.get("max_year"),
                top_k=arguments.get("top_k"),
            )
        return tools.search_items(
            keyword=arguments.get("keyword"),
            shelves=arguments.get("shelves"),
            min_year=arguments.get("min_year"),
            max_year=arguments.get("max_year"),
            top_k=arguments.get("top_k"),
        )

    if name == "filter_by_constraints":
        return tools.filter_by_constraints(
            item_ids=list(arguments.get("item_ids", [])),
            constraints=arguments.get("constraints", {}),
        )

    if name == "check_constraints":
        if tier in ("standard", "oracle"):
            return tools.check_constraints_with_repair(
                item_ids=list(arguments.get("item_ids", [])),
                constraints=arguments.get("constraints", {}),
            )
        return tools.check_constraints(
            item_ids=list(arguments.get("item_ids", [])),
            constraints=arguments.get("constraints", {}),
        )

    raise KeyError(f"unknown tool: {name}")


def result_to_content(result: Any, max_chars: int | None = None) -> str:
    """Serialize a structured tool result as complete, valid JSON.

    ``max_chars`` is retained for source compatibility but intentionally
    ignored: character slicing can turn structured evidence into invalid JSON.
    Bounded tool methods must paginate before serialization instead.
    """
    return json.dumps(result, ensure_ascii=False, default=str)


TOOL_NAMES: List[str] = list({
    t["function"]["name"]
    for schemas in TOOL_SCHEMAS_BY_TIER.values()
    for t in schemas
})
