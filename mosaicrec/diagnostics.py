"""Integration diagnostics: evidence coverage and failure-stage decomposition.

These turn "information integration" from a slogan into measurements:

- :func:`evidence_coverage` -- did the agent actually acquire the information
  sources the task requires (history / catalog metadata / semantic text)?
- :func:`tag_failure_stage` -- localize a failure to one stage of the pipeline
  Understand -> Acquire -> Integrate -> Construct -> Verify -> Execution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .itemmeta import normalize_tag
from .schema import ITEM_LEVEL_FAMILIES, SET_LEVEL_FAMILIES, ConstraintSpec

# Sources that require an explicit tool action to acquire (context_policy is
# always available from the request itself, so it never needs retrieval).
_ACQUIRABLE = {"user_history", "structured_catalog", "semantic_metadata", "retrieved_evidence"}


def _acquired_sources(trace_evidence: Dict[str, Any]) -> set:
    got = set()
    if trace_evidence.get("history"):
        got.add("user_history")
    if trace_evidence.get("item_meta"):
        got.add("structured_catalog")
        got.add("semantic_metadata")  # metadata lookup exposes both
    if trace_evidence.get("searched"):
        got.add("retrieved_evidence")
        got.add("structured_catalog")
        got.add("semantic_metadata")
    return got


def evidence_coverage(required_sources: List[str], trace_evidence: Optional[Dict[str, Any]]) -> Optional[float]:
    """Fraction of required (acquirable) sources the agent actually acquired.

    Returns ``None`` when there is no trajectory (e.g. deterministic agents that
    do not go through the tool loop) or nothing to acquire.
    """
    if trace_evidence is None:
        return None
    required = [s for s in required_sources if s in _ACQUIRABLE]
    if not required:
        return 1.0
    got = _acquired_sources(trace_evidence)
    return sum(1 for s in required if s in got) / len(required)


def final_set_evidence_completeness(
    predictions: List[str],
    spec: ConstraintSpec,
    trace_evidence: Optional[Dict[str, Any]],
) -> Optional[float]:
    """Fact-level evidence completeness for the emitted set.

    Source access alone is too coarse: reading metadata for one candidate used
    to count as full catalog coverage. This score checks whether metadata was
    actually retrieved for every emitted item when the spec needs item facts,
    plus whether history was retrieved for history-conditioned predicates.
    """
    if trace_evidence is None:
        return None
    required = 0
    acquired = 0.0
    needs_item_meta = bool(
        set(spec.required_sources()) & {"structured_catalog", "semantic_metadata"}
    )
    if needs_item_meta and predictions:
        required += len(predictions)
        got_ids = set(trace_evidence.get("item_meta") or [])
        acquired += sum(1 for item_id in predictions if item_id in got_ids)
    needs_history = bool(
        spec.exclude_read_items
        or spec.exclude_read_authors
        or spec.min_novel_items is not None
        or spec.explore_fraction is not None
        or spec.min_forgotten_items is not None
    )
    if needs_history:
        required += 1
        acquired += 1 if trace_evidence.get("history") else 0
    return acquired / required if required else 1.0


# Predicates whose *value* has to be instantiated from the reader's history.
# Knowing that the history was fetched is not enough for these: the agent has to
# look up each history item's metadata to learn its authors, genres or shelves
# before it can name the ones to exclude or require.
HISTORY_DERIVED_PREDICATES = {
    "exclude_read_authors",
    "min_new_authors",
    "exclude_history_genres",
    "require_history_shelves",
}


# Which history-item attribute each history-derived predicate is built from, and
# whether that attribute is a list or a single value. These mirror the
# derivation rules in ``scripts/build_mosaicrec.py``: genre exclusion ranks
# primary genres, shelf affinity ranks the topical tags in ``genres``.
_PREDICATE_ATTRIBUTE = {
    "exclude_read_authors": ("authors", True),
    "min_new_authors": ("authors", True),
    "exclude_history_genres": ("primary_genre", False),
    "require_history_shelves": ("genres", True),
}

# Author names are compared as plain strings; genre and shelf slugs go through
# the same normalization the constraint checker uses.
_TAG_ATTRIBUTES = {"primary_genre", "genres", "shelves"}


def _norm_fact(attribute: str, value: Any) -> str:
    text = str(value).strip()
    return normalize_tag(text) if attribute in _TAG_ATTRIBUTES else text.lower()


def _history_facts(
    history_ids: set,
    resolved_ids: set,
    attribute: str,
    is_list: bool,
    get_meta,
) -> set:
    """Attribute values the agent could derive from the history it resolved."""
    facts: set = set()
    for item_id in history_ids & resolved_ids:
        meta = get_meta(item_id) or {}
        raw = meta.get(attribute)
        values = (raw or []) if is_list else ([raw] if raw else [])
        for value in values:
            if value:
                facts.add(_norm_fact(attribute, value))
    return facts


def predicate_evidence(
    spec: ConstraintSpec,
    predictions: List[str],
    trace_evidence: Optional[Dict[str, Any]],
    history_item_ids: Optional[List[str]] = None,
    predicted_spec: Optional[ConstraintSpec] = None,
    get_meta=None,
) -> Optional[Dict[str, Any]]:
    """Three-layer evidence accounting for each active predicate.

    :func:`evidence_coverage` scores the history with one bit -- whether
    ``get_user_history`` was ever called. That only establishes that the agent
    holds the first level of the chain::

        user -> history item ids -> item metadata -> authors -> excluded-author set

    Collapsing the chain hides the distinction the analysis depends on, so this
    reports three layers separately:

    ``source_accessed``
        Was the tool that exposes the source called at all?
    ``entities_resolved``
        What share of the history items were resolved to the metadata the
        predicate is built from?
    ``operationalized``
        Of the gold facts the agent *could* have derived from what it resolved,
        what share actually made it into the predicted spec?

    The third layer is scored only against derivable facts, so an agent is never
    penalised for omitting something it had no way to know. That is what makes
    ``P(spec adequate | evidence complete)`` interpretable: when the first two
    layers saturate and the third does not, the agent is demonstrably holding
    evidence it fails to write down, and better retrieval cannot fix it.

    ``operationalized`` requires both ``predicted_spec`` and ``get_meta``;
    without them the first two layers are still reported.
    """
    if trace_evidence is None:
        return None

    history_ids = {str(i) for i in (history_item_ids or spec.exclude_read_items or [])}
    got_meta = {str(i) for i in (trace_evidence.get("item_meta") or [])}
    has_history = bool(trace_evidence.get("history"))
    history_meta_coverage = (
        len(history_ids & got_meta) / len(history_ids) if history_ids else 1.0
    )
    emitted = [str(i) for i in (predictions or [])]
    emitted_meta_coverage = (
        sum(1 for i in emitted if i in got_meta) / len(emitted) if emitted else 1.0
    )

    layers: Dict[str, Dict[str, Optional[float]]] = {}
    for entry in spec.source_annotated_constraints():
        name = entry["predicate"]
        if name in HISTORY_DERIVED_PREDICATES:
            accessed = 1.0 if has_history else 0.0
            resolved = history_meta_coverage if has_history else 0.0
        elif name == "exclude_read_items":
            accessed = 1.0 if has_history else 0.0
            resolved = accessed  # the id list is the fact; no lookup needed
        elif name in ("target_size", "max_per_author", "genre_composition"):
            accessed = resolved = 1.0  # stated in the request; nothing to retrieve
        else:
            accessed = 1.0 if got_meta or trace_evidence.get("searched") else 0.0
            resolved = emitted_meta_coverage
        layers[name] = {
            "source_accessed": accessed,
            "entities_resolved": resolved,
            "operationalized": _operationalized(
                name, spec, predicted_spec, history_ids, got_meta, get_meta
            ),
        }

    def _layer(key: str, only_history: bool = False) -> Optional[float]:
        values = [
            v[key]
            for k, v in layers.items()
            if v[key] is not None
            and (not only_history or k in HISTORY_DERIVED_PREDICATES)
        ]
        return sum(values) / len(values) if values else None

    history_derived = [k for k in layers if k in HISTORY_DERIVED_PREDICATES]
    return {
        "per_predicate": layers,
        "source_accessed": _layer("source_accessed"),
        "entities_resolved": _layer("entities_resolved"),
        "operationalized": _layer("operationalized"),
        "history_meta_coverage": history_meta_coverage,
        "emitted_meta_coverage": emitted_meta_coverage,
        "history_derived_operationalized": _layer("operationalized", only_history=True),
        "num_history_derived": len(history_derived),
        # Both retrieval layers complete: the agent had the facts in hand, so any
        # remaining failure is downstream of evidence acquisition entirely.
        "evidence_complete": (
            _layer("source_accessed") == 1.0 and _layer("entities_resolved") == 1.0
        ),
    }


def _operationalized(
    name: str,
    gold: ConstraintSpec,
    predicted: Optional[ConstraintSpec],
    history_ids: set,
    resolved_ids: set,
    get_meta,
) -> Optional[float]:
    """Share of derivable gold facts that reached the predicted spec.

    Scored against ``gold_value & derivable`` rather than the full gold value, so
    facts the agent could not have known never count against it. Returns ``None``
    when the predicate is scalar or the inputs needed are unavailable.
    """
    entry = _PREDICATE_ATTRIBUTE.get(name)
    if entry is None or predicted is None or get_meta is None or not history_ids:
        return None
    attribute, is_list = entry
    gold_value = getattr(gold, name, None)
    if not isinstance(gold_value, list) or not gold_value:
        return None  # scalar predicates (e.g. min_new_authors) have no fact set
    derivable = _history_facts(history_ids, resolved_ids, attribute, is_list, get_meta)
    gold_set = {_norm_fact(attribute, v) for v in gold_value}
    target = gold_set & derivable
    if not target:
        return None  # nothing was derivable; layer 2 already records that
    written = {
        _norm_fact(attribute, v) for v in (getattr(predicted, name, None) or [])
    }
    return len(target & written) / len(target)


def tag_failure_stage(
    report: Dict[str, Any],
    spec: ConstraintSpec,
    predictions: List[str],
    trace: Optional[Dict[str, Any]],
    target_size: Optional[int],
    parser_diagnosis: Optional[Dict[str, Any]] = None,
    fact_coverage: Optional[float] = None,
) -> str:
    """Return the pipeline stage most responsible for a task's outcome.

    One of: ``success``, ``execution``, ``understanding``, ``acquisition``,
    ``integration``, ``construction``, ``verification``.
    """
    # Execution: malformed output (wrong size / empty).
    if target_size is not None and len(predictions) != target_size:
        return "execution"
    if not predictions:
        return "execution"

    if report.get("overall_pass"):
        return "success"

    if parser_diagnosis is not None and not parser_diagnosis.get(
        "intent_exact", parser_diagnosis.get("exact", False)
    ):
        return "understanding"

    per_family = report.get("per_family", {})
    failed = [f for f, info in per_family.items() if not info.get("pass", True)]
    if not failed:
        return "success"

    evidence = (trace or {}).get("evidence")
    acquired = _acquired_sources(evidence) if evidence else set()
    tool_calls = (trace or {}).get("tool_calls", {}) or {}

    failed_item = [f for f in failed if f in ITEM_LEVEL_FAMILIES]
    failed_set = [f for f in failed if f in SET_LEVEL_FAMILIES]

    # History / cross-source families that fail without ever reading history
    # -> acquisition failure (never fetched the required evidence).
    history_families = {"cross_source", "novelty", "reawaken", "explore_exploit", "temporal"}
    if any(f in history_families for f in failed) and "user_history" not in acquired:
        return "acquisition"
    if fact_coverage is not None and fact_coverage < 1.0:
        return "acquisition"

    # Called the self-checker but still shipped a violating set -> verification
    # (found the problem, failed to repair).
    if tool_calls.get("check_constraints", 0) > 0:
        return "verification"

    # Only set-level families fail (item evidence used correctly per item) ->
    # construction (global set assembly).
    if failed_set and not failed_item:
        return "construction"

    # Item-level families fail despite having acquired evidence -> integration
    # (evidence available but not correctly applied per item / across sources).
    return "integration"
