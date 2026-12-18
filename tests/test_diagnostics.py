"""Tests for integration diagnostics: evidence coverage + failure staging."""

from mosaicrec.diagnostics import (
    evidence_coverage,
    predicate_evidence,
    tag_failure_stage,
)
from mosaicrec.schema import ConstraintSpec

# Two history items by different authors; the agent may or may not resolve both.
_HISTORY_META = {
    "h1": {
        "authors": ["Ann Rice"],
        "primary_genre": "horror",
        "genres": ["horror", "gothic"],
        "shelves": ["owned"],
    },
    "h2": {
        "authors": ["Bo Chen"],
        "primary_genre": "scifi",
        "genres": ["scifi", "space-opera"],
        "shelves": ["tbr"],
    },
}


def _meta(item_id):
    return _HISTORY_META.get(item_id)


def test_genre_exclusion_is_scored_against_primary_genres():
    """``exclude_history_genres`` ranks primary genres, not the full tag list.

    "gothic" appears in h1's ``genres`` but is not any item's primary genre, so
    it is not derivable and must not count towards the denominator.
    """
    gold = ConstraintSpec(
        target_size=2,
        exclude_read_items=["h1", "h2"],
        exclude_history_genres=["horror", "gothic"],
    )
    predicted = ConstraintSpec(target_size=2, exclude_history_genres=["Horror"])
    ev = predicate_evidence(
        gold,
        ["c1", "c2"],
        {"history": True, "item_meta": ["h1", "h2"], "searched": False},
        ["h1", "h2"],
        predicted_spec=predicted,
        get_meta=_meta,
    )
    # Only "horror" was derivable, and the agent named it (case-insensitively).
    assert ev["per_predicate"]["exclude_history_genres"]["operationalized"] == 1.0


def test_shelf_affinity_is_scored_against_topical_tags():
    gold = ConstraintSpec(
        target_size=2,
        exclude_read_items=["h1", "h2"],
        require_history_shelves=["gothic", "space-opera"],
    )
    predicted = ConstraintSpec(target_size=2, require_history_shelves=["space opera"])
    ev = predicate_evidence(
        gold,
        ["c1", "c2"],
        {"history": True, "item_meta": ["h1", "h2"], "searched": False},
        ["h1", "h2"],
        predicted_spec=predicted,
        get_meta=_meta,
    )
    # Both tags were derivable from ``genres``; the agent wrote one of them, and
    # the space/hyphen difference is absorbed by tag normalization.
    assert ev["per_predicate"]["require_history_shelves"]["operationalized"] == 0.5


def test_predicate_evidence_separates_resolution_from_operationalization():
    gold = ConstraintSpec(
        target_size=2,
        exclude_read_items=["h1", "h2"],
        exclude_read_authors=["Ann Rice", "Bo Chen"],
    )
    # Resolved both history items, but only wrote one author into the spec.
    predicted = ConstraintSpec(target_size=2, exclude_read_authors=["Ann Rice"])
    ev = predicate_evidence(
        gold,
        ["c1", "c2"],
        {"history": True, "item_meta": ["h1", "h2"], "searched": False},
        ["h1", "h2"],
        predicted_spec=predicted,
        get_meta=_meta,
    )
    layers = ev["per_predicate"]["exclude_read_authors"]
    assert layers["source_accessed"] == 1.0
    assert layers["entities_resolved"] == 1.0
    # Held both derivable authors, operationalized one of them.
    assert layers["operationalized"] == 0.5
    assert ev["evidence_complete"] is True


def test_predicate_evidence_does_not_penalise_underivable_facts():
    gold = ConstraintSpec(
        target_size=2,
        exclude_read_items=["h1", "h2"],
        exclude_read_authors=["Ann Rice", "Bo Chen"],
    )
    # Only h1 was resolved, so only "Ann Rice" was ever derivable; naming it is
    # full operationalization even though the gold list has two authors.
    predicted = ConstraintSpec(target_size=2, exclude_read_authors=["Ann Rice"])
    ev = predicate_evidence(
        gold,
        ["c1"],
        {"history": True, "item_meta": ["h1"], "searched": False},
        ["h1", "h2"],
        predicted_spec=predicted,
        get_meta=_meta,
    )
    layers = ev["per_predicate"]["exclude_read_authors"]
    assert layers["entities_resolved"] == 0.5
    assert layers["operationalized"] == 1.0
    assert ev["evidence_complete"] is False


def test_predicate_evidence_history_never_read():
    gold = ConstraintSpec(target_size=2, exclude_read_authors=["Ann Rice"])
    ev = predicate_evidence(
        gold,
        ["c1"],
        {"history": False, "item_meta": [], "searched": False},
        ["h1", "h2"],
        predicted_spec=ConstraintSpec(target_size=2),
        get_meta=_meta,
    )
    layers = ev["per_predicate"]["exclude_read_authors"]
    assert layers["source_accessed"] == 0.0
    assert layers["entities_resolved"] == 0.0
    # Nothing was derivable, so operationalization is undefined rather than zero.
    assert layers["operationalized"] is None


def test_predicate_evidence_without_predicted_spec_still_reports_layers():
    gold = ConstraintSpec(target_size=2, exclude_read_authors=["Ann Rice"])
    ev = predicate_evidence(
        gold,
        ["c1"],
        {"history": True, "item_meta": ["h1"], "searched": False},
        ["h1"],
    )
    assert ev["per_predicate"]["exclude_read_authors"]["entities_resolved"] == 1.0
    assert ev["operationalized"] is None


def test_evidence_coverage_history_and_metadata():
    req = ["user_history", "structured_catalog", "context_policy"]
    # acquired history + metadata -> full coverage of acquirable sources
    ev = {"history": True, "item_meta": ["x"], "searched": False}
    assert evidence_coverage(req, ev) == 1.0
    # missing history -> partial
    ev2 = {"history": False, "item_meta": ["x"], "searched": False}
    assert evidence_coverage(req, ev2) == 0.5
    # no trajectory -> None
    assert evidence_coverage(req, None) is None


def test_failure_stage_execution_on_wrong_size():
    spec = ConstraintSpec(target_size=3, include_genres=["fantasy"])
    report = {"overall_pass": False, "per_family": {"preference": {"pass": False}}, "active_families": ["preference", "count"]}
    assert tag_failure_stage(report, spec, ["a", "b"], None, 3) == "execution"


def test_failure_stage_acquisition_when_history_not_read():
    spec = ConstraintSpec(exclude_read_authors=["a1"], target_size=2)
    report = {"overall_pass": False, "per_family": {"cross_source": {"pass": False}}, "active_families": ["cross_source"]}
    trace = {"evidence": {"history": False, "item_meta": [], "searched": False}, "tool_calls": {}}
    assert tag_failure_stage(report, spec, ["a", "b"], trace, 2) == "acquisition"


def test_failure_stage_construction_when_only_set_level_fails():
    spec = ConstraintSpec(target_size=3, max_per_genre=1)
    report = {"overall_pass": False, "per_family": {"diversity": {"pass": False}}, "active_families": ["count", "diversity"]}
    trace = {"evidence": {"history": True, "item_meta": ["a"], "searched": True}, "tool_calls": {}}
    assert tag_failure_stage(report, spec, ["a", "b", "c"], trace, 3) == "construction"


def test_failure_stage_verification_when_checked_but_failed():
    spec = ConstraintSpec(target_size=3, max_per_genre=1)
    report = {"overall_pass": False, "per_family": {"diversity": {"pass": False}}, "active_families": ["count", "diversity"]}
    trace = {"evidence": {"history": True, "item_meta": ["a"], "searched": True}, "tool_calls": {"check_constraints": 1}}
    assert tag_failure_stage(report, spec, ["a", "b", "c"], trace, 3) == "verification"


def test_failure_stage_success():
    spec = ConstraintSpec(target_size=2, include_genres=["fantasy"])
    report = {"overall_pass": True, "per_family": {"preference": {"pass": True}}, "active_families": ["preference", "count"]}
    assert tag_failure_stage(report, spec, ["a", "b"], None, 2) == "success"
