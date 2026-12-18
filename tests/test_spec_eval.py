"""Tests for strict versus intent-level constraint parsing metrics."""

from mosaicrec.schema import ConstraintSpec
from mosaicrec.spec_eval import SpecEvaluator, compare_spec_pair


def test_history_subset_is_intent_match_but_not_strict_match():
    gold = {
        "target_size": 3,
        "exclude_read_items": ["a", "b", "c"],
    }
    predicted = {
        "target_size": 3,
        "exclude_read_items": ["a"],
    }

    diagnosis = compare_spec_pair(gold, predicted)

    assert diagnosis["exact"] is False
    assert diagnosis["intent_exact"] is True
    assert diagnosis["predicate_recall"] == 1.0
    assert diagnosis["strict_value_mismatches"] == ["exclude_read_items"]


def test_extra_predicate_fails_both_exact_metrics():
    gold = {"target_size": 2}
    predicted = {"target_size": 2, "max_publication_year": 2020}

    diagnosis = compare_spec_pair(gold, predicted)

    assert diagnosis["exact"] is False
    assert diagnosis["intent_exact"] is False
    assert diagnosis["extra_predicates"] == ["max_publication_year"]


def test_ill_typed_predicted_value_is_a_mismatch_and_not_an_error():
    # Observed in the wild: a parser filled the numeric per-creator cap with
    # the list of creator names it was meant to bound.
    gold = {"target_size": 3, "max_per_author": 2}
    predicted = {"target_size": 3, "max_per_author": ["Acme", "Globex"]}

    diagnosis = compare_spec_pair(gold, predicted)

    assert diagnosis["exact"] is False
    assert diagnosis["intent_exact"] is False
    assert "max_per_author" in diagnosis["strict_value_mismatches"]


def test_from_prediction_drops_ill_typed_predicates_and_names_them():
    spec, dropped = ConstraintSpec.from_prediction(
        {
            "target_size": 3,
            "max_per_author": ["Acme"],
            "explore_fraction": True,
            "include_genres": ["scifi"],
            "keyword": "detective",
        }
    )

    assert dropped == ["max_per_author", "explore_fraction"]
    assert spec.max_per_author is None and spec.explore_fraction is None
    assert spec.target_size == 3
    assert spec.include_genres == ["scifi"]
    assert spec.keyword == "detective"


def test_from_prediction_leaves_well_typed_specifications_alone():
    data = {
        "target_size": 4,
        "max_per_genre": 2,
        "explore_fraction": 0.25,
        "genre_composition": {"scifi": 2},
        "exclude_read_items": ["a"],
    }

    spec, dropped = ConstraintSpec.from_prediction(data)

    assert dropped == []
    assert spec == ConstraintSpec.from_dict(data)


def test_spec_evaluator_reports_strict_and_intent_exact_separately():
    result = SpecEvaluator().evaluate(
        [
            {
                "gold": {
                    "target_size": 3,
                    "exclude_read_items": ["a", "b"],
                },
                "predicted": {
                    "target_size": 3,
                    "exclude_read_items": ["a"],
                },
            }
        ]
    )

    assert result["exact_spec_match"] == 0.0
    assert result["intent_exact_spec_match"] == 1.0
