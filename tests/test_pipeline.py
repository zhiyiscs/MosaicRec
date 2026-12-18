import importlib.util
import json
import random
from pathlib import Path

from mosaicrec.eval import MosaicRecEvaluator
from mosaicrec.query_gen import MODE_STATED_EXACT, QueryPlan, plan_query, render_query
from mosaicrec.schema import ConstraintSpec
from mosaicrec.solver import ConstrainedSetSolver
from mosaicrec.tool_schemas import dispatch, result_to_content
from mosaicrec.tools import MosaicRecTools

_BUILD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_mosaicrec.py"
_spec = importlib.util.spec_from_file_location("_build_mosaicrec", _BUILD_PATH)
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def _item(item_id, genre="fantasy", author="a", year=2020, pop=10):
    return {
        "item_id": item_id,
        "title": f"{item_id} dragon",
        "authors": [author],
        "year": year,
        "shelves": [genre, "dragon"],
        "genres": [genre],
        "primary_genre": genre,
        "ratings_count": pop,
    }


def test_structured_tool_results_are_never_character_truncated():
    content = result_to_content({"items": ["x" * 1000] * 20}, max_chars=10)
    assert json.loads(content)["items"]
    assert "truncated" not in content


def test_genre_cap_and_new_author_minimum_are_exactly_stated():
    spec = ConstraintSpec(
        target_size=5,
        max_per_genre=2,
        min_new_authors=3,
        read_author_ids=["old"],
    )
    plan = plan_query(spec, "fantasy", False, random.Random(1), p_fuzzy=1.0)
    assert plan.modes["diversity"] == MODE_STATED_EXACT
    query = render_query(spec, "fantasy", plan, random.Random(2))
    assert "2" in query and "canonical main genre" in query
    assert "3" in query and "infer" in query
    assert "majority" not in query


def test_tied_top_history_genre_is_not_inferable():
    index = build.ItemIndex()
    index.top_genres = ["fantasy", "romance"]
    history = [
        _item("h1", "fantasy"),
        _item("h2", "romance"),
    ]
    future = [_item(f"f{i}", "fantasy", author=f"a{i}") for i in range(3)]
    derived = build.derive_constraints(
        history,
        future,
        index,
        random.Random(0),
        3,
        3,
        {
            "cross_source": 0,
            "min_new_authors": 0,
            "exclude_history_genres": 0,
            "require_history_shelves": 0,
            "diversity": 0,
            "novelty": 0,
            "explore_exploit": 0,
            "reawaken": 0,
        },
    )
    assert derived is not None
    assert derived["focus_is_top_genre"] is False


def test_min_new_authors_provenance_is_not_a_hard_item_filter():
    spec = ConstraintSpec(
        target_size=2, min_new_authors=1, read_author_ids=["old"]
    )
    cat = {"old": _item("old", author="old"), "new": _item("new", author="new")}
    out = ConstrainedSetSolver(certify=True).solve(list(cat), spec, cat.get)
    assert set(out) == {"old", "new"}


def test_evaluator_rejects_duplicates_and_out_of_pool_ids():
    cat = {"a": _item("a"), "x": _item("x")}
    ev = MosaicRecEvaluator(get_meta=cat.get, bootstrap=5)
    examples = [
        {
            "task_id": "dup",
            "predictions": ["a", "a"],
            "positives": ["a"],
            "constraints": {"target_size": 2},
            "candidate_list": ["a"],
        },
        {
            "task_id": "pool",
            "predictions": ["a", "x"],
            "positives": ["a"],
            "constraints": {"target_size": 2},
            "candidate_list": ["a"],
        },
    ]
    out = ev.evaluate(examples)
    assert out["summary"]["constraint"]["overall_pass_rate"] == 0.0


def test_exact_solver_returns_empty_on_budget_failure():
    cat = {str(i): _item(str(i), genre="fantasy") for i in range(5)}
    spec = ConstraintSpec(target_size=3, min_distinct_genres=3)
    assert ConstrainedSetSolver(node_budget=1).solve(list(cat), spec, cat.get) == []


def test_candidate_negative_buckets_use_actual_violations():
    cat = {
        "p": _item("p", year=2020),
        "one": _item("one", genre="romance", year=2020),
        "multi": _item("multi", genre="romance", year=1990),
        "valid": _item("valid", year=2021),
    }
    spec = ConstraintSpec(include_genres=["fantasy"], min_publication_year=2000)
    buckets = build.classify_candidate_pool(
        list(cat), {"p"}, spec, cat.get
    )
    assert buckets == {
        "exact_one_violation": ["one"],
        "multi_violation": ["multi"],
        "valid_distractor": ["valid"],
    }


def test_negative_buckets_count_predicates_not_only_families():
    cat = {
        "p": _item("p"),
        "two_preference_failures": _item("x", genre="romance"),
    }
    spec = ConstraintSpec(
        include_genres=["fantasy"],
        exclude_genres=["romance"],
    )
    buckets = build.classify_candidate_pool(
        list(cat), {"p"}, spec, cat.get
    )
    assert buckets["exact_one_violation"] == []
    assert buckets["multi_violation"] == ["two_preference_failures"]


def test_metadata_evidence_counts_only_returned_items():
    class Backend:
        def get_item(self, item_id):
            return None

    tools = MosaicRecTools(Backend())
    assert tools.get_item_metadata(["missing"]) == []
    assert tools.evidence_snapshot()["item_meta"] == []


def test_history_and_metadata_dispatch_are_safely_paginated():
    class Backend:
        def get_item(self, item_id):
            return _item(item_id)

    tools = MosaicRecTools(Backend())
    tools.bind_candidate_pool([str(i) for i in range(12)])
    tools.bind_user_history(
        "u",
        interactions=[
            {"item_id": str(i), "stars": 5, "date": f"2020-01-{i + 1:02d}"}
            for i in range(12)
        ],
    )
    history = dispatch(
        tools,
        "get_user_history",
        {"user_id": "u", "offset": 5, "max_items": 4},
    )
    assert [x["item_id"] for x in history["items"]] == ["5", "6", "7", "8"]
    assert history["has_more"] is True and history["next_offset"] == 9

    metadata = dispatch(
        tools,
        "get_item_metadata",
        {"item_ids": [str(i) for i in range(12)], "offset": 10, "limit": 10},
        tier="standard",
    )
    assert [x["item_id"] for x in metadata["items"]] == ["10", "11"]
    assert metadata["has_more"] is False


def test_builder_defaults_to_canonical_split_dir():
    assert build.DEFAULT_OUT_DIR.as_posix().endswith("data/goodreads")
