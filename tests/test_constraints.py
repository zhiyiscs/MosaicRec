"""Unit tests for the machine-checkable constraint validators."""

from mosaicrec.constraints import evaluate_set, item_level_violations, item_satisfies
from mosaicrec.schema import ConstraintSpec


def _item(item_id, genres=None, shelves=None, title="", year=None, authors=None, ratings_count=1000):
    return {
        "item_id": item_id,
        "title": title,
        "authors": authors or [],
        "year": year,
        "shelves": shelves or [],
        "genres": genres or [],
        "ratings_count": ratings_count,
    }


def test_preference_include_and_exclude():
    spec = ConstraintSpec(include_genres=["fantasy"], exclude_genres=["romance"])
    good = _item("a", genres=["fantasy", "adventure"])
    missing_include = _item("b", genres=["adventure"])
    has_exclude = _item("c", genres=["fantasy", "romance"])
    assert item_satisfies(good, spec)
    assert "preference" in item_level_violations(missing_include, spec)
    assert "preference" in item_level_violations(has_exclude, spec)


def test_interest_shelves():
    spec = ConstraintSpec(include_shelves=["space-opera"])
    assert item_satisfies(_item("a", shelves=["space-opera"]), spec)
    assert "interest" in item_level_violations(_item("b", shelves=["cozy"]), spec)


def test_temporal_year_and_read():
    spec = ConstraintSpec(min_publication_year=2010, exclude_read_items=["old1"])
    assert item_satisfies(_item("a", year=2015), spec)
    assert "temporal" in item_level_violations(_item("b", year=2000), spec)
    assert "temporal" in item_level_violations(_item("old1", year=2015), spec)
    assert "temporal" in item_level_violations(_item("c", year=None), spec)


def test_keyword_in_title_or_shelf():
    spec = ConstraintSpec(keyword="dragon")
    assert item_satisfies(_item("a", title="The Last Dragon"), spec)
    assert item_satisfies(_item("b", shelves=["dragons-and-magic"]), spec)
    assert "keyword" in item_level_violations(_item("c", title="Quiet Lake"), spec)


def test_missing_item_violates_all_item_level_families():
    spec = ConstraintSpec(
        include_genres=["fantasy"], min_publication_year=2010, keyword="dragon"
    )
    v = item_level_violations(None, spec)
    assert set(v) == {"preference", "temporal", "keyword"}


def test_set_level_count_target_size():
    spec = ConstraintSpec(target_size=3)
    meta = {i: _item(i) for i in ["a", "b", "c"]}
    report = evaluate_set(["a", "b", "c"], meta, spec)
    assert report["per_family"]["count"]["pass"] is True
    report_short = evaluate_set(["a", "b"], meta, spec)
    assert report_short["per_family"]["count"]["pass"] is False


def test_set_level_max_per_author():
    spec = ConstraintSpec(max_per_author=1)
    meta = {
        "a": _item("a", authors=["x"]),
        "b": _item("b", authors=["x"]),
        "c": _item("c", authors=["y"]),
    }
    report = evaluate_set(["a", "b", "c"], meta, spec)
    assert report["per_family"]["count"]["pass"] is False
    report_ok = evaluate_set(["a", "c"], meta, spec)
    assert report_ok["per_family"]["count"]["pass"] is True


def test_set_level_genre_composition():
    spec = ConstraintSpec(genre_composition={"fantasy": 2})
    meta = {
        "a": _item("a", genres=["fantasy"]),
        "b": _item("b", genres=["fantasy"]),
        "c": _item("c", genres=["scifi"]),
    }
    assert evaluate_set(["a", "b", "c"], meta, spec)["per_family"]["count"]["pass"] is True
    assert evaluate_set(["a", "c"], meta, spec)["per_family"]["count"]["pass"] is False


def test_cross_source_exclude_read_authors():
    spec = ConstraintSpec(exclude_read_authors=["a1", "a2"])
    ok = _item("x", authors=["a3"])
    bad = _item("y", authors=["a1"])
    assert item_satisfies(ok, spec)
    assert "cross_source" in item_level_violations(bad, spec)
    assert "cross_source" in item_level_violations(None, spec)


def test_cross_source_enters_per_family_and_overall_pass():
    spec = ConstraintSpec(exclude_read_authors=["a1"], target_size=2)
    meta = {"x": _item("x", authors=["a3"]), "y": _item("y", authors=["a1"])}
    report = evaluate_set(["x", "y"], meta, spec)
    assert "cross_source" in report["per_family"]
    assert report["per_family"]["cross_source"]["pass"] is False
    assert report["overall_pass"] is False
    clean = evaluate_set(["x"], {"x": _item("x", authors=["a3"])}, ConstraintSpec(exclude_read_authors=["a1"]))
    assert clean["per_family"]["cross_source"]["pass"] is True


def test_cross_source_min_new_authors():
    spec = ConstraintSpec(exclude_read_authors=["a1"], min_new_authors=2)
    meta = {
        "x": _item("x", authors=["a2"]),
        "y": _item("y", authors=["a3"]),
        "z": _item("z", authors=["a1"]),
    }
    report = evaluate_set(["x", "y", "z"], meta, spec)
    assert report["per_family"]["cross_source"]["pass"] is True

    report_fail = evaluate_set(["x", "z"], meta, spec)
    assert report_fail["per_family"]["cross_source"]["pass"] is False


def test_cross_source_exclude_history_genres():
    spec = ConstraintSpec(exclude_history_genres=["romance"])
    ok = _item("a", genres=["fantasy"])
    bad = _item("b", genres=["romance", "drama"])
    assert item_satisfies(ok, spec)
    assert "cross_source" in item_level_violations(bad, spec)


def test_cross_source_require_history_shelves():
    spec = ConstraintSpec(require_history_shelves=["space-opera", "hard-sci-fi"])
    ok = _item("a", shelves=["space-opera", "adventure"])
    bad = _item("b", shelves=["cozy-mystery"])
    assert item_satisfies(ok, spec)
    assert "cross_source" in item_level_violations(bad, spec)


def test_diversity_cap_and_coverage():
    spec = ConstraintSpec(max_per_genre=1, min_distinct_genres=3)
    meta = {
        "a": _item("a", genres=["fantasy"]),
        "b": _item("b", genres=["scifi"]),
        "c": _item("c", genres=["mystery"]),
    }
    assert evaluate_set(["a", "b", "c"], meta, spec)["per_family"]["diversity"]["pass"] is True
    meta2 = {"a": _item("a", genres=["fantasy"]), "b": _item("b", genres=["fantasy"]), "c": _item("c", genres=["scifi"])}
    r = evaluate_set(["a", "b", "c"], meta2, spec)
    assert r["per_family"]["diversity"]["pass"] is False


def test_novelty_and_explore():
    spec = ConstraintSpec(novel_genres=["horror"], min_novel_items=1)
    meta = {"a": _item("a", genres=["horror"]), "b": _item("b", genres=["fantasy"])}
    assert evaluate_set(["a", "b"], meta, spec)["per_family"]["novelty"]["pass"] is True
    assert evaluate_set(["b"], meta, spec)["per_family"]["novelty"]["pass"] is False

    spec_e = ConstraintSpec(novel_genres=["horror"], explore_fraction=0.5)
    assert evaluate_set(["a", "b"], meta, spec_e)["per_family"]["explore_exploit"]["pass"] is True


def test_reawaken_and_long_tail():
    spec = ConstraintSpec(forgotten_genres=["western"], min_forgotten_items=1)
    meta = {"a": _item("a", genres=["western"]), "b": _item("b", genres=["fantasy"])}
    assert evaluate_set(["a", "b"], meta, spec)["per_family"]["reawaken"]["pass"] is True

    spec_lt = ConstraintSpec(pop_threshold=100, min_long_tail_items=1)
    meta_lt = {"a": _item("a", ratings_count=50), "b": _item("b", ratings_count=5000)}
    assert evaluate_set(["a", "b"], meta_lt, spec_lt)["per_family"]["long_tail"]["pass"] is True
    assert evaluate_set(["b"], meta_lt, spec_lt)["per_family"]["long_tail"]["pass"] is False


def test_source_annotation_and_join_counts():
    spec = ConstraintSpec(
        include_genres=["fantasy"],
        exclude_read_authors=["a1"],
        min_novel_items=1,
        novel_genres=["horror"],
        target_size=5,
    )
    ann = spec.source_annotated_constraints()
    joins = [e for e in ann if e["cross_source"]]
    assert spec.num_cross_source_joins() == len(joins) >= 2
    assert "user_history" in spec.required_sources()
    assert spec.num_set_level_constraints() >= 2


def test_evaluate_set_overall_and_violation_rate():
    spec = ConstraintSpec(include_genres=["fantasy"], target_size=2)
    meta = {
        "a": _item("a", genres=["fantasy"]),
        "bad": _item("bad", genres=["romance"]),
    }
    report = evaluate_set(["a", "bad"], meta, spec)
    assert report["overall_pass"] is False
    assert report["item_violation_rate"] == 0.5
    assert "bad" in report["violations_by_item"]
