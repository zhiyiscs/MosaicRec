"""Unit tests for the constrained set solver."""

from mosaicrec.constraints import evaluate_set
from mosaicrec.schema import ConstraintSpec
from mosaicrec.solver import ConstrainedSetSolver


def _item(item_id, genres=None, year=2015, authors=None, ratings_count=1000):
    return {
        "item_id": item_id,
        "title": "",
        "authors": authors or [],
        "year": year,
        "shelves": [],
        "genres": genres or [],
        "primary_genre": (genres or [None])[0],
        "ratings_count": ratings_count,
    }


def _make_catalog(items):
    return {it["item_id"]: it for it in items}


def test_solver_satisfies_item_and_set_level():
    cat = _make_catalog([
        _item("a", ["fantasy"], authors=["x"]),
        _item("b", ["fantasy"], authors=["y"]),
        _item("c", ["scifi"], authors=["z"]),
        _item("bad", ["romance"], authors=["w"]),
    ])
    spec = ConstraintSpec(
        include_genres=["fantasy", "scifi"],
        target_size=3,
        max_per_author=1,
    )
    solver = ConstrainedSetSolver()
    out = solver.solve(list(cat), spec, cat.get, 3)
    assert len(out) == 3
    assert "bad" not in out
    assert evaluate_set(out, cat, spec)["overall_pass"] is True


def test_solver_meets_diversity_and_novelty():
    cat = _make_catalog([
        _item("a", ["fantasy"], authors=["x"]),
        _item("b", ["scifi"], authors=["y"]),
        _item("c", ["horror"], authors=["z"]),
        _item("d", ["horror"], authors=["w"]),
        _item("e", ["fantasy"], authors=["v"]),
    ])
    spec = ConstraintSpec(
        target_size=3,
        max_per_genre=1,
        min_distinct_genres=3,
        novel_genres=["horror"],
        min_novel_items=1,
    )
    solver = ConstrainedSetSolver()
    out = solver.solve(list(cat), spec, cat.get, 3)
    report = evaluate_set(out, cat, spec)
    assert report["overall_pass"] is True
    assert len(out) == 3


def test_solver_infeasible_returns_best_effort_without_crash():
    cat = _make_catalog([_item("a", ["fantasy"]), _item("b", ["fantasy"])])
    spec = ConstraintSpec(include_genres=["fantasy"], target_size=5)
    solver = ConstrainedSetSolver()
    out = solver.solve(list(cat), spec, cat.get, 5)
    assert isinstance(out, list)
    assert len(out) <= 5


def test_solver_min_new_authors():
    cat = _make_catalog([
        _item("a", ["fantasy"], authors=["new1"]),
        _item("b", ["fantasy"], authors=["new2"]),
        _item("c", ["fantasy"], authors=["old1"]),
        _item("d", ["fantasy"], authors=["new3"]),
    ])
    spec = ConstraintSpec(
        target_size=3,
        exclude_read_authors=["old1"],
        min_new_authors=2,
    )
    solver = ConstrainedSetSolver()
    out = solver.solve(list(cat), spec, cat.get, 3)
    report = evaluate_set(out, cat, spec)
    assert report["overall_pass"] is True
