"""Unit tests for the MosaicRec evaluator."""

from mosaicrec.eval import MosaicRecEvaluator, jaccard


CATALOG = {
    "a": {"item_id": "a", "title": "", "authors": [], "year": 2015, "shelves": [], "genres": ["fantasy"]},
    "b": {"item_id": "b", "title": "", "authors": [], "year": 2016, "shelves": [], "genres": ["fantasy"]},
    "c": {"item_id": "c", "title": "", "authors": [], "year": 2017, "shelves": [], "genres": ["fantasy"]},
    "x": {"item_id": "x", "title": "", "authors": [], "year": 1990, "shelves": [], "genres": ["romance"]},
}


def _meta(i):
    return CATALOG.get(i)


def _example(task_id, preds, positives, constraints=None, modes=None, n=0):
    return {
        "task_id": task_id,
        "predictions": preds,
        "positives": positives,
        "constraints": constraints or {},
        "query_modes": modes or {},
        "num_constraints": n,
    }


def test_jaccard_helper():
    assert jaccard(["a", "b"], {"a", "b"}) == 1.0
    assert jaccard(["a", "b"], {"a"}) == 0.5
    assert jaccard([], set()) == 1.0
    assert jaccard(["a"], set()) == 0.0


def test_fixed_size_reports_jaccard_not_prf():
    ev = MosaicRecEvaluator(get_meta=_meta, open_size=False, bootstrap=50)
    out = ev.evaluate([_example("t1", ["a", "b"], ["a", "c"])])
    q = out["summary"]["quality"]
    assert "jaccard" in q
    assert "set_precision" not in q
    assert "set_recall" not in q
    assert "set_f1" not in q
    assert not any(k.startswith("ndcg") for k in q)


def test_open_size_reports_prf():
    ev = MosaicRecEvaluator(get_meta=_meta, open_size=True, bootstrap=50)
    out = ev.evaluate([_example("t1", ["a", "b", "x"], ["a", "c"])])
    q = out["summary"]["quality"]
    assert "set_precision" in q and "set_recall" in q and "set_f1" in q
    assert q["set_precision"] != q["set_recall"]


def test_confidence_intervals_present_and_ordered():
    ev = MosaicRecEvaluator(get_meta=_meta, bootstrap=200, seed=1)
    examples = [
        _example("t1", ["a", "b"], ["a", "b"]),
        _example("t2", ["a", "x"], ["a", "b"]),
        _example("t3", ["a", "b"], ["a", "b"]),
    ]
    out = ev.evaluate(examples)
    lo, hi = out["summary"]["constraint"]["overall_pass_rate_ci"]
    assert lo <= out["summary"]["constraint"]["overall_pass_rate"] <= hi or lo <= hi
    jlo, jhi = out["summary"]["quality_ci"]["jaccard"]
    assert jlo <= jhi


def test_constraint_satisfaction_headline():
    constraints = {"include_genres": ["fantasy"], "target_size": 2}
    ev = MosaicRecEvaluator(get_meta=_meta, bootstrap=50)
    out = ev.evaluate(
        [
            _example("good", ["a", "b"], ["a", "b"], constraints, n=2),
            _example("bad", ["a", "x"], ["a", "b"], constraints, n=2),
        ]
    )
    cons = out["summary"]["constraint"]
    assert cons["overall_pass_rate"] == 0.5
    assert "preference" in cons["per_family_pass_rate"]
    assert cons["per_family_pass_rate"]["preference"] == 0.5
