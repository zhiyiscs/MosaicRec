import itertools
import random

from mosaicrec.constraints import evaluate_set
from mosaicrec.schema import ConstraintSpec
from mosaicrec.semantic_adequacy import SemanticAdequacyChecker


def _items():
    return {
        "i0": {"item_id": "i0", "authors": ["a"], "genres": ["g0"], "primary_genre": "g0",
               "shelves": ["s0"], "year": 2018, "title": "red moon", "ratings_count": 5},
        "i1": {"item_id": "i1", "authors": ["a"], "genres": ["g1"], "primary_genre": "g1",
               "shelves": ["s1"], "year": 2020, "title": "blue sun", "ratings_count": 50},
        "i2": {"item_id": "i2", "authors": ["b"], "genres": ["g0"], "primary_genre": "g0",
               "shelves": ["s1"], "year": 2010, "title": "green moon", "ratings_count": 10},
        "i3": {"item_id": "i3", "authors": ["c"], "genres": ["g2"], "primary_genre": "g2",
               "shelves": ["s2"], "year": 2022, "title": "red star", "ratings_count": 100},
        "i4": {"item_id": "i4", "authors": ["d"], "genres": ["g1"], "primary_genre": "g1",
               "shelves": ["s0"], "year": 2015, "title": "black star", "ratings_count": 1},
        "i5": {"item_id": "i5", "authors": ["e"], "genres": ["g2"], "primary_genre": "g2",
               "shelves": ["s2"], "year": 2000, "title": "white moon", "ratings_count": 25},
        "i6": {"item_id": "i6", "authors": ["f"], "genres": ["g3"], "primary_genre": "g3",
               "shelves": ["s3"], "year": 2024, "title": "silver sun", "ratings_count": 3},
    }


def _passes(chosen, items, spec):
    return evaluate_set(
        list(chosen), {i: items[i] for i in chosen}, spec, candidate_list=list(items)
    )["overall_pass"]


def _solutions(items, spec):
    k = spec.target_size if spec.target_size is not None else 5
    return [
        list(s)
        for s in itertools.combinations(items, k)
        if _passes(s, items, spec)
    ]


def _random_spec(rng):
    spec = ConstraintSpec(target_size=3)
    if rng.random() < 0.5:
        spec.include_genres = [rng.choice(["g0", "g1", "g2"])]
    if rng.random() < 0.4:
        spec.exclude_genres = [rng.choice(["g0", "g1", "g2", "g3"])]
    if rng.random() < 0.3:
        spec.include_shelves = [rng.choice(["s0", "s1", "s2"])]
    if rng.random() < 0.3:
        spec.min_publication_year = rng.choice([2005, 2015, 2020])
    if rng.random() < 0.2:
        spec.keyword = rng.choice(["moon", "sun", "star"])
    if rng.random() < 0.6:
        spec.max_per_author = rng.choice([1, 2])
    if rng.random() < 0.4:
        spec.max_per_genre = rng.choice([1, 2])
    if rng.random() < 0.4:
        spec.min_distinct_genres = rng.choice([2, 3])
    if rng.random() < 0.3:
        spec.genre_composition = {rng.choice(["g0", "g1", "g2"]): 1}
    if rng.random() < 0.3:
        spec.min_new_authors = rng.choice([1, 2])
        spec.read_author_ids = [rng.choice(["a", "b", "c"])]
    if rng.random() < 0.3:
        spec.pop_threshold = rng.choice([3, 10, 30])
        spec.min_long_tail_items = rng.choice([1, 2])
    return spec


def test_soundness_matches_brute_force_over_random_small_instances():
    items = _items()
    checker = SemanticAdequacyChecker(list(items), items.get)
    rng = random.Random(7)

    for _ in range(200):
        pred = _random_spec(rng)
        gold = _random_spec(rng)
        pred_solutions = _solutions(items, pred)
        expected_satisfiable = bool(pred_solutions)
        expected_sound = expected_satisfiable and all(
            _passes(s, items, gold) for s in pred_solutions
        )

        result = checker.check_soundness(pred, gold)
        assert result.satisfiable == expected_satisfiable
        assert result.sound == expected_sound
        if result.counterexample:
            assert _passes(result.counterexample, items, pred)
            assert not _passes(result.counterexample, items, gold)


def test_equivalence_requires_both_implications():
    items = _items()
    checker = SemanticAdequacyChecker(list(items), items.get)
    broad = ConstraintSpec(target_size=3, max_per_author=2)
    narrow = ConstraintSpec(
        target_size=3, max_per_author=1, min_distinct_genres=3
    )

    narrow_to_broad, broad_to_narrow = checker.check_equivalence(narrow, broad)
    assert narrow_to_broad.sound
    assert not broad_to_narrow.sound
    assert broad_to_narrow.counterexample


def test_repeated_author_ids_match_evaluator_counting():
    items = _items()
    items["i0"]["authors"] = ["a", "a"]
    checker = SemanticAdequacyChecker(list(items), items.get)
    capped = ConstraintSpec(target_size=3, max_per_author=1)
    uncapped = ConstraintSpec(target_size=3)

    assert checker.check_soundness(capped, uncapped).sound
    reverse = checker.check_soundness(uncapped, capped)
    assert not reverse.sound
    assert reverse.counterexample
