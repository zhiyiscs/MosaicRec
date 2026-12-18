"""The domain adapter is what keeps a second catalog from degrading the tasks.

Every check here guards a property that, if it broke, would still produce a
buildable benchmark -- just a much easier one, silently. Those are the failures
worth a test: a candidate pool whose items all share one genre makes every
diversity requirement vacuous without raising anything.
"""

import pytest

from mosaicrec.constraints import evaluate_set, item_satisfies
from mosaicrec.domains import AMAZON, DOMAINS, GOODREADS, get_domain
from mosaicrec.itemmeta import normalize_item, normalize_tag, slugify_tag
from mosaicrec.schema import ConstraintSpec
from mosaicrec.solver import ConstrainedSetSolver


def test_unknown_domain_is_rejected():
    with pytest.raises(KeyError):
        get_domain("librarything")


# -- tag slugs -----------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Test, Measure & Inspect", "test-measure-and-inspect"),
        ("Industrial & Scientific", "industrial-and-scientific"),
        ("Guitar & Bass Accessories", "guitar-and-bass-accessories"),
        ("  Video Games  ", "video-games"),
        ("PC", "pc"),
    ],
)
def test_display_names_become_atomic_slugs(raw, expected):
    assert slugify_tag(raw) == expected


def test_slugs_survive_a_comma_joined_list():
    """A tag with an internal comma would be unrecoverable from a request.

    Several predicates render their value as a comma-joined list, so a tag that
    contains a comma cannot be told apart from two tags.
    """
    tags = [slugify_tag(t) for t in ("Test, Measure & Inspect", "Fasteners")]
    rendered = ", ".join(tags)
    assert [t.strip() for t in rendered.split(",")] == tags


def test_slug_agrees_with_the_comparison_key():
    """Predicates compare on ``normalize_tag``; a slug must already be fixed."""
    for raw in ("Test, Measure & Inspect", "Video Games", "Industrial & Scientific"):
        slug = slugify_tag(raw)
        assert normalize_tag(slug) == slug


# -- canonical genre selection -------------------------------------------
_AMAZON_RAW = {
    "source": "amazon",
    "item_id": "B1",
    "title": "TEKTON 6-Inch Dial Caliper",
    "store": "TEKTON",
    "rating_number": "125",
    "categories": [
        "Industrial & Scientific",
        "Test, Measure & Inspect",
        "Dimensional Measurement",
        "Calipers",
    ],
}


def test_amazon_normalizes_onto_the_shared_view():
    meta = normalize_item(_AMAZON_RAW)
    assert meta["authors"] == ["TEKTON"]  # brand is the cross-source join key
    assert meta["ratings_count"] == 125
    assert meta["year"] is None
    assert meta["genres"][0] == "industrial-and-scientific"


def test_canonical_genre_skips_the_root_of_the_path():
    """The root repeats across a whole pool, so it cannot be the diversity key."""
    meta = normalize_item(_AMAZON_RAW)
    assert meta["primary_genre"] == "dimensional-measurement"


def test_canonical_genre_falls_back_on_a_short_path():
    raw = dict(_AMAZON_RAW, categories=["Video Games"])
    assert normalize_item(raw)["primary_genre"] == "video-games"


def test_the_request_topic_sits_above_the_canonical_genre():
    """Coinciding levels would make every diversity requirement unstatable.

    A request fixes its topic, so if the canonical genre were read at the same
    depth every admissible item would share it and no spread over genres could
    ever be asked for.
    """
    for domain in DOMAINS.values():
        if domain.primary_genre_level or domain.topic_level:
            assert domain.topic_level < domain.primary_genre_level, domain.name


def test_topic_and_canonical_genre_differ_on_a_full_path():
    meta = normalize_item(_AMAZON_RAW)
    topics = AMAZON.topic_vocabulary(meta["genres"])
    assert topics[0] == "test-measure-and-inspect"
    assert meta["primary_genre"] == "dimensional-measurement"
    assert meta["primary_genre"] in topics  # still reachable, just not the topic


def test_a_missing_path_falls_back_to_the_department():
    raw = dict(_AMAZON_RAW, categories=[], main_category="Musical Instruments")
    assert normalize_item(raw)["primary_genre"] == "musical-instruments"


# -- request topics ------------------------------------------------------
def test_flat_taxonomies_keep_every_tag_as_a_topic():
    tags = ["science-fiction", "space-opera"]
    assert GOODREADS.topic_vocabulary(tags) == tags


def test_hierarchical_taxonomies_drop_the_department_as_a_topic():
    tags = ["industrial-and-scientific", "fasteners", "screws"]
    assert AMAZON.topic_vocabulary(tags) == ["fasteners", "screws"]


def test_a_single_tag_stays_available_as_a_topic():
    assert AMAZON.topic_vocabulary(["video-games"]) == ["video-games"]


def test_only_catalogs_with_dates_offer_a_year_window():
    assert GOODREADS.supports_year
    assert not AMAZON.supports_year


def test_candidate_categories_are_distinct():
    """The category is what an agent and the evaluator use to pick vocabulary."""
    categories = [d.candidate_category for d in DOMAINS.values()]
    assert len(categories) == len(set(categories))


# -- the evaluation core stays domain-agnostic ---------------------------
def _amazon_pool():
    """Four products over three mid-level categories and three brands."""
    rows = [
        ("p1", "Acme", ["Industrial & Scientific", "Fasteners", "Screws"], 40),
        ("p2", "Acme", ["Industrial & Scientific", "Fasteners", "Bolts"], 50),
        ("p3", "Bolt Co", ["Industrial & Scientific", "Adhesives", "Glue"], 60),
        ("p4", "Cinch", ["Industrial & Scientific", "Abrasives", "Sanding"], 70),
    ]
    return {
        item_id: normalize_item(
            {
                "source": "amazon",
                "item_id": item_id,
                "title": item_id,
                "store": store,
                "categories": cats,
                "rating_number": pop,
            }
        )
        for item_id, store, cats, pop in rows
    }


def test_set_predicates_read_amazon_metadata_unchanged():
    pool = _amazon_pool()
    spec = ConstraintSpec(
        target_size=3,
        include_genres=["industrial-and-scientific"],
        max_per_author=1,          # one product per brand
        min_distinct_genres=3,     # three mid-level categories
    )
    # p1 and p2 share the brand Acme and the category fasteners, so exactly one
    # of them can appear.
    assert evaluate_set(["p1", "p3", "p4"], pool, spec)["overall_pass"]
    assert not evaluate_set(["p1", "p2", "p3"], pool, spec)["overall_pass"]


def test_the_solver_builds_a_valid_amazon_set():
    pool = _amazon_pool()
    spec = ConstraintSpec(
        target_size=3,
        max_per_author=1,
        min_distinct_genres=3,
        min_long_tail_items=1,
        pop_threshold=45,
    )
    chosen = ConstrainedSetSolver().solve(
        list(pool), spec, pool.get, spec.target_size
    )
    assert chosen is not None
    assert evaluate_set(chosen, pool, spec)["overall_pass"]
    assert all(item_satisfies(pool[i], spec) for i in chosen)
