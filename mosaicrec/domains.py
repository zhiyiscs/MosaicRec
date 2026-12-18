"""Domain adapters for the MosaicRec benchmark.

MosaicRec's constraint taxonomy, solver, evaluator and soundness checker are
domain-agnostic: they consume the normalized item view from
:mod:`mosaicrec.itemmeta` and never look at raw source fields. What *is*
domain-specific is the vocabulary a request is written in and the way a source's
catalog encodes the join keys behind that vocabulary.

A :class:`Domain` collects both. ``vocab()`` supplies the nouns used by the
phrasing bank, the rule parser and the agent prompts, so one request template
reads naturally as a book request or a product request. ``supports_year``
records that a source simply has no publication date, which deactivates the
temporal window rather than emitting an unsatisfiable predicate.

The registry keys match the ``source`` field of the raw records, so a build is
selected end to end by ``--source``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Domain:
    """Vocabulary and catalog policy for one recommendation domain."""

    name: str
    # ``candidate_category`` is written into every task file and drives the
    # agent-facing prompt noun.
    candidate_category: str

    # --- request vocabulary -------------------------------------------------
    entity: str          # "book"    / "product"
    entities: str        # "books"   / "products"
    consumer: str        # "reader"  / "shopper"
    creator: str         # "author"  / "brand"
    creators: str        # "authors" / "brands"
    tag: str             # "shelf"   / "category"
    tags: str            # "shelves" / "categories"
    consumption: str     # "reading" / "purchase"  (as in "reading history")
    consumed: str        # "read"    / "bought"    (as in "already read")
    status_tag: str      # an example non-topical tag, quoted in inferred prompts

    # --- catalog policy -----------------------------------------------------
    # Sources without a release date cannot carry a publication-year window.
    supports_year: bool = True
    # Index into the category path used as the canonical single genre for
    # set-level reasoning. Sources with a hierarchical taxonomy need a middle
    # level: the root is too coarse to distinguish items in one pool and the
    # leaf is too fine to ever bind a cap.
    primary_genre_level: int = 0
    # Index into the path at which a request names its subject. It has to sit
    # above ``primary_genre_level``: a request fixes its topic, so if the two
    # levels coincided every item satisfying the request would carry the same
    # canonical genre and no diversity requirement could ever be stated.
    topic_level: int = 0

    def topic_vocabulary(self, genres: List[str]) -> List[str]:
        """The tags of one item that may be named as the topic of a request.

        Goodreads already drops its over-generic shelves during normalization,
        so every remaining tag is a usable topic. In a hierarchical taxonomy the
        root of the path plays the same over-generic role: almost every item a
        shopper touched sits under the same department, so it would always win
        the frequency ranking and the resulting request ("recommend products
        tagged industrial-and-scientific") would barely narrow the pool.
        """
        if self.topic_level and len(genres) > self.topic_level:
            return list(genres[self.topic_level:])
        return list(genres)

    def vocab(self) -> Dict[str, str]:
        """Placeholder substitutions for phrasing templates and prompts."""
        return {
            "entity": self.entity,
            "entities": self.entities,
            "consumer": self.consumer,
            "creator": self.creator,
            "creators": self.creators,
            "tag": self.tag,
            "tags": self.tags,
            "consumption": self.consumption,
            "consumed": self.consumed,
            "status_tag": self.status_tag,
        }


GOODREADS = Domain(
    name="goodreads",
    candidate_category="book",
    entity="book",
    entities="books",
    consumer="reader",
    creator="author",
    creators="authors",
    tag="shelf",
    tags="shelves",
    consumption="reading",
    consumed="read",
    status_tag="to-read",
    supports_year=True,
    primary_genre_level=0,
)

AMAZON = Domain(
    name="amazon",
    candidate_category="product",
    entity="product",
    entities="products",
    consumer="shopper",
    creator="brand",
    creators="brands",
    tag="category",
    tags="categories",
    consumption="purchase",
    consumed="bought",
    status_tag="accessories",
    # Amazon product records carry no release date.
    supports_year=False,
    # ``categories`` is an ordered path from department to leaf. A request names
    # its subject one level below the department ("fasteners"), and diversity is
    # judged one level below that ("screws" against "bolts"), so asking for a
    # spread of canonical categories inside a fixed topic is a real requirement.
    primary_genre_level=2,
    topic_level=1,
)

DOMAINS: Dict[str, Domain] = {d.name: d for d in (GOODREADS, AMAZON)}

DEFAULT_DOMAIN = GOODREADS


def get_domain(name: str) -> Domain:
    """Look up a domain by raw-record ``source`` id."""
    try:
        return DOMAINS[name]
    except KeyError:
        raise KeyError(
            f"unknown domain {name!r}; known domains: {sorted(DOMAINS)}"
        ) from None


def domain_for_category(candidate_category: str) -> Domain:
    """Resolve the domain from a task's ``candidate_category`` field.

    Task files record the category rather than the source id, so agents and
    evaluators that only see a task can still recover the request vocabulary.
    """
    for domain in DOMAINS.values():
        if domain.candidate_category == candidate_category:
            return domain
    return DEFAULT_DOMAIN
