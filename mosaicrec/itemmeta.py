"""Normalization helpers for raw Goodreads item / review records.

The raw AgentRecBench Goodreads records are messy (numbers stored as strings,
tags stored as ``popular_shelves`` lists, dates in ``ctime``-with-timezone
format). Every other MosaicRec module consumes the normalized views produced
here so the rest of the codebase never has to special-case raw fields.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

# Shelves that describe reading status / ownership rather than topical genre.
# They are excluded when we want a "genre" or "interest" view of an item.
NON_GENRE_SHELVES = {
    "to-read",
    "currently-reading",
    "read",
    "owned",
    "owned-books",
    "books-i-own",
    "i-own",
    "my-books",
    "my-library",
    "library",
    "default",
    "favorites",
    "favourites",
    "favorite",
    "wish-list",
    "wishlist",
    "to-buy",
    "have",
    "unread",
    "abandoned",
    "did-not-finish",
    "dnf",
    "kindle",
    "ebook",
    "ebooks",
    "audiobook",
    "audiobooks",
    "audio",
    "general",
    "all",
    "books",
    "novels",
    "fiction",  # too generic to be a useful interest point on its own
}

GOODREADS_DATE_FORMAT = "%a %b %d %H:%M:%S %z %Y"
YELP_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def normalize_tag(value: Any) -> str:
    """Fold a genre / shelf slug to a comparison key.

    Goodreads shelf names arrive as hyphenated slugs (``science-fiction``,
    ``young-adult``), but an agent writing a spec from what it read in a tool
    result often spells the same tag with a space or an underscore. Those are
    the same tag, and scoring them as different predicates measures
    transcription style rather than whether the agent understood the request.
    """
    slug = str(value).strip().lower().replace("_", "-").replace(" ", "-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def parse_goodreads_date(value: Optional[str]) -> Optional[datetime]:
    """Parse a Goodreads ``date_added`` / ``date_updated`` string.

    Returns a timezone-aware ``datetime`` or ``None`` when unparseable/empty.
    """
    if not value:
        return None
    try:
        return datetime.strptime(value, GOODREADS_DATE_FORMAT)
    except (ValueError, TypeError):
        return None


def parse_review_date(review: Dict[str, Any]) -> Optional[datetime]:
    """Source-aware review timestamp parser.

    Handles Goodreads (ctime string), Amazon (epoch milliseconds ``timestamp``)
    and Yelp (``YYYY-MM-DD HH:MM:SS`` ``date``). Returns a timezone-aware
    ``datetime`` or ``None``.
    """
    from datetime import timezone

    # Amazon: epoch milliseconds.
    ts = review.get("timestamp")
    if ts is not None:
        try:
            return datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc)
        except (ValueError, TypeError, OSError):
            pass
    # Goodreads: ctime-with-tz string.
    gr = parse_goodreads_date(review.get("date_added"))
    if gr is not None:
        return gr
    # Yelp: ISO-ish string.
    raw = review.get("date")
    if raw:
        try:
            return datetime.strptime(str(raw), YELP_DATE_FORMAT).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass
    return None


def review_date_string(review: Dict[str, Any]) -> Optional[str]:
    """Return a stable original date string for a review, across sources."""
    if review.get("date_added"):
        return review.get("date_added")
    if review.get("date"):
        return str(review.get("date"))
    if review.get("timestamp") is not None:
        return str(review.get("timestamp"))
    return None


def _to_int(value: Any) -> Optional[int]:
    try:
        if value is None or value == "":
            return None
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def _to_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def extract_shelves(raw_item: Dict[str, Any], top_n: int = 20) -> List[str]:
    """Return the most popular shelves (lowercased) for an item.

    ``popular_shelves`` is a list of ``{"count": "N", "name": "shelf"}`` already
    ordered by popularity in the source data; we keep that order.
    """
    shelves = raw_item.get("popular_shelves") or []
    names: List[str] = []
    for entry in shelves:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip().lower()
        if name:
            names.append(name)
        if len(names) >= top_n:
            break
    return names


def genre_shelves(shelves: List[str]) -> List[str]:
    """Filter status/ownership shelves out, keeping topical genre shelves."""
    return [s for s in shelves if s not in NON_GENRE_SHELVES]


def extract_authors(raw_item: Dict[str, Any]) -> List[str]:
    authors = raw_item.get("authors") or []
    ids: List[str] = []
    for entry in authors:
        if isinstance(entry, dict):
            aid = str(entry.get("author_id", "")).strip()
            if aid:
                ids.append(aid)
    return ids


def slugify_tag(value: Any) -> str:
    """Render a free-text category name as a Goodreads-style slug.

    Goodreads ships tags already slugified (``science-fiction``), but Amazon and
    Yelp categories are display strings that may contain spaces, ampersands and
    commas -- ``Test, Measure & Inspect``. Left verbatim, an internal comma is
    indistinguishable from the separator when several tags are listed in one
    request, so a parser cannot recover the intended set. Folding them to the
    same slug convention keeps tags atomic and lets one tag vocabulary serve
    every domain.
    """
    import re

    s = str(value).strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def _as_genre_list(value: Any) -> List[str]:
    """Coerce a categories field (list or comma string) to slugified genres."""
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = [p for p in value.split(",")]
    else:
        items = []
    out = []
    for it in items:
        s = slugify_tag(it)
        if s:
            out.append(s)
    return out


def category_path_genre(genres: List[str], level: int) -> Optional[str]:
    """Pick the canonical genre from an ordered category path.

    Sources such as Amazon store ``categories`` as a path ordered from
    department to leaf. The root repeats across nearly every item drawn from one
    reader's neighbourhood, so using it would leave a candidate pool with about
    three distinct genres and no cap or coverage requirement could bind. The
    leaf is close to unique per item, so every such requirement would be free.
    ``level`` selects the intermediate depth that matches the granularity of a
    flat tag list, clamped for short paths.
    """
    if not genres:
        return None
    return genres[min(level, len(genres) - 1)]


def _normalize_amazon(raw: Dict[str, Any]) -> Dict[str, Any]:
    from .domains import AMAZON

    genres = _as_genre_list(raw.get("categories"))
    if not genres and raw.get("main_category"):
        genres = [slugify_tag(raw["main_category"])]
    store = (raw.get("store") or raw.get("author") or "").strip()
    return {
        "item_id": raw.get("item_id"),
        "title": (raw.get("title") or "").strip(),
        "authors": [store] if store else [],  # brand/store == the "author" join key
        "year": None,  # amazon has no publication year
        "shelves": genres,
        "genres": genres,
        "primary_genre": category_path_genre(genres, AMAZON.primary_genre_level),
        "average_rating": _to_float(raw.get("average_rating")),
        "ratings_count": _to_int(raw.get("rating_number")) or 0,
        "is_series": False,
        "source": "amazon",
    }


def _normalize_yelp(raw: Dict[str, Any]) -> Dict[str, Any]:
    genres = _as_genre_list(raw.get("categories"))
    city = slugify_tag(raw.get("city") or "")
    return {
        "item_id": raw.get("item_id"),
        "title": (raw.get("name") or "").strip(),
        "authors": [f"city:{city}"] if city else [],  # locale as the grouping key
        "year": None,
        "shelves": genres,
        "genres": genres,
        "primary_genre": genres[0] if genres else None,
        "average_rating": _to_float(raw.get("stars")),
        "ratings_count": _to_int(raw.get("review_count")) or 0,
        "is_series": False,
        "source": "yelp",
    }


def normalize_item(raw_item: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize a raw item record into the common MosaicRec item view.

    Source-aware: Goodreads (books), Amazon (products) and Yelp (businesses) map
    to the same schema (item_id / title / authors / year / genres / primary_genre
    / ratings_count). ``authors`` is the cross-source grouping key per source
    (author id, brand/store, or locale). Returns ``None`` when input is empty.
    """
    if not raw_item:
        return None
    source = raw_item.get("source", "goodreads")
    if source == "amazon":
        return _normalize_amazon(raw_item)
    if source == "yelp":
        return _normalize_yelp(raw_item)
    shelves = extract_shelves(raw_item)
    genres = genre_shelves(shelves)
    return {
        "item_id": raw_item.get("item_id"),
        "title": (raw_item.get("title") or raw_item.get("title_without_series") or "").strip(),
        "authors": extract_authors(raw_item),
        "year": _to_int(raw_item.get("publication_year")),
        "shelves": shelves,
        "genres": genres,
        # The single most-popular topical shelf, used as the canonical genre for
        # set-level diversity / novelty / reawaken reasoning (raw ``genres`` is a
        # long, noisy tag list unsuitable for coverage / cap semantics).
        "primary_genre": genres[0] if genres else None,
        "average_rating": _to_float(raw_item.get("average_rating")),
        "ratings_count": _to_int(raw_item.get("ratings_count")) or 0,
        "is_series": bool(raw_item.get("series")),
        "source": raw_item.get("source", "goodreads"),
    }


def title_keywords(title: str, min_len: int = 4) -> List[str]:
    """Tokenize a title into lowercase alphabetic keywords."""
    import re

    tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", title.lower())
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "into", "your",
        "book", "novel", "story", "tale", "tales", "edition", "vol", "part",
        "series", "complete", "collection", "guide",
    }
    return [t for t in tokens if len(t) >= min_len and t not in stop]
