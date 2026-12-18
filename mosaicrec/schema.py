"""On-disk schema for MosaicRec tasks, ground truth, and constraints.

A MosaicRec example is stored as three aligned files per index ``i``:

- ``tasks/task_{i}.json``         : agent-facing input (query + candidate pool).
- ``groundtruth/groundtruth_{i}.json`` : positive item set + bookkeeping.
- ``constraints/constraints_{i}.json`` : structured machine-checkable labels.

The task file intentionally embeds the NL ``query`` and the candidate pool but
NOT the structured constraints, so a model only sees natural language. The
constraints file is the hidden label used by the evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

MOSAICREC_TASK_TYPE = "cross_source_recommendation"

# MosaicRec constraint families. The cross-source-join and set-level diversity
# families; the remainder add the cross-source-join and set-level diversity
# families that make "information integration" a measurable, non-SQL-reducible
# capability.
CONSTRAINT_FAMILIES = [
    "preference",      # include/exclude genres (structured catalog)
    "count",           # target_size, max_per_author, genre_composition (policy)
    "temporal",        # publication-year window + already-read items
    "interest",        # include/exclude shelves (semantic metadata)
    "keyword",         # search keyword the item text must match (semantic)
    "cross_source",    # history x catalog join: exclude authors already read
    "diversity",       # set-level anti-homogeneity: per-genre cap + coverage
    "novelty",         # set-level break-out: items in history-external genres
    "explore_exploit", # set-level explore budget alpha
    "reawaken",        # set-level revival of early-but-dormant interests
    "long_tail",       # set-level long-tail supply support
    "budget",          # set-level numeric aggregate: total audience size window
]

# --- source / scope / visibility taxonomy (the three-axis annotation) -----
# Information source each predicate depends on.
SRC_HISTORY = "user_history"
SRC_CATALOG = "structured_catalog"
SRC_SEMANTIC = "semantic_metadata"
SRC_RETRIEVED = "retrieved_evidence"
SRC_POLICY = "context_policy"

# Decision scope.
SCOPE_ITEM = "item_level"
SCOPE_SET = "set_level"
SCOPE_CROSS = "cross_source"  # requires correlating >=2 sources per item

# Per-predicate annotation: predicate field name -> (family, scope, sources).
# ``sources`` with length >= 2 marks a cross-source join.
PREDICATE_META: Dict[str, Dict[str, Any]] = {
    "include_genres":       {"family": "preference", "scope": SCOPE_ITEM,  "sources": [SRC_CATALOG]},
    "exclude_genres":       {"family": "preference", "scope": SCOPE_ITEM,  "sources": [SRC_CATALOG]},
    "include_shelves":      {"family": "interest",   "scope": SCOPE_ITEM,  "sources": [SRC_SEMANTIC]},
    "exclude_shelves":      {"family": "interest",   "scope": SCOPE_ITEM,  "sources": [SRC_SEMANTIC]},
    "min_publication_year": {"family": "temporal",   "scope": SCOPE_ITEM,  "sources": [SRC_CATALOG]},
    "max_publication_year": {"family": "temporal",   "scope": SCOPE_ITEM,  "sources": [SRC_CATALOG]},
    "exclude_read_items":   {"family": "temporal",   "scope": SCOPE_ITEM,  "sources": [SRC_HISTORY]},
    "keyword":              {"family": "keyword",    "scope": SCOPE_ITEM,  "sources": [SRC_SEMANTIC]},
    "exclude_read_authors":    {"family": "cross_source", "scope": SCOPE_CROSS, "sources": [SRC_HISTORY, SRC_CATALOG]},
    "min_new_authors":         {"family": "cross_source", "scope": SCOPE_SET,   "sources": [SRC_HISTORY, SRC_CATALOG]},
    "exclude_history_genres":  {"family": "cross_source", "scope": SCOPE_CROSS, "sources": [SRC_HISTORY, SRC_CATALOG]},
    "require_history_shelves": {"family": "cross_source", "scope": SCOPE_CROSS, "sources": [SRC_HISTORY, SRC_CATALOG]},
    "target_size":          {"family": "count",      "scope": SCOPE_SET,   "sources": [SRC_POLICY]},
    "max_per_author":       {"family": "count",      "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "genre_composition":    {"family": "count",      "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "max_per_genre":        {"family": "diversity",  "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "min_distinct_genres":  {"family": "diversity",  "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "min_novel_items":      {"family": "novelty",    "scope": SCOPE_SET,   "sources": [SRC_HISTORY, SRC_CATALOG]},
    "explore_fraction":     {"family": "explore_exploit", "scope": SCOPE_SET, "sources": [SRC_HISTORY, SRC_CATALOG]},
    "min_forgotten_items":  {"family": "reawaken",   "scope": SCOPE_SET,   "sources": [SRC_HISTORY, SRC_CATALOG]},
    "min_long_tail_items":  {"family": "long_tail",  "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "min_total_ratings":    {"family": "budget",     "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
    "max_total_ratings":    {"family": "budget",     "scope": SCOPE_SET,   "sources": [SRC_CATALOG]},
}

ITEM_LEVEL_FAMILIES = {"preference", "interest", "temporal", "keyword", "cross_source"}
SET_LEVEL_FAMILIES = {
    "count", "diversity", "novelty", "explore_exploit", "reawaken", "long_tail",
    "budget",
}

# Core families have unambiguous, explicitly-stated verifiers and anchor the main
# results table. Extended families (novelty / explore_exploit / reawaken) encode
# history-relative "intent" that is more naturally a soft preference; they are
# reported in the appendix / extended split and, in inferred mode, are best
# treated as soft rather than hard so the benchmark does not itself define the
# user's latent intent.
CORE_FAMILIES = {
    "preference", "count", "temporal", "interest", "keyword",
    "cross_source", "diversity", "long_tail", "budget",
}
EXTENDED_FAMILIES = {"novelty", "explore_exploit", "reawaken"}

# Family -> the primary information source it is anchored in, for the
# source-sliced Family Satisfaction report in evaluation.
FAMILY_SOURCE = {
    "preference": SRC_CATALOG,
    "interest": SRC_SEMANTIC,
    "temporal": SRC_CATALOG,
    "keyword": SRC_SEMANTIC,
    "cross_source": SRC_HISTORY,
    "count": SRC_POLICY,
    "diversity": SRC_CATALOG,
    "novelty": SRC_HISTORY,
    "explore_exploit": SRC_HISTORY,
    "reawaken": SRC_HISTORY,
    "long_tail": SRC_CATALOG,
    "budget": SRC_CATALOG,
}


def _well_typed(field_name: str, value: Any) -> bool:
    """Whether ``value`` is usable as the named predicate's value.

    Driven by the declared annotation so it stays correct as predicates are
    added. Booleans are rejected where a number is expected because ``True``
    would silently become a cap of one.
    """
    annotation = _FIELD_ANNOTATIONS[field_name]
    if annotation.startswith("Dict"):
        return isinstance(value, dict)
    if annotation.startswith("List"):
        return isinstance(value, list)
    if "str" in annotation:
        return isinstance(value, str)
    if isinstance(value, bool):
        return False
    if "float" in annotation:
        return isinstance(value, (int, float))
    return isinstance(value, int)


@dataclass
class ConstraintSpec:
    """Structured, machine-checkable constraints for one MosaicRec task.

    Every field is optional; a task composes 2-4 active families. Item-level
    constraints must hold for *every* recommended item; set-level constraints
    hold for the recommended set as a whole.
    """

    # --- count / set-level ---
    target_size: Optional[int] = None              # exact size of the output set
    max_per_author: Optional[int] = None           # diversity cap per author
    genre_composition: Dict[str, int] = field(default_factory=dict)  # genre -> min count

    # --- temporal (item-level) ---
    min_publication_year: Optional[int] = None
    max_publication_year: Optional[int] = None
    exclude_read_items: List[str] = field(default_factory=list)      # user history item ids

    # --- preference + interest (item-level) ---
    include_genres: List[str] = field(default_factory=list)          # each item matches >=1
    exclude_genres: List[str] = field(default_factory=list)          # no item may match any
    include_shelves: List[str] = field(default_factory=list)         # each item matches >=1
    exclude_shelves: List[str] = field(default_factory=list)

    # --- keyword (item-level) ---
    keyword: Optional[str] = None                  # match in title or shelves

    # --- cross_source (item-level, requires history x catalog join) ---
    exclude_read_authors: List[str] = field(default_factory=list)    # author ids read before
    # --- cross_source: set-level novelty (requires history x catalog join) ---
    min_new_authors: Optional[int] = None          # >= N items from never-read authors
    # Provenance used only to classify authors as previously read for
    # ``min_new_authors``. Unlike ``exclude_read_authors``, this is not an
    # independently enforced item-level exclusion.
    read_author_ids: List[str] = field(default_factory=list)
    # --- cross_source: genre exploration (history-derived genre exclusion) ---
    exclude_history_genres: List[str] = field(default_factory=list)  # genres user already read
    # --- cross_source: shelf affinity (history-derived shelf requirement) ---
    require_history_shelves: List[str] = field(default_factory=list) # items must share >=1 shelf

    # --- diversity (set-level) ---
    max_per_genre: Optional[int] = None            # anti-homogeneity cap per genre
    min_distinct_genres: Optional[int] = None      # coverage: >= N distinct genres

    # --- novelty (set-level, novel relative to user history) ---
    novel_genres: List[str] = field(default_factory=list)            # history-external genres
    min_novel_items: Optional[int] = None          # >= N items hit a novel genre

    # --- explore_exploit (set-level) ---
    explore_fraction: Optional[float] = None       # target alpha: round(alpha*K) novel items

    # --- reawaken (set-level, dormant early interests) ---
    forgotten_genres: List[str] = field(default_factory=list)        # early-liked, recently absent
    min_forgotten_items: Optional[int] = None      # >= N items hit a forgotten genre

    # --- long_tail (set-level) ---
    # --- budget / set-level numeric aggregate ---
    # Every other set-level predicate is checked by counting items that carry a
    # property, which a reader can verify by inspection. These two are checked
    # by summing a per-item quantity and testing a window, so hitting them is a
    # subset-sum rather than a count: an item that helps one bound can push the
    # other out of range, and no ordering of greedy picks is safe.
    min_total_ratings: Optional[int] = None        # sum(ratings_count) >= min
    max_total_ratings: Optional[int] = None        # sum(ratings_count) <= max

    pop_threshold: Optional[int] = None            # ratings_count <= threshold == long tail
    min_long_tail_items: Optional[int] = None      # >= N long-tail items

    def active_families(self) -> List[str]:
        families: List[str] = []
        if self.include_genres or self.exclude_genres:
            families.append("preference")
        if self.target_size is not None or self.max_per_author is not None or self.genre_composition:
            families.append("count")
        if (
            self.min_publication_year is not None
            or self.max_publication_year is not None
            or self.exclude_read_items
        ):
            families.append("temporal")
        if self.include_shelves or self.exclude_shelves:
            families.append("interest")
        if self.keyword:
            families.append("keyword")
        if self.exclude_read_authors or self.min_new_authors is not None or self.exclude_history_genres or self.require_history_shelves:
            families.append("cross_source")
        if self.max_per_genre is not None or self.min_distinct_genres is not None:
            families.append("diversity")
        if self.min_novel_items is not None:
            families.append("novelty")
        if self.explore_fraction is not None:
            families.append("explore_exploit")
        if self.min_forgotten_items is not None:
            families.append("reawaken")
        if self.min_long_tail_items is not None:
            families.append("long_tail")
        if self.min_total_ratings is not None or self.max_total_ratings is not None:
            families.append("budget")
        return families

    def source_annotated_constraints(self) -> List[Dict[str, Any]]:
        """Return one annotated entry per active predicate.

        Each entry: ``{predicate, family, scope, sources, cross_source (bool),
        hardness}``. This is the machine-readable backbone that lets evaluation
        slice by information source and count cross-source joins, turning
        "integration" from a slogan into a measurable quantity.
        """
        out: List[Dict[str, Any]] = []
        data = asdict(self)
        for predicate, meta in PREDICATE_META.items():
            value = data.get(predicate)
            if value in (None, [], {}, ""):
                continue
            sources = meta["sources"]
            out.append(
                {
                    "predicate": predicate,
                    "family": meta["family"],
                    "scope": meta["scope"],
                    "sources": list(sources),
                    "cross_source": len(sources) >= 2,
                    "hardness": "hard",
                }
            )
        return out

    def required_sources(self) -> List[str]:
        """Distinct information sources needed to satisfy this spec."""
        srcs: set = set()
        for entry in self.source_annotated_constraints():
            srcs.update(entry["sources"])
        return sorted(srcs)

    def num_cross_source_joins(self) -> int:
        """Number of predicates that require correlating >= 2 sources."""
        return sum(1 for e in self.source_annotated_constraints() if e["cross_source"])

    def num_set_level_constraints(self) -> int:
        """Number of active set-level constraint families."""
        return sum(1 for f in self.active_families() if f in SET_LEVEL_FAMILIES)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintSpec":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_prediction(
        cls, data: Dict[str, Any]
    ) -> Tuple["ConstraintSpec", List[str]]:
        """Parse a *model-emitted* specification, dropping ill-typed predicates.

        A parser can get a predicate's type wrong and not just its value: we
        have observed a per-creator numeric cap filled with the list of creator
        names it was meant to bound. Such a value denotes no constraint that
        can be checked, and at run time it is what the agent's own verification
        tool rejected, so the executed specification is the well-typed part of
        the emission. The dropped names are returned rather than swallowed, so
        analyses can report how often this happens.

        Gold specifications go through :meth:`from_dict`, which never repairs.
        """
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean: Dict[str, Any] = {}
        dropped: List[str] = []
        for name, value in data.items():
            if name not in known:
                continue
            if value is None or _well_typed(name, value):
                clean[name] = value
            else:
                dropped.append(name)
        return cls(**clean), dropped


_FIELD_ANNOTATIONS: Dict[str, str] = {
    name: f.type for name, f in ConstraintSpec.__dataclass_fields__.items()
}


@dataclass
class TaskRecord:
    """Agent-facing input record (written to ``tasks/task_{i}.json``)."""

    task_id: str
    user_id: str
    query: str
    candidate_category: str
    candidate_list: List[str]
    target_size: int
    type: str = MOSAICREC_TASK_TYPE
    loc: List[int] = field(default_factory=lambda: [-1, -1])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundTruthRecord:
    """Hidden label record (written to ``groundtruth/groundtruth_{i}.json``)."""

    task_id: str
    positive_items: List[str]
    constraint_families: List[str]
    history_size: int
    future_size: int
    # Exact task-time past interactions H_u. This server-side snapshot prevents
    # the history tool from reading held-out future reviews from the backing
    # interaction store. Legacy splits may omit it and use the hidden
    # exclude_read_items allowlist as a safe fallback.
    history_interactions: List[Dict[str, Any]] = field(default_factory=list)
    # Per-family surface mode chosen by the query generator
    # (family -> stated_exact | stated_fuzzy | inferred). Used for difficulty
    # slicing in evaluation; absent on legacy splits.
    query_modes: Dict[str, str] = field(default_factory=dict)
    # Candidate-pool composition counts by negative type (for analysis).
    pool_composition: Dict[str, int] = field(default_factory=dict)
    # Number of active constraint families (convenience for difficulty slicing).
    num_constraints: int = 0
    # --- MosaicRec source-aware task graph + integration bookkeeping ---
    # Per-predicate annotation (predicate/family/scope/sources/cross_source).
    task_graph: List[Dict[str, Any]] = field(default_factory=list)
    # Distinct information sources the task requires.
    required_sources: List[str] = field(default_factory=list)
    # Difficulty axes for the integration-complexity curves.
    num_sources: int = 0
    num_cross_source_joins: int = 0
    num_set_level_constraints: int = 0
    # Soft preferences (behavioral-alignment only; never enter CSR).
    soft_preferences: List[str] = field(default_factory=list)
    # --- behavioral-alignment provenance (to disentangle CSR vs alignment) ---
    # All future high-rated item ids (the observed future set F_u), superset of
    # the constraint-satisfying positive_items.
    future_items: List[str] = field(default_factory=list)
    # |F_u intersect candidate pool| / |F_u|: are future positives reachable?
    future_pos_candidate_coverage: float = 0.0
    # fraction of F_u that satisfies every item-level hard constraint.
    constraint_compatible_future: float = 0.0
    # Construction diagnostics.
    candidate_buckets: Dict[str, List[str]] = field(default_factory=dict)
    set_pressure: Dict[str, Any] = field(default_factory=dict)
    build_version: int = 1
    build_fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_task_record(task: Dict[str, Any]) -> None:
    """Raise ``ValueError`` if a task record is malformed."""
    required = ["task_id", "user_id", "query", "candidate_list", "target_size"]
    for key in required:
        if key not in task:
            raise ValueError(f"task record missing required key: {key}")
    if not isinstance(task["candidate_list"], list) or not task["candidate_list"]:
        raise ValueError("candidate_list must be a non-empty list")
    if len(task["candidate_list"]) != len(set(task["candidate_list"])):
        raise ValueError("candidate_list must contain distinct item ids")
    if not isinstance(task["target_size"], int) or task["target_size"] <= 0:
        raise ValueError("target_size must be a positive integer")


def validate_example(
    task: Dict[str, Any],
    groundtruth: Dict[str, Any],
    constraints: Dict[str, Any],
) -> None:
    """Validate one (task, groundtruth, constraints) triple for consistency."""
    validate_task_record(task)
    positives = groundtruth.get("positive_items", [])
    if not positives:
        raise ValueError("groundtruth must contain at least one positive item")
    if len(positives) != len(set(positives)):
        raise ValueError("positive_items must contain distinct item ids")
    if len(positives) != task["target_size"]:
        raise ValueError("positive_items cardinality must equal target_size")
    cand = set(task["candidate_list"])
    missing = [p for p in positives if p not in cand]
    if missing:
        raise ValueError(f"positive items not present in candidate_list: {missing[:5]}")
    # constraints must be loadable
    ConstraintSpec.from_dict(constraints)
