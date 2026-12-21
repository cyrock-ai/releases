"""The community layer: detection, summaries, and theme-centric global search.

Mirrors the ``Community*`` records, ``DetectCommunitiesRequest``, ``GlobalSearch*``,
``RefreshCommunitiesResult`` and the memory and natural-language types. This is the GraphRAG surface:
communities are detected over the graph, summarised, and then searched by theme rather than by
similarity to one node.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ._search import RerankOptions

__all__ = [
    "CommunityAssignments",
    "CommunityHierarchy",
    "CommunityMemberSet",
    "CommunityRef",
    "CommunityResult",
    "CommunityStatus",
    "CommunitySummaries",
    "CommunitySummary",
    "DecayResult",
    "DetectCommunitiesRequest",
    "EntityLinkRequest",
    "GetCommunityMembersRequest",
    "GetCommunitySummariesRequest",
    "GlobalSearchRequest",
    "GlobalSearchResult",
    "NlMatch",
    "NlSearchRequest",
    "NlSearchResult",
    "ObserveRequest",
    "ObserveResult",
    "PutCommunitySummaryRequest",
    "RefreshCommunitiesResult",
]


@dataclass(frozen=True)
class CommunityRef:
    """A community, addressed by the level it lives on and its id within that level."""

    level:        int
    community_id: int


@dataclass(frozen=True)
class CommunityResult:
    """One detected community: where it sits in the hierarchy, and optionally who is in it.

    ``member_node_ids`` is empty when the read asked to leave members out (issue #320) - which is the
    default on :meth:`~cyrock_db.client.CyrockDbClient.get_communities` - so empty means "not asked
    for" as often as it means "none".
    """

    id:              int
    level:           int
    parent_id:       int             = 0
    size:            int             = 0
    member_node_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_node_ids", tuple(self.member_node_ids))


@dataclass(frozen=True)
class CommunityHierarchy:
    """Every detected community, the levels they span, and which are stale."""

    communities:       tuple[CommunityResult, ...] = ()
    levels:            int                         = 0
    algorithm:         str                         = ""
    detected_at:       int                         = 0
    stale_communities: tuple[CommunityRef, ...]    = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "communities", tuple(self.communities))
        object.__setattr__(self, "stale_communities", tuple(self.stale_communities))


@dataclass(frozen=True)
class CommunityStatus:
    """Whether communities have been detected, when, and how stale they are."""

    detected:        bool = False
    detected_at:     int  = 0
    stale:           bool = False
    levels:          int  = 0
    community_count: int  = 0
    summary_count:   int  = 0


@dataclass(frozen=True)
class CommunitySummary:
    """A stored summary for one community.

    ``summary_text`` is ``None`` when the summary was stored without text, for example one stored with
    vectors only, as ``CommunitySummary.summaryText()`` is ``null`` in client-java. The wire has no null for
    a plain string and carries such a summary as ``""``; the two are the same state, no report was written,
    so ``summary_text is None`` is the one way to ask whether a community has a report.
    """

    level:        int
    community_id: int
    summary_text: str | None


@dataclass(frozen=True)
class CommunitySummaries:
    """Stored summaries, and whether the read was cut short by its limit."""

    summaries: tuple[CommunitySummary, ...] = ()
    truncated: bool                         = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "summaries", tuple(self.summaries))


@dataclass(frozen=True)
class CommunityMemberSet:
    """The members of one community, and whether the read was cut short by its limit."""

    level:           int
    community_id:    int
    member_node_ids: tuple[int, ...] = ()
    truncated:       bool            = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_node_ids", tuple(self.member_node_ids))


@dataclass(frozen=True)
class CommunityAssignments:
    """Which community each queried node belongs to, at one level."""

    by_node: Mapping[int, int] = field(default_factory=dict)
    levels:  int               = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "by_node", dict(self.by_node))


def _snapshot_community_ids(community_ids: Sequence[int]) -> tuple[int, ...]:
    # Checked here rather than left to protobuf, whose TypeError names neither the field nor the call. The
    # Java records refuse the same input with the same message (issue #573). Snapshotted, as the records
    # copy theirs, so a later change to the caller's list cannot slip a None past the check.
    snapshot = tuple(community_ids)
    if any(each is None for each in snapshot):
        raise ValueError("communityIds must not contain null entries")
    return snapshot


@dataclass(frozen=True)
class GetCommunitySummariesRequest:
    """Which summaries to read: a level, optionally specific communities, and a cap.

    ``limit`` bounds a read of the whole level (empty ``community_ids``) and defaults to
    :attr:`DEFAULT_LIMIT`, as in client-java. The SDK always sends it, so ``0`` is an explicit
    "return nothing" rather than "use the server default". A named read ignores it, since the id list
    is already the bound, but a negative value is refused either way.

    :raises ValueError: if ``community_ids`` contains ``None``.
    """

    DEFAULT_LIMIT: ClassVar[int] = 200
    """Summaries returned by a read of a level when ``limit`` is not given."""
    MAX_LIMIT:     ClassVar[int] = 1000
    """The largest page a caller may ask for, and the longest id list a caller may name."""

    level:         int
    community_ids: Sequence[int] = ()
    limit:         int           = DEFAULT_LIMIT

    def __post_init__(self) -> None:
        object.__setattr__(self, "community_ids", _snapshot_community_ids(self.community_ids))


@dataclass(frozen=True)
class GetCommunityMembersRequest:
    """Which communities' members to read, and how many to return per community.

    ``limit`` bounds the members returned per community and defaults to :attr:`DEFAULT_LIMIT`, as in
    client-java. The SDK always sends it, so ``0`` is an explicit "no members" rather than "use the
    server default".

    :raises ValueError: if ``community_ids`` contains ``None``.
    """

    DEFAULT_LIMIT:   ClassVar[int] = 500
    """Members returned per community when ``limit`` is not given."""
    MAX_LIMIT:       ClassVar[int] = 10_000
    """The largest number of members a caller may ask for per community."""
    MAX_COMMUNITIES: ClassVar[int] = 1_000
    """The longest list of communities a caller may name in one request."""

    level:         int
    community_ids: Sequence[int] = ()
    limit:         int           = DEFAULT_LIMIT

    def __post_init__(self) -> None:
        object.__setattr__(self, "community_ids", _snapshot_community_ids(self.community_ids))


@dataclass(frozen=True)
class DetectCommunitiesRequest:
    """How to run community detection.

    Also the request type for :meth:`~cyrock_db.client.CyrockDbClient.refresh_communities`, which
    re-detects and prunes summaries orphaned by the new hierarchy.

    A zero ``resolution`` or ``max_levels`` takes the server default. A negative or non-finite
    ``resolution`` and a negative ``max_levels`` are rejected, as the Java builder rejects them
    (issue #618).

    :raises ValueError: if ``resolution`` is negative or not finite, or ``max_levels`` is negative
    """

    algorithm:         str           = ""
    resolution:        float         = 0.0
    edge_weight_field: str | None    = None
    edge_types:        Sequence[str] = ()
    max_levels:        int           = 0
    seed:              int           = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.resolution) or self.resolution < 0:
            raise ValueError(f"resolution must be a finite, non-negative number, but was {self.resolution}")
        if self.max_levels < 0:
            raise ValueError(f"max_levels must not be negative, but was {self.max_levels}")


@dataclass(frozen=True)
class PutCommunitySummaryRequest:
    """A summary to store for one community, with optional precomputed vectors.

    ``vectors`` values are rejected when empty, and keys when blank - the same guard
    :class:`~cyrock_db.types.QueryParameters` carries, and for the same reason (issue #383).
    """

    level:        int
    community_id: int
    summary_text: str
    vectors:      Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        checked: dict[str, tuple[float, ...]] = {}
        for name, values in (self.vectors or {}).items():
            if not name or not str(name).strip():
                raise ValueError("community summary vector field name must not be None or blank")
            if values is None or len(values) == 0:
                raise ValueError(f"community summary vector '{name}' must not be None or empty")
            checked[name] = tuple(float(each) for each in values)
        object.__setattr__(self, "vectors", checked)


@dataclass(frozen=True)
class GlobalSearchRequest:
    """Theme-centric search over community summaries at one level.

    ``top_k`` and ``max_members_per_community`` default to client-java's :attr:`DEFAULT_TOP_K` and
    :attr:`DEFAULT_MAX_MEMBERS`. The SDK always sends both, as Java does, so ``0`` is an explicit
    request for no results or no members, not a request for the default.
    """

    DEFAULT_TOP_K:        ClassVar[int] = 10
    """Default number of results, as ``GlobalSearchRequest.DEFAULT_TOP_K`` in client-java."""
    DEFAULT_MAX_MEMBERS:  ClassVar[int] = 100
    """Default cap on member ids per community, as ``GlobalSearchRequest.DEFAULT_MAX_MEMBERS``."""
    DEFAULT_EXPAND_DEPTH: ClassVar[int] = 1
    """Default expansion depth, as ``GlobalSearchRequest.DEFAULT_EXPAND_DEPTH``."""

    query:                     str
    query_vector:              tuple[float, ...] = ()
    level:                     int               = 0
    top_k:                     int               = DEFAULT_TOP_K
    vector_field:              str | None        = None
    include_members:           bool              = False
    max_members_per_community: int               = DEFAULT_MAX_MEMBERS
    expand:                    bool              = False
    expand_depth:              int               = DEFAULT_EXPAND_DEPTH
    rerank:                    RerankOptions     = field(default_factory=RerankOptions.disabled)

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_vector", tuple(float(each) for each in self.query_vector))


@dataclass(frozen=True)
class GlobalSearchResult:
    """One ranked community report."""

    community_id:        int
    level:               int             = 0
    score:               float           = 0.0
    summary_text:        str             = ""
    parent_community_id: int             = 0
    member_node_ids:     tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_node_ids", tuple(self.member_node_ids))


@dataclass(frozen=True)
class RefreshCommunitiesResult:
    """The re-detected hierarchy, and how many orphaned summaries were pruned."""

    hierarchy:         CommunityHierarchy       = field(default_factory=CommunityHierarchy)
    pruned_summaries:  int                      = 0
    stale_communities: tuple[CommunityRef, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "stale_communities", tuple(self.stale_communities))


# ─── Agentic memory ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ObserveRequest:
    """An observation to store, with automatic linking to similar existing memories.

    ``link_field``, ``threshold`` and ``max_links`` are per-call overrides of the graph's auto-link
    configuration. Left as ``None`` they are not sent, and the server uses the graph's own setting - the
    first vector present, its auto-link threshold and its link cap - so an observation made with only
    labels and vectors links as it does over REST. An explicit ``0`` is a different request and is sent
    as such: ``max_links=0`` links nothing, ``threshold=0.0`` links every candidate the index returns.
    """

    labels:    Sequence[str]                       = ()
    vectors:   Mapping[str, Any]                   = field(default_factory=dict)
    link_field: str | None                         = None
    threshold: float | None                        = None
    max_links: int | None                          = None
    metadata:  Mapping[str, Any]                   = field(default_factory=dict)


@dataclass(frozen=True)
class ObserveResult:
    """The stored node, and the edges auto-linking created."""

    node_id:         int
    linked_edge_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "linked_edge_ids", tuple(self.linked_edge_ids))


@dataclass(frozen=True)
class EntityLinkRequest:
    """Link one node to its nearest neighbours above a similarity threshold."""

    field_name: str
    node_id:    int
    threshold:  float
    max_links:  int


@dataclass(frozen=True)
class DecayResult:
    """What pruning stale memories removed."""

    pruned_nodes: int = 0
    pruned_edges: int = 0


# ─── Natural-language search ────────────────────────────────────────────────


@dataclass(frozen=True)
class NlSearchRequest:
    """A plain-language query, embedded server-side."""

    query:        str
    vector_field: str
    max_results:  int
    rerank:       RerankOptions = field(default_factory=RerankOptions.disabled)


@dataclass(frozen=True)
class NlMatch:
    """One natural-language search hit.

    ``external_key`` is the hit's external key, or ``None`` when it has none or the search cannot know it.
    ``vector_field_names`` are the names of the vector fields the matched document holds a vector for, sorted; the
    vectors are never returned. Empty for a graph search and for a document without vectors.
    """

    id:                 int
    score:              float
    metadata:           Mapping[str, Any] = field(default_factory=dict)
    external_key:       str | None        = None
    vector_field_names: tuple[str, ...]   = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "vector_field_names", tuple(sorted(self.vector_field_names)))


@dataclass(frozen=True)
class NlSearchResult:
    """The hits, plus what the query was translated into and how it was classified."""

    matches:          tuple[NlMatch, ...] = ()
    translated_query: str                 = ""
    query_type:       str                 = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "matches", tuple(self.matches))
