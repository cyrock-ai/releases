"""Search requests and their results.

Mirrors ``SearchRequest``, ``MultiVectorSearchRequest``, ``HybridSearchRequest``, ``RerankOptions``
and ``Match``.

**On precision.** Vectors and fusion weights are 32-bit floats on the wire, while a Python
``float`` is a double. A weight of ``0.7`` therefore reaches the server as ``0.699999988``, and a
vector read back is the float32 rounding of what was sent. This is the wire format rather than a
client choice - the Java client narrows identically, its ``float[]`` being 32-bit already - but it is
worth knowing before comparing a returned vector against the one you sent.

**On ``max_results``.** The proto marks it ``optional`` so that an omitted value can select the
server default while an explicit ``<= 0`` returns nothing (issue #438). These request types make it
required and always send it, which is what the Java client does - its ``maxResults`` is a primitive
``int`` with no unset state. Asking for the server default is therefore not expressible from either
SDK; that is parity, not an oversight, and changing it is a change to both.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._definitions import Document, require_search_beam_width
from ._enums import FusionStrategy
from ._filter_parameters import copy_filter_parameters

__all__ = [
    "HybridSearchRequest",
    "Match",
    "MultiVectorSearchRequest",
    "RerankOptions",
    "SearchRequest",
    "TextQuery",
    "VectorQuery",
]

DEFAULT_CANDIDATE_MULTIPLIER = 4
MIN_DEFAULT_CANDIDATES       = 50
MAX_DEFAULT_CANDIDATES       = 200
MAX_CANDIDATES               = 10_000


@dataclass(frozen=True)
class RerankOptions:
    """Second-pass re-ranking over the candidate pool a search returns."""

    enabled:    bool       = False
    model:      str | None = None
    field:      str | None = None
    candidates: int        = 0
    query:      str | None = None

    @staticmethod
    def disabled() -> RerankOptions:
        return RerankOptions()

    def candidate_pool(self, top_n: int) -> int:
        """The pool to fetch before re-ranking: the explicit count, or one derived from ``top_n``.

        An explicit count above ``MAX_CANDIDATES`` (10,000, the search result ceiling) is clamped to it.
        """
        if self.candidates > 0:
            return min(self.candidates, MAX_CANDIDATES)
        derived = max(top_n * DEFAULT_CANDIDATE_MULTIPLIER, MIN_DEFAULT_CANDIDATES)
        return min(derived, MAX_DEFAULT_CANDIDATES)


@dataclass(frozen=True)
class VectorQuery:
    """One vector leg of a multi-vector or hybrid search, with its fusion weight."""

    field_name: str
    vector:     tuple[float, ...]
    weight:     float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", tuple(float(each) for each in self.vector))


@dataclass(frozen=True)
class TextQuery:
    """One full-text leg of a hybrid search, with its fusion weight.

    The query is a Lucene query evaluated against ``text_field_name`` only. The server refuses, as an
    invalid argument, a query that names another field (``other:value``), the match-all ``*:*`` and a
    query that is not valid Lucene syntax.
    """

    text_field_name: str
    query:           str
    weight:          float = 1.0


@dataclass(frozen=True)
class SearchRequest:
    """Vector similarity search over one field.

    The query is either a precomputed ``vector`` or ``query_text`` embedded server-side with the
    field's configured model - the same server-side embedding the write path uses. Exactly one is
    set: pass an empty ``vector`` with a ``query_text`` to search by text.

    ``filter`` is a CyQL metadata expression. Never format untrusted input into it: reference such values
    as ``$name`` and bind them in ``filter_parameters``, where each is compared as a literal.

    ``include_vectors`` is off by default: the matched documents then carry no vectors, which saves
    collecting and transferring them. Set it when you read each match's vectors.

    ``search_beam_width`` is the beam width of this search, from 1 to 10000: a wider beam finds more of the
    true nearest neighbours in dense data, at a higher cost. ``None`` uses the vector field's own
    ``search_beam_width``, else the server default. It takes precedence over both.

    :raises ValueError: if ``search_beam_width`` is set and outside 1 to 10000
    """

    vector_field:      str
    vector:            tuple[float, ...]
    max_results:       int
    filter:            str | None        = None
    rerank:            RerankOptions     = field(default_factory=RerankOptions.disabled)
    query_text:        str | None        = None
    filter_parameters: Mapping[str, Any] = field(default_factory=dict)
    include_vectors:   bool              = False
    search_beam_width: int | None        = None

    def __post_init__(self) -> None:
        require_search_beam_width(self.search_beam_width, "search_beam_width")
        object.__setattr__(self, "vector", tuple(float(each) for each in self.vector))
        object.__setattr__(self, "filter_parameters", copy_filter_parameters(self.filter_parameters))
        if (len(self.vector) > 0) == (self.query_text is not None):
            raise ValueError("exactly one of vector or query_text is required")
        # The server treats empty text as absent and rejects it, so fail fast rather than sending a
        # request the transport will refuse.
        if self.query_text == "":
            raise ValueError("query_text must not be empty")


@dataclass(frozen=True)
class MultiVectorSearchRequest:
    """Search several vector fields at once, fusing the result lists.

    ``filter`` is a CyQL metadata expression. Never format untrusted input into it: reference such values
    as ``$name`` and bind them in ``filter_parameters``, where each is compared as a literal.

    ``include_vectors`` is off by default: the matched documents then carry no vectors, which saves
    collecting and transferring them. Set it when you read each match's vectors.

    ``rerank`` runs an optional second-stage cross-encoder over the fused results; it is off by default.

    ``search_beam_width`` is the beam width of this search, from 1 to 10000: a wider beam finds more of the
    true nearest neighbours in dense data, at a higher cost. ``None`` uses the vector field's own
    ``search_beam_width``, else the server default. It takes precedence over both.

    :raises ValueError: if ``search_beam_width`` is set and outside 1 to 10000
    """

    queries:           tuple[VectorQuery, ...]
    max_results:       int
    fusion:            FusionStrategy    = FusionStrategy.RRF
    filter:            str | None        = None
    filter_parameters: Mapping[str, Any] = field(default_factory=dict)
    include_vectors:   bool              = False
    rerank:            RerankOptions     = field(default_factory=RerankOptions.disabled)
    search_beam_width: int | None        = None

    def __post_init__(self) -> None:
        require_search_beam_width(self.search_beam_width, "search_beam_width")
        object.__setattr__(self, "queries", tuple(self.queries))
        object.__setattr__(self, "filter_parameters", copy_filter_parameters(self.filter_parameters))


@dataclass(frozen=True)
class HybridSearchRequest:
    """Search vector fields and full-text fields together, fusing the result lists.

    ``filter`` is a CyQL metadata expression. Never format untrusted input into it: reference such values
    as ``$name`` and bind them in ``filter_parameters``, where each is compared as a literal.

    ``include_vectors`` is off by default: the matched documents then carry no vectors, which saves
    collecting and transferring them. Set it when you read each match's vectors.

    ``rerank`` runs an optional second-stage cross-encoder over the fused results; it is off by default.

    ``search_beam_width`` is the beam width of this search, from 1 to 10000: a wider beam finds more of the
    true nearest neighbours in dense data, at a higher cost. ``None`` uses the vector field's own
    ``search_beam_width``, else the server default. It takes precedence over both.

    :raises ValueError: if ``search_beam_width`` is set and outside 1 to 10000
    """

    vector_queries:    tuple[VectorQuery, ...] = ()
    text_queries:      tuple[TextQuery, ...]   = ()
    max_results:       int                     = 10
    fusion:            FusionStrategy          = FusionStrategy.RRF
    filter:            str | None              = None
    filter_parameters: Mapping[str, Any]       = field(default_factory=dict)
    include_vectors:   bool                    = False
    rerank:            RerankOptions           = field(default_factory=RerankOptions.disabled)
    search_beam_width: int | None              = None

    def __post_init__(self) -> None:
        require_search_beam_width(self.search_beam_width, "search_beam_width")
        object.__setattr__(self, "vector_queries",    tuple(self.vector_queries))
        object.__setattr__(self, "text_queries",      tuple(self.text_queries))
        object.__setattr__(self, "filter_parameters", copy_filter_parameters(self.filter_parameters))


@dataclass(frozen=True)
class Match:
    """One search hit: the document, and the score it matched with."""

    score:    float
    document: Document
