"""Collection and graph schema definitions.

Mirrors ``VectorFieldDefinition``, ``MetadataFieldDefinition``, ``CollectionDefinition`` and
``GraphDefinition``. The defaulting in :class:`VectorFieldDefinition` is not cosmetic: the Java
constructor resolves the field name first because it names the field in every validation message,
and because an unset name would otherwise reach the server's index-path resolution as a null. Zero
is treated as "unset" for the tuning parameters, matching Java's ``orDefault`` - a proto3 scalar
carries 0 when the sender left it out, so a definition that came off the wire and one built by hand
default alike.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ._enums import Cardinality, MetadataFieldType, SimilarityFunction, VectorCompression

__all__ = [
    "AUTO_ASSIGN_ID",
    "CollectionDefinition",
    "Document",
    "GraphDefinition",
    "MetadataFieldDefinition",
    "UpsertResult",
    "VectorFieldDefinition",
]

DEFAULT_FIELD_NAME         = "vector"
DEFAULT_SIMILARITY_FUNCTION = SimilarityFunction.COSINE
DEFAULT_MAX_DEGREE         = 32
DEFAULT_BEAM_WIDTH         = 200
DEFAULT_NEIGHBOR_OVERFLOW  = 1.2
DEFAULT_ALPHA              = 1.0
DEFAULT_COMPRESSION        = VectorCompression.NONE
MIN_NVQ_DIMENSION          = 11
MIN_SEARCH_BEAM_WIDTH      = 1
MAX_SEARCH_BEAM_WIDTH      = 10_000


def require_search_beam_width(value: int | None, owner: str) -> int | None:
    """Mirrors Java's ``SearchBeamWidth.requireSupported``: ``None`` is fine (unset), else 1 to 10000.

    :raises ValueError: if ``value`` is set and outside ``MIN_SEARCH_BEAM_WIDTH`` to ``MAX_SEARCH_BEAM_WIDTH``
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (
        MIN_SEARCH_BEAM_WIDTH <= value <= MAX_SEARCH_BEAM_WIDTH
    ):
        raise ValueError(
            f"{owner} must be from {MIN_SEARCH_BEAM_WIDTH} to {MAX_SEARCH_BEAM_WIDTH}, was {value}"
        )
    return value


def _describe(parameter: str, requirement: str, value: Any, field_name: str) -> str:
    return f"{parameter} must be {requirement} for vector field '{field_name}', but was {value}"


def _or_default(value: float | None, default: float, parameter: str, field_name: str) -> float:
    """Java's ``orDefault``: None and 0 both mean "unset"; a negative is an error."""
    if value is None or value == 0:
        return default
    if value < 0:
        raise ValueError(_describe(parameter, "positive", value, field_name))
    return value


@dataclass(frozen=True)
class VectorFieldDefinition:
    """One vector field: its dimension, metric, and HNSW tuning.

    ``search_beam_width`` is the beam width of every search on this field, from 1 to 10000; ``None`` leaves it
    to the server default. Unlike ``beam_width``, which shapes the index, it is given per search, so changing
    it never rebuilds the index. A search request's own ``search_beam_width`` takes precedence over it.

    :raises ValueError: if ``search_beam_width`` is set and outside 1 to 10000
    """

    name:                str               = DEFAULT_FIELD_NAME
    dimension:           int               = 0
    similarity_function: SimilarityFunction = DEFAULT_SIMILARITY_FUNCTION
    max_degree:          int               = DEFAULT_MAX_DEGREE
    beam_width:          int               = DEFAULT_BEAM_WIDTH
    neighbor_overflow:   float             = DEFAULT_NEIGHBOR_OVERFLOW
    alpha:               float             = DEFAULT_ALPHA
    embedding_model:     str | None        = None
    eventual_indexing:   bool              = False
    compression:         VectorCompression = DEFAULT_COMPRESSION
    search_beam_width:   int | None        = None

    def __post_init__(self) -> None:
        # Resolved first: it names the field in every message below.
        name = self.name if self.name and self.name.strip() else DEFAULT_FIELD_NAME
        object.__setattr__(self, "name", name)

        if self.dimension is None or self.dimension <= 0:
            raise ValueError(_describe("dimension", "positive", self.dimension, name))

        object.__setattr__(self, "similarity_function", self.similarity_function or DEFAULT_SIMILARITY_FUNCTION)
        object.__setattr__(
            self, "max_degree", int(_or_default(self.max_degree, DEFAULT_MAX_DEGREE, "max_degree", name))
        )
        object.__setattr__(
            self, "beam_width", int(_or_default(self.beam_width, DEFAULT_BEAM_WIDTH, "beam_width", name))
        )
        object.__setattr__(
            self,
            "neighbor_overflow",
            _or_default(self.neighbor_overflow, DEFAULT_NEIGHBOR_OVERFLOW, "neighbor_overflow", name),
        )
        object.__setattr__(self, "alpha", _or_default(self.alpha, DEFAULT_ALPHA, "alpha", name))
        object.__setattr__(self, "eventual_indexing", bool(self.eventual_indexing))

        compression = self.compression or DEFAULT_COMPRESSION
        if compression is VectorCompression.NVQ and self.dimension < MIN_NVQ_DIMENSION:
            raise ValueError(
                _describe(
                    f"compression {VectorCompression.NVQ.value}",
                    f"applied to a dimension of at least {MIN_NVQ_DIMENSION}, below which a quantized "
                    "vector is no smaller than a full-precision one",
                    self.dimension,
                    name,
                )
            )
        object.__setattr__(self, "compression", compression)
        require_search_beam_width(self.search_beam_width, f"search_beam_width of vector field '{name}'")


@dataclass(frozen=True)
class MetadataFieldDefinition:
    """One metadata field: its type, index cardinality, and whether it is full-text, unique or indexed.

    ``indexed`` says whether the field gets a metadata index (#1899). ``None`` leaves it undeclared:
    the server keeps the indexing an existing field has and gives a new field the default, indexed
    unless it is a full-text field that is not unique. A field without an index is still filterable;
    its filters are evaluated per entity. A unique field needs its index.

    ``cardinality`` is **required**, and that is a small, deliberate divergence. Java declares it
    nullable and then encodes it with ``cardinality().name()``, which throws on null - so it is
    required there too, just later and less clearly. Sending an absent one as the empty string is
    what a proto3 string does by default, and the server answers
    ``No enum constant ai.cyrock.db.data.Cardinality.`` - a message that says nothing about which
    field or why.

    There is no sensible default to pick on the caller's behalf: cardinality chooses the index, HIGH
    giving a binary index for range and equality lookups and LOW a bitmap. Guessing would quietly
    decide the performance characteristics of somebody's field.
    """

    name:        str
    type:        MetadataFieldType
    cardinality: Cardinality
    fulltext:    bool = False
    unique:      bool = False
    indexed:     bool | None = None

    def __post_init__(self) -> None:
        if self.cardinality is None:
            raise ValueError(
                f"cardinality is required for metadata field '{self.name}': HIGH indexes for range "
                f"and equality lookups, LOW uses a bitmap"
            )
        object.__setattr__(self, "fulltext", bool(self.fulltext))
        object.__setattr__(self, "unique",   bool(self.unique))
        if self.indexed is not None:
            object.__setattr__(self, "indexed", bool(self.indexed))


@dataclass(frozen=True)
class CollectionDefinition:
    """A collection's schema: its vector fields and its metadata fields."""

    id:              str | None                          = None
    name:            str | None                          = None
    vector_fields:   tuple[VectorFieldDefinition, ...]   = ()
    metadata_fields: tuple[MetadataFieldDefinition, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector_fields",   tuple(self.vector_fields or ()))
        object.__setattr__(self, "metadata_fields", tuple(self.metadata_fields or ()))

    def default_vector_field(self) -> VectorFieldDefinition | None:
        """The field named ``vector``, or the only field if there is exactly one. Otherwise None."""
        if not self.vector_fields:
            return None
        for candidate in self.vector_fields:
            if candidate.name == DEFAULT_FIELD_NAME:
                return candidate
        return self.vector_fields[0] if len(self.vector_fields) == 1 else None

    def fulltext_fields(self) -> tuple[MetadataFieldDefinition, ...]:
        return tuple(candidate for candidate in self.metadata_fields if candidate.fulltext)

    def evolve(self, **changes: Any) -> CollectionDefinition:
        """A copy with the named fields changed.

        The counterpart of Java's ``Builder.from(definition)``, which exists so that rebuilding a
        definition to change one field cannot silently drop a field added to the type later. A
        dataclass gets that for free; this names it so the two SDKs read alike.
        """
        return replace(self, **changes)


@dataclass(frozen=True)
class GraphDefinition:
    """A graph's schema, plus its branch lineage when it is a fork.

    ``enable_temporal_tracking`` and ``auto_link_threshold`` default to what client-java's
    ``GraphDefinition.Builder`` and the server default them to - tracking on and a 0.85 threshold - so a
    graph created from Python behaves like one created from Java. The SDK always sends both, as Java
    does, so an explicit ``auto_link_threshold=0.0`` turns auto-linking off.
    """

    id:                       str | None                          = None
    name:                     str | None                          = None
    node_vector_fields:       tuple[VectorFieldDefinition, ...]   = ()
    node_metadata_fields:     tuple[MetadataFieldDefinition, ...] = ()
    edge_metadata_fields:     tuple[MetadataFieldDefinition, ...] = ()
    enable_temporal_tracking: bool                                = True
    auto_link_threshold:      float                               = 0.85
    parent_graph_id:          str | None                          = None
    forked_at:                int                                 = 0
    branch_name:              str | None                          = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_vector_fields",   tuple(self.node_vector_fields or ()))
        object.__setattr__(self, "node_metadata_fields", tuple(self.node_metadata_fields or ()))
        object.__setattr__(self, "edge_metadata_fields", tuple(self.edge_metadata_fields or ()))

    def is_branch(self) -> bool:
        return bool(self.parent_graph_id)

    def evolve(self, **changes: Any) -> GraphDefinition:
        """A copy with the named fields changed. See :meth:`CollectionDefinition.evolve`."""
        return replace(self, **changes)



AUTO_ASSIGN_ID = -1
"""Passed as a document or node id to ask the store to assign one."""


@dataclass(frozen=True)
class Document:
    """A document: its id, optional application key, vectors and metadata.

    ``id`` is :data:`AUTO_ASSIGN_ID` to let the store choose one. Note that ``0`` is a real id -
    GigaMap numbers from zero, so document 0 is the first document of every store - which is why the
    sentinel is -1 and not 0, and why the request protos mark the id ``optional`` rather than reading
    an absent value as zero.

    ``vector_field_names`` are the names of the vector fields the document holds a vector for, sorted, also when a
    read left ``vectors`` empty: it tells a document with an embedding from one without. A document built without
    names reports the fields of its own ``vectors``. The server never reads the names from a write. The counterpart
    of Java's ``Document.vectorFieldNames()``.
    """

    id:                 int                              = AUTO_ASSIGN_ID
    vectors:            Mapping[str, tuple[float, ...]]  = field(default_factory=dict)
    metadata:           Mapping[str, Any]                = field(default_factory=dict)
    external_key:       str | None                       = None
    vector_field_names: tuple[str, ...]                  = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "vectors", {
            name: tuple(float(each) for each in values) for name, values in (self.vectors or {}).items()
        })
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        object.__setattr__(self, "vector_field_names", tuple(sorted(self.vector_field_names or self.vectors)))

    @staticmethod
    def with_vector(
        vector:   Sequence[float],
        metadata: Mapping[str, Any] | None = None,
        id:       int = AUTO_ASSIGN_ID,  # noqa: A002 - mirrors the Java parameter name
    ) -> Document:
        """A document with a single vector on the default field, the common case.

        The counterpart of Java's ``Document(long, float[], Map)`` convenience constructor.
        """
        return Document(id=id, vectors={DEFAULT_FIELD_NAME: tuple(vector)}, metadata=metadata or {})


@dataclass(frozen=True)
class UpsertResult:
    """The outcome of an upsert addressed by external key: the id, and whether it was created.

    ``created`` is ``False`` when an existing document was updated, which is what makes re-ingest by
    a stable key idempotent and observably so.

    Java declares this as a record nested inside ``CyrockDbClient``. Python has no equivalent idiom
    and both facades need it, so it lives here with the other domain records - a difference of
    location, not of surface.
    """

    id:      int
    created: bool
