"""Domain type -> proto request message. Pure, no I/O.

The other layer both facades share, matching ``client-java``'s ``ProtoRequests``. Every request the
client sends is built here, so the two facades cannot disagree about what a call looks like on the
wire - only about how they wait for the answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._label_filters import to_label_expression
from ._proto import cyrock_db_backup_pb2 as backup_pb2
from ._proto import cyrock_db_data_pb2 as data_pb2
from ._proto import cyrock_db_graph_pb2 as graph_pb2
from ._proto import cyrock_db_nlsearch_pb2 as nlsearch_pb2
from ._proto import cyrock_db_platform_pb2 as platform_pb2
from ._text_guard import guarded
from ._values_codec import to_struct
from .types import (
    AddEdgeOp,
    AddEdgeRequest,
    AddNodeOp,
    CollectionDefinition,
    CollectionOperation,
    DetectCommunitiesRequest,
    Document,
    EndpointKey,
    EndpointNodeId,
    EndpointOperationIndex,
    EntityLinkRequest,
    GetCommunityMembersRequest,
    GetCommunitySummariesRequest,
    GlobalSearchRequest,
    GraphDefinition,
    GraphOperation,
    GraphRecallRequest,
    GraphSearchExpansionRequest,
    HybridSearchRequest,
    ListNodesRequest,
    MetadataFieldDefinition,
    MultiVectorSearchRequest,
    NeighborsRequest,
    NewApiKeyRequest,
    NlSearchRequest,
    ObserveRequest,
    PutCommunitySummaryRequest,
    QueryParameters,
    ReasoningChainRequest,
    RemoveDocumentOp,
    RemoveEdgeOp,
    RemoveNodeOp,
    RerankOptions,
    SearchRequest,
    SearchSimilarRequest,
    Text,
    TraverseRequest,
    UpdateEdgeMetadataOp,
    UpdateNodeMetadataOp,
    UpdateNodeOp,
    UpdateNodeRequest,
    UpdateVectorOp,
    UpdateWeightOp,
    UpsertDocumentOp,
    UpsertKeyOp,
    UpsertNodeOp,
    UpsertNodeRequest,
    Vector,
    VectorFieldDefinition,
    VectorInput,
)

__all__ = [
    "collection_id_request",
    "create_collection",
    "create_graph",
    "delete_document",
    "get_document_by_id",
    "get_document_by_key",
    "graph_id_request",
    "list_documents",
    "list_for_project",
    "remove_document_by_key",
    "upsert_document",
    "upsert_document_by_key",
    "hybrid_search",
    "multi_search",
    "search",
    "upsert_documents_batch",
    "vector_field_proto",
]


@guarded
def vector_field_proto(value: VectorInput | Sequence[float] | None) -> Any:
    """Encodes one vector field: a precomputed embedding, or text for the server to embed.

    ``VectorFieldProto`` carries either ``values`` or ``text``, which is exactly the
    ``Vector | Text`` split. A bare sequence of floats is accepted too, because ``Document.vectors``
    holds plain embeddings rather than ``VectorInput``.

    ``None`` (or an empty sequence) encodes a field with neither: on a document write the server reads
    it as a request to remove that field's vector. A field a write does not name keeps its vector.
    """
    if value is None:
        return data_pb2.VectorFieldProto()
    if isinstance(value, Text):
        return data_pb2.VectorFieldProto(text=value.text)
    if isinstance(value, Vector):
        return data_pb2.VectorFieldProto(values=list(value.values))
    return data_pb2.VectorFieldProto(values=[float(each) for each in value])


def _vector_map(vectors: Mapping[str, Any] | None) -> dict[str, Any]:
    return {name: vector_field_proto(value) for name, value in (vectors or {}).items()}


@guarded
def upsert_document(
    collection_id: str,
    document_id:   int,
    vectors:       Mapping[str, VectorInput | Sequence[float] | None] | None,
    metadata:      Mapping[str, Any] | None,
    external_key:  str | None = None,
) -> Any:
    """Builds a single-document upsert.

    The id is sent as given, negative values included. The server reads any negative id as
    "assign me one" and a non-negative one as the document to replace; the field carries presence so
    that an absent id is distinguishable from an explicit ``0``, which addresses document 0 - GigaMap
    numbers from zero, so that is a real document. Sending -1 rather than omitting the field is what
    the Java client does, and the two spellings mean the same thing to the server.
    """
    request = data_pb2.UpsertDocumentRequest(collection_id=collection_id, id=document_id)
    for name, value in _vector_map(vectors).items():
        request.vectors[name].CopyFrom(value)
    if metadata is not None:
        request.metadata.CopyFrom(to_struct(metadata))
    if external_key is not None:
        request.external_key = external_key
    return request


@guarded
def upsert_documents_batch(collection_id: str, documents: Sequence[Document]) -> Any:
    """Builds a batch upsert, one ``UpsertDocumentRequest`` per document."""
    batch = data_pb2.UpsertDocumentsBatchRequest(collection_id=collection_id)
    for document in documents:
        batch.documents.append(
            upsert_document(
                collection_id,
                document.id,
                document.vectors,
                document.metadata,
                document.external_key,
            )
        )
    return batch


@guarded
def get_document_by_id(collection_id: str, document_id: int, include_vectors: bool) -> Any:
    return data_pb2.GetDocumentRequest(
        collection_id   = collection_id,
        document_id     = document_id,
        include_vectors = include_vectors,
    )


@guarded
def list_documents(collection_id: str, offset: int, limit: int, include_vectors: bool) -> Any:
    return data_pb2.ListDocumentsRequest(
        collection_id   = collection_id,
        offset          = offset,
        limit           = limit,
        include_vectors = include_vectors,
    )


@guarded
def delete_document(collection_id: str, document_id: int) -> Any:
    return data_pb2.DeleteDocumentRequest(collection_id=collection_id, document_id=document_id)


@guarded
def upsert_document_by_key(
    collection_id: str,
    external_key:  str,
    vectors:       Mapping[str, VectorInput | Sequence[float] | None] | None,
    metadata:      Mapping[str, Any] | None,
) -> Any:
    """Builds an upsert addressed by the caller's own stable key, for idempotent ingest."""
    request = data_pb2.UpsertByKeyRequest(collection_id=collection_id, external_key=external_key)
    for name, value in _vector_map(vectors).items():
        request.vectors[name].CopyFrom(value)
    if metadata is not None:
        request.metadata.CopyFrom(to_struct(metadata))
    return request


@guarded
def get_document_by_key(collection_id: str, external_key: str, include_vectors: bool) -> Any:
    return data_pb2.GetByKeyRequest(
        collection_id   = collection_id,
        external_key    = external_key,
        include_vectors = include_vectors,
    )


@guarded
def remove_document_by_key(collection_id: str, external_key: str) -> Any:
    return data_pb2.RemoveByKeyRequest(collection_id=collection_id, external_key=external_key)


def _vector_field_proto(definition: VectorFieldDefinition) -> Any:
    built = platform_pb2.VectorFieldDefinitionProto(
        name                = definition.name,
        dimension           = definition.dimension,
        similarity_function = definition.similarity_function.value,
        max_degree          = definition.max_degree,
        beam_width          = definition.beam_width,
        neighbor_overflow   = definition.neighbor_overflow,
        alpha               = definition.alpha,
        embedding_model     = definition.embedding_model or "",
        eventual_indexing   = definition.eventual_indexing,
        compression         = definition.compression.value,
    )
    if definition.search_beam_width is not None:
        built.search_beam_width = definition.search_beam_width
    return built


def _metadata_field_proto(definition: MetadataFieldDefinition) -> Any:
    built = platform_pb2.MetadataFieldDefinitionProto(
        name        = definition.name,
        type        = definition.type.value,
        cardinality = definition.cardinality.value,
        fulltext    = definition.fulltext,
        unique      = definition.unique,
    )
    # Left absent when undeclared, so the server applies its default (#1899).
    if definition.indexed is not None:
        built.indexed = definition.indexed
    return built


@guarded
def create_collection(project_id: str, definition: CollectionDefinition) -> Any:
    return platform_pb2.CreateCollectionDefinitionRequest(
        project_id      = project_id,
        name            = definition.name or "",
        vector_fields   = [_vector_field_proto(each)   for each in definition.vector_fields],
        metadata_fields = [_metadata_field_proto(each) for each in definition.metadata_fields],
    )


@guarded
def update_collection(collection_id: str, new_name: str) -> Any:
    return platform_pb2.UpdateCollectionDefinitionRequest(id=collection_id, name=new_name or "")


@guarded
def create_graph(project_id: str, definition: GraphDefinition) -> Any:
    return platform_pb2.CreateGraphDefinitionRequest(
        project_id               = project_id,
        name                     = definition.name or "",
        node_vector_fields       = [_vector_field_proto(each)   for each in definition.node_vector_fields],
        node_metadata_fields     = [_metadata_field_proto(each) for each in definition.node_metadata_fields],
        edge_metadata_fields     = [_metadata_field_proto(each) for each in definition.edge_metadata_fields],
        enable_temporal_tracking = definition.enable_temporal_tracking,
        auto_link_threshold      = definition.auto_link_threshold,
    )


@guarded
def id_request(resource_id: str) -> Any:
    return platform_pb2.IdRequest(id=resource_id)


LISTING_PAGE_SIZE = 1000
"""The page size ``list_graphs`` and ``list_collections`` fetch in: a tenth of the server's maximum, so a page of
large definitions stays well under a default client's 4 MiB inbound message limit."""


@guarded
def list_for_project(
    project_id: str,
    page_size:  int,
    page_token: str | None,
) -> Any:
    """One page of a project's graphs or collections, for either ``ListForProject``.

    Always sends a page size: an unset one is the unpaged request of a client that predates paging, which the server
    answers with everything or refuses. The page size is sent as given, for the server to refuse when out of range,
    so the limit is stated in one place.
    """
    return platform_pb2.ProjectIdRequest(project_id=project_id, page_size=page_size, page_token=page_token or "")


@guarded
def collection_id_request(project_id: str, collection_id: str) -> Any:
    return platform_pb2.CollectionIdRequest(project_id=project_id, collection_id=collection_id)


@guarded
def graph_id_request(project_id: str, graph_id: str) -> Any:
    return platform_pb2.GraphIdRequest(project_id=project_id, graph_id=graph_id)


def _rerank_proto(rerank: RerankOptions | None) -> Any | None:
    """Encodes re-rank options, or ``None`` when they are off.

    Disabled options are left off the request entirely rather than sent with ``enabled=False``, which
    is what the Java builder does: an absent message and a disabled one mean the same thing, and not
    sending it keeps the request honest about what was asked for.
    """
    if rerank is None or not rerank.enabled:
        return None
    return data_pb2.RerankOptionsProto(
        enabled    = True,
        model      = rerank.model or "",
        field      = rerank.field or "",
        candidates = rerank.candidates,
        query      = rerank.query or "",
    )


def _vector_query_proto(query: Any) -> Any:
    return data_pb2.VectorQueryProto(
        field_name=query.field_name, vector=list(query.vector), weight=query.weight
    )


def _text_query_proto(query: Any) -> Any:
    return data_pb2.TextQueryProto(
        text_field=query.text_field_name, query=query.query, weight=query.weight
    )


@guarded
def search(collection_id: str, request: SearchRequest) -> Any:
    """Builds a single-field vector search.

    ``max_results`` is always sent. The field is ``optional`` on the wire so an omitted value can
    select the server default (issue #438), but neither SDK's request type has an unset state, so
    neither can ask for it.
    """
    built = data_pb2.SearchDocumentsRequest(
        collection_id   = collection_id,
        vector_field    = request.vector_field,
        max_results     = request.max_results,
        include_vectors = request.include_vectors,
    )
    if request.query_text is not None:
        # Carry query text on the same VectorFieldProto union the write path uses; the server embeds
        # it with the field's configured model.
        built.query.text = request.query_text
    else:
        built.vector.extend(request.vector)
    if request.filter is not None:
        built.filter = request.filter
    if request.filter_parameters:
        built.filter_parameters.CopyFrom(to_struct(request.filter_parameters))
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


@guarded
def multi_search(collection_id: str, request: MultiVectorSearchRequest) -> Any:
    """Builds a multi-vector search with fusion."""
    built = data_pb2.MultiSearchDocumentsRequest(
        collection_id   = collection_id,
        queries         = [_vector_query_proto(each) for each in request.queries],
        max_results     = request.max_results,
        fusion          = request.fusion.value,
        include_vectors = request.include_vectors,
    )
    if request.filter is not None:
        built.filter = request.filter
    if request.filter_parameters:
        built.filter_parameters.CopyFrom(to_struct(request.filter_parameters))
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


@guarded
def hybrid_search(collection_id: str, request: HybridSearchRequest) -> Any:
    """Builds a combined vector and full-text search with fusion."""
    built = data_pb2.HybridSearchDocumentsRequest(
        collection_id   = collection_id,
        vector_queries  = [_vector_query_proto(each) for each in request.vector_queries],
        text_queries    = [_text_query_proto(each)   for each in request.text_queries],
        max_results     = request.max_results,
        fusion          = request.fusion.value,
        include_vectors = request.include_vectors,
    )
    if request.filter is not None:
        built.filter = request.filter
    if request.filter_parameters:
        built.filter_parameters.CopyFrom(to_struct(request.filter_parameters))
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


# ─── Graph nodes and edges ──────────────────────────────────────────────────


@guarded
def add_node(
    graph_id: str,
    labels:   Sequence[str] | None,
    vectors:  Mapping[str, VectorInput | Sequence[float]] | None,
    metadata: Mapping[str, Any] | None,
) -> Any:
    request = graph_pb2.AddNodeRequest(graph_id=graph_id, labels=list(labels or ()))
    for name, value in _vector_map(vectors).items():
        request.vectors[name].CopyFrom(_graph_vector(value))
    if metadata is not None:
        request.metadata.CopyFrom(to_struct(metadata))
    return request


def _graph_vector(field: Any) -> Any:
    """Re-encodes a data-plane VectorFieldProto as the graph plane's own message.

    The two protos are structurally identical - ``values`` or ``text`` - but they are distinct
    generated types in distinct modules, so one cannot be assigned where the other is expected.
    """
    return graph_pb2.GraphVectorFieldProto(values=list(field.values), text=field.text)


@guarded
def add_edge(graph_id: str, request: AddEdgeRequest) -> Any:
    built = graph_pb2.AddEdgeRequest(
        graph_id  = graph_id,
        source_id = request.source_id,
        target_id = request.target_id,
        type      = request.type,
        weight    = request.weight,
    )
    if request.metadata:
        built.metadata.CopyFrom(to_struct(request.metadata))
    return built


@guarded
def get_node(graph_id: str, node_id: int) -> Any:
    return graph_pb2.GetNodeRequest(graph_id=graph_id, node_id=node_id)


@guarded
def get_node_by_key(graph_id: str, external_key: str) -> Any:
    return graph_pb2.GetNodeByKeyRequest(graph_id=graph_id, external_key=external_key)


@guarded
def get_edge(graph_id: str, edge_id: int) -> Any:
    return graph_pb2.GetEdgeRequest(graph_id=graph_id, edge_id=edge_id)


@guarded
def remove_node(graph_id: str, node_id: int) -> Any:
    return graph_pb2.RemoveNodeRequest(graph_id=graph_id, node_id=node_id)


@guarded
def remove_node_by_key(graph_id: str, external_key: str) -> Any:
    return graph_pb2.RemoveNodeByKeyRequest(graph_id=graph_id, external_key=external_key)


@guarded
def remove_edge(graph_id: str, edge_id: int) -> Any:
    return graph_pb2.RemoveEdgeRequest(graph_id=graph_id, edge_id=edge_id)


@guarded
def update_vector(graph_id: str, node_id: int, field_name: str, vector: Sequence[float]) -> Any:
    return graph_pb2.UpdateVectorRequest(
        graph_id=graph_id, node_id=node_id, field_name=field_name,
        vector=[float(each) for each in vector],
    )


@guarded
def update_weight(graph_id: str, edge_id: int, weight: float) -> Any:
    return graph_pb2.UpdateWeightRequest(graph_id=graph_id, edge_id=edge_id, weight=weight)


@guarded
def update_node_metadata(graph_id: str, node_id: int, metadata: Mapping[str, Any] | None) -> Any:
    request = graph_pb2.UpdateNodeMetadataRequest(graph_id=graph_id, node_id=node_id)
    if metadata is not None:
        request.metadata.CopyFrom(to_struct(metadata))
    return request


@guarded
def update_edge_metadata(graph_id: str, edge_id: int, metadata: Mapping[str, Any] | None) -> Any:
    request = graph_pb2.UpdateEdgeMetadataRequest(graph_id=graph_id, edge_id=edge_id)
    if metadata is not None:
        request.metadata.CopyFrom(to_struct(metadata))
    return request


@guarded
def list_nodes(graph_id: str, request: ListNodesRequest) -> Any:
    built = graph_pb2.ListNodesRequest(
        graph_id        = graph_id,
        offset          = request.offset,
        limit           = request.limit,
        include_vectors = request.include_vectors,
    )
    if request.filter is not None:
        built.filter = request.filter
    if request.filter_parameters:
        built.filter_parameters.CopyFrom(to_struct(request.filter_parameters))
    if request.sample_seed is not None:
        built.sample_seed = request.sample_seed
    expression = to_label_expression(request.labels, request.label_match, request.exclude_labels)
    if expression is not None:
        built.label_expression.CopyFrom(expression)
    return built


@guarded
def list_labels(
    graph_id:       str,
    include_counts: bool = False,
) -> Any:
    """Builds a ``ListLabelsRequest``; counting the nodes per label is opt-in, as on the wire."""
    return graph_pb2.ListLabelsRequest(graph_id=graph_id, include_counts=include_counts)


@guarded
def get_nodes(graph_id: str, node_ids: Sequence[int], include_vectors: bool = False) -> Any:
    return graph_pb2.GetNodesRequest(
        graph_id=graph_id, node_ids=list(node_ids), include_vectors=include_vectors
    )


@guarded
def get_nodes_by_keys(graph_id: str, external_keys: Sequence[str], include_vectors: bool = False) -> Any:
    # A None key goes out blank, as Java sends it, so the server refuses it as invalid like any blank key
    # rather than protobuf raising a TypeError that bypasses the client's error translation.
    return graph_pb2.GetNodesByKeysRequest(
        graph_id=graph_id, external_keys=[key or "" for key in external_keys], include_vectors=include_vectors
    )


@guarded
def induced_subgraph(
    graph_id:              str,
    node_ids:              Sequence[int],
    include_vectors:       bool = False,
    include_edge_metadata: bool = False,
) -> Any:
    return graph_pb2.InducedSubgraphRequest(
        graph_id              = graph_id,
        node_ids              = list(node_ids),
        include_vectors       = include_vectors,
        include_edge_metadata = include_edge_metadata,
    )


@guarded
def upsert_node(graph_id: str, request: UpsertNodeRequest) -> Any:
    built = graph_pb2.UpsertNodeRequest(
        graph_id     = graph_id,
        labels       = list(request.labels or ()),
    )
    # Set the key only when the caller supplied one: with the field now optional, a present blank key is
    # a by-key upsert the server rejects, while an omitted (None) key stays a keyless create (#510).
    if request.external_key is not None:
        built.external_key = request.external_key
    for name, value in _vector_map(request.vectors).items():
        built.vectors[name].CopyFrom(_graph_vector(value))
    if request.metadata:
        built.metadata.CopyFrom(to_struct(request.metadata))
    return built


@guarded
def update_node(graph_id: str, request: UpdateNodeRequest) -> Any:
    built = graph_pb2.UpdateNodeRequest(
        graph_id     = graph_id,
        node_id      = request.node_id,
        labels       = list(request.labels or ()),
    )
    for name, value in _vector_map(request.vectors).items():
        built.vectors[name].CopyFrom(_graph_vector(value))
    if request.metadata:
        built.metadata.CopyFrom(to_struct(request.metadata))
    return built


# ─── Graph reads ────────────────────────────────────────────────────────────


@guarded
def search_similar(graph_id: str, request: SearchSimilarRequest) -> Any:
    built = graph_pb2.SearchSimilarRequest(
        graph_id        = graph_id,
        field_name      = request.field_name,
        vector          = list(request.vector),
        max_results     = request.max_results,
        include_vectors = request.include_vectors,
    )
    if request.filter is not None:
        built.filter = request.filter
    if request.filter_parameters:
        built.filter_parameters.CopyFrom(to_struct(request.filter_parameters))
    expression = to_label_expression(request.labels, request.label_match, request.exclude_labels)
    if expression is not None:
        built.label_expression.CopyFrom(expression)
    if request.diversity_seed is not None:
        built.diversity_seed = request.diversity_seed
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


@guarded
def neighbors(graph_id: str, request: NeighborsRequest) -> Any:
    built = graph_pb2.NeighborsRequest(
        graph_id              = graph_id,
        node_id               = request.node_id,
        direction             = request.direction.value,
        edge_type             = request.edge_type or "",
        include_vectors       = request.include_vectors,
        limit                 = request.limit,
        include_edge_metadata = request.include_edge_metadata,
    )
    if request.diversity_seed is not None:
        built.diversity_seed = request.diversity_seed
    return built


@guarded
def traverse(graph_id: str, request: TraverseRequest) -> Any:
    return graph_pb2.TraverseRequest(
        graph_id        = graph_id,
        start_id        = request.start_id,
        max_depth       = request.max_depth,
        direction       = request.direction.value,
        edge_type       = request.edge_type or "",
        limit           = request.limit,
        include_vectors = request.include_vectors,
    )


@guarded
def context_window(graph_id: str, request: GraphSearchExpansionRequest) -> Any:
    """Builds a vector-search-plus-expansion request. ``depth`` here is a hop count."""
    built = graph_pb2.ContextWindowRequest(
        graph_id              = graph_id,
        field_name            = request.field_name,
        vector                = list(request.vector),
        max_results           = request.max_results,
        depth                 = request.depth,
        include_vectors       = request.include_vectors,
        include_edge_metadata = request.include_edge_metadata,
    )
    if request.text is not None:
        built.text = request.text
    if request.diversity_seed is not None:
        built.diversity_seed = request.diversity_seed
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


@guarded
def recall(graph_id: str, request: GraphRecallRequest) -> Any:
    """Builds a memory-recall request. ``recency_hours`` here is a time window, not a hop count.

    The proto field kept its number when it was renamed from ``depth`` (issue #230, #400), and the
    old name is reserved so it cannot come back meaning something else.
    """
    built = graph_pb2.RecallRequest(
        graph_id              = graph_id,
        field_name            = request.field_name,
        vector                = list(request.vector),
        max_results           = request.max_results,
        recency_hours         = request.recency_hours,
        include_edge_metadata = request.include_edge_metadata,
    )
    if request.text is not None:
        built.text = request.text
    if request.diversity_seed is not None:
        built.diversity_seed = request.diversity_seed
    if request.search_beam_width is not None:
        built.search_beam_width = request.search_beam_width
    return built


@guarded
def reasoning_chain(graph_id: str, request: ReasoningChainRequest) -> Any:
    return graph_pb2.ReasoningChainRequest(
        graph_id              = graph_id,
        from_id               = request.from_id,
        to_id                 = request.to_id,
        max_depth             = request.max_depth,
        include_edge_metadata = request.include_edge_metadata,
    )


# ─── Transactions ───────────────────────────────────────────────────────────


def _graph_vector_map(vectors: Any) -> dict[str, Any]:
    return {name: _graph_vector(value) for name, value in _vector_map(vectors).items()}


def _collection_operation_proto(operation: CollectionOperation) -> Any:
    """Encodes one document-transaction operation.

    The match is exhaustive over ``CollectionOperation``; the final ``raise`` is what makes a member
    added to that union without a branch here fail loudly rather than be silently dropped from a
    transaction - which, in a surface whose whole promise is all-or-nothing, would be the worst kind
    of bug to ship.
    """
    encoded = data_pb2.DocumentOperationProto()
    if isinstance(operation, UpsertDocumentOp):
        encoded.upsert.CopyFrom(
            data_pb2.UpsertDocumentOp(
                id=operation.id,
                vectors=_vector_map(operation.vectors),
                metadata=to_struct(operation.metadata),
            )
        )
    elif isinstance(operation, UpsertKeyOp):
        encoded.upsert_by_key.CopyFrom(
            data_pb2.UpsertByKeyOp(
                external_key=operation.external_key,
                vectors=_vector_map(operation.vectors),
                metadata=to_struct(operation.metadata),
            )
        )
    elif isinstance(operation, RemoveDocumentOp):
        encoded.remove.CopyFrom(data_pb2.RemoveDocumentOp(document_id=operation.document_id))
    else:
        raise TypeError(f"Unsupported collection operation: {type(operation).__name__}")
    return encoded


def _endpoint_node_id(endpoint: EndpointNodeId | int) -> int:
    """The node id an :class:`AddEdgeOp` endpoint names, from its typed or its plain ``int`` form."""
    return endpoint.node_id if isinstance(endpoint, EndpointNodeId) else endpoint


def _graph_operation_proto(operation: GraphOperation) -> Any:
    """Encodes one graph-transaction operation. Exhaustive; see :func:`_collection_operation_proto`."""
    encoded = graph_pb2.GraphOperationProto()
    if isinstance(operation, AddNodeOp):
        encoded.add_node.CopyFrom(
            graph_pb2.AddNodeOp(
                labels=list(operation.labels),
                vectors=_graph_vector_map(operation.vectors),
                metadata=to_struct(operation.metadata),
            )
        )
    elif isinstance(operation, AddEdgeOp):
        edge = graph_pb2.AddEdgeOp(
            type=operation.type,
            weight=operation.weight,
            metadata=to_struct(operation.metadata),
        )
        if isinstance(operation.source, EndpointOperationIndex):
            edge.source_op_index = operation.source.index
        elif isinstance(operation.source, EndpointKey):
            edge.source_key = operation.source.external_key
        else:
            edge.source_id = _endpoint_node_id(operation.source)
        if isinstance(operation.target, EndpointOperationIndex):
            edge.target_op_index = operation.target.index
        elif isinstance(operation.target, EndpointKey):
            edge.target_key = operation.target.external_key
        else:
            edge.target_id = _endpoint_node_id(operation.target)
        encoded.add_edge.CopyFrom(edge)
    elif isinstance(operation, RemoveNodeOp):
        if operation.external_key is not None:
            encoded.remove_node_by_key.CopyFrom(
                graph_pb2.RemoveNodeByKeyOp(external_key=operation.external_key)
            )
        else:
            encoded.remove_node.CopyFrom(graph_pb2.RemoveNodeOp(node_id=operation.node_id))
    elif isinstance(operation, RemoveEdgeOp):
        encoded.remove_edge.CopyFrom(graph_pb2.RemoveEdgeOp(edge_id=operation.edge_id))
    elif isinstance(operation, UpdateVectorOp):
        encoded.update_vector.CopyFrom(
            graph_pb2.UpdateVectorOp(
                node_id=operation.node_id,
                field_name=operation.field_name,
                vector=[float(each) for each in operation.vector],
            )
        )
    elif isinstance(operation, UpdateWeightOp):
        encoded.update_weight.CopyFrom(
            graph_pb2.UpdateWeightOp(edge_id=operation.edge_id, weight=operation.weight)
        )
    elif isinstance(operation, UpdateNodeMetadataOp):
        encoded.update_node_metadata.CopyFrom(
            graph_pb2.UpdateNodeMetadataOp(
                node_id=operation.node_id, metadata=to_struct(operation.metadata)
            )
        )
    elif isinstance(operation, UpdateEdgeMetadataOp):
        encoded.update_edge_metadata.CopyFrom(
            graph_pb2.UpdateEdgeMetadataOp(
                edge_id=operation.edge_id, metadata=to_struct(operation.metadata)
            )
        )
    elif isinstance(operation, UpsertNodeOp):
        upsert = graph_pb2.UpsertNodeOp(
            labels=list(operation.labels),
            vectors=_graph_vector_map(operation.vectors),
            metadata=to_struct(operation.metadata),
        )
        # Present (even blank) means by-key, which the server rejects when blank; None stays keyless (#510).
        if operation.external_key is not None:
            upsert.external_key = operation.external_key
        encoded.upsert_node.CopyFrom(upsert)
    elif isinstance(operation, UpdateNodeOp):
        encoded.update_node.CopyFrom(
            graph_pb2.UpdateNodeOp(
                node_id=operation.node_id,
                labels=list(operation.labels),
                vectors=_graph_vector_map(operation.vectors),
                metadata=to_struct(operation.metadata),
            )
        )
    else:
        raise TypeError(f"Unsupported graph operation: {type(operation).__name__}")
    return encoded


@guarded
def execute_document_transaction(
    collection_id: str, operations: Sequence[CollectionOperation]
) -> Any:
    return data_pb2.ExecuteDocumentTransactionRequest(
        collection_id=collection_id,
        operations=[_collection_operation_proto(each) for each in operations],
    )


@guarded
def execute_transaction(graph_id: str, operations: Sequence[GraphOperation]) -> Any:
    return graph_pb2.ExecuteTransactionRequest(
        graph_id=graph_id, operations=[_graph_operation_proto(each) for each in operations]
    )


# ─── CyQL statements ────────────────────────────────────────────────────────


def _statement_parameters(params: QueryParameters | None) -> tuple[dict[str, Any], Any]:
    """Splits bound parameters into the vector map and the scalar struct the requests carry."""
    if params is None:
        return {}, to_struct({})
    vectors = {
        name: data_pb2.VectorFieldProto(values=list(values))
        for name, values in params.vectors.items()
    }
    return vectors, to_struct(params.scalars)


@guarded
def read_only(params: QueryParameters | None) -> QueryParameters:
    """The parameters with ``read_only`` set, for the read methods: the server refuses a write sent to them."""
    return (params if params is not None else QueryParameters()).as_read_only()


@guarded
def execute_statement(graph_id: str, statement: str, params: QueryParameters | None) -> Any:
    vectors, scalars = _statement_parameters(params)
    built = graph_pb2.ExecuteStatementRequest(
        graph_id=graph_id, statement=statement, parameters=scalars
    )
    for name, value in vectors.items():
        built.vectors[name].CopyFrom(_graph_vector(value))
    if params is not None and params.unrestricted:
        built.unrestricted = True
    if params is not None and params.read_only:
        built.read_only = True
    return built


@guarded
def execute_collection_statement(
    collection_id: str, statement: str, params: QueryParameters | None
) -> Any:
    vectors, scalars = _statement_parameters(params)
    built = data_pb2.ExecuteCollectionStatementRequest(
        collection_id=collection_id, statement=statement, parameters=scalars
    )
    for name, value in vectors.items():
        built.vectors[name].CopyFrom(value)
    if params is not None and params.unrestricted:
        built.unrestricted = True
    if params is not None and params.read_only:
        built.read_only = True
    return built


@guarded
def execute_project_statement(project_id: str, statement: str, params: QueryParameters | None) -> Any:
    vectors, scalars = _statement_parameters(params)
    # No wire field carries a vector for a project statement, so one would be dropped silently; the scalars are
    # refused by the server, and the vectors are refused here for the same reason (#901).
    if vectors:
        raise ValueError("Project statements take no vector parameters")
    return platform_pb2.ExecuteProjectStatementRequest(
        project_id=project_id, statement=statement, parameters=scalars
    )


# ─── Branching ──────────────────────────────────────────────────────────────


@guarded
def fork_graph(project_id: str, graph_id: str, branch_name: str) -> Any:
    return platform_pb2.ForkGraphRequest(
        project_id=project_id, graph_id=graph_id, branch_name=branch_name
    )


@guarded
def merge_graph(project_id: str, branch_id: str) -> Any:
    return platform_pb2.MergeGraphRequest(project_id=project_id, branch_id=branch_id)


@guarded
def list_branches(project_id: str, graph_id: str) -> Any:
    return platform_pb2.ListBranchesRequest(project_id=project_id, graph_id=graph_id)


# ─── Communities ────────────────────────────────────────────────────────────


@guarded
def detect_communities(graph_id: str, request: DetectCommunitiesRequest) -> Any:
    return graph_pb2.DetectCommunitiesRequest(
        graph_id          = graph_id,
        algorithm         = request.algorithm,
        resolution        = request.resolution,
        edge_weight_field = request.edge_weight_field or "",
        edge_types        = list(request.edge_types),
        max_levels        = request.max_levels,
        seed              = request.seed,
    )


@guarded
def get_communities(graph_id: str, max_level: int, include_members: bool = False) -> Any:
    """Reads the stored hierarchy.

    ``include_members`` is off by default: a hierarchy read used to load every node id whether the
    caller wanted them or not (issue #320), which on a large graph is most of the response.
    """
    return graph_pb2.GetCommunitiesRequest(
        graph_id=graph_id, max_level=max_level, include_members=include_members
    )


@guarded
def get_community_summaries(graph_id: str, request: GetCommunitySummariesRequest) -> Any:
    return graph_pb2.GetCommunitySummariesRequest(
        graph_id=graph_id, level=request.level,
        community_ids=list(request.community_ids), limit=request.limit,
    )


@guarded
def get_community_members(graph_id: str, request: GetCommunityMembersRequest) -> Any:
    return graph_pb2.GetCommunityMembersRequest(
        graph_id=graph_id, level=request.level,
        community_ids=list(request.community_ids), limit=request.limit,
    )


@guarded
def get_community_assignments(graph_id: str, level: int, node_ids: Sequence[int]) -> Any:
    """Builds an assignments read.

    :raises ValueError: if ``node_ids`` contains ``None``, mirroring ``ProtoRequests`` in ``client-java``
        rather than leaving protobuf to fail with a ``TypeError`` that names neither the field nor the call.
    """
    if any(each is None for each in node_ids):
        raise ValueError("nodeIds must not contain null entries")
    return graph_pb2.GetCommunityAssignmentsRequest(
        graph_id=graph_id, level=level, node_ids=list(node_ids)
    )


@guarded
def put_community_summaries(
    graph_id: str, summaries: Sequence[PutCommunitySummaryRequest]
) -> Any:
    """Builds a batch summary write.

    One call for one summary as well as for many: the batch is atomic (issue #319), and a
    single-summary write going through the same path is one fewer way for the two to diverge.
    """
    request = graph_pb2.PutCommunitySummariesRequest(graph_id=graph_id)
    for summary in summaries:
        entry = graph_pb2.CommunitySummaryProto(
            level=summary.level, community_id=summary.community_id, summary_text=summary.summary_text
        )
        for name, values in summary.vectors.items():
            entry.vectors[name].CopyFrom(graph_pb2.GraphVectorFieldProto(values=list(values)))
        request.summaries.append(entry)
    return request


@guarded
def global_search(graph_id: str, request: GlobalSearchRequest) -> Any:
    built = graph_pb2.GlobalSearchRequest(
        graph_id                  = graph_id,
        query                     = request.query,
        query_vector              = list(request.query_vector),
        level                     = request.level,
        top_k                     = request.top_k,
        vector_field              = request.vector_field or "",
        include_members           = request.include_members,
        max_members_per_community = request.max_members_per_community,
        expand                    = request.expand,
        expand_depth              = request.expand_depth,
    )
    # The graph and nlsearch protos both import RerankOptionsProto from the data package rather than
    # declaring their own, so one encoder serves all three search surfaces.
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    return built


@guarded
def community_status(graph_id: str) -> Any:
    return graph_pb2.CommunityStatusRequest(graph_id=graph_id)


# ─── Agentic memory ─────────────────────────────────────────────────────────


@guarded
def observe(graph_id: str, request: ObserveRequest) -> Any:
    built = graph_pb2.ObserveRequest(graph_id=graph_id, labels=list(request.labels))
    # The three overrides are optional on the wire, and an unset one means "use the graph's default"
    # (#229). Sending a default of "" or 0 instead is not neutral, since each is an explicit value: an
    # empty link_field names no vector field, and max_links=0 links nothing, which is how a minimal
    # observe came to never link (#920). threshold=0.0 is a real override too (it links every candidate),
    # which is why none of the three is dropped as falsy: only None leaves a field unset.
    if request.link_field is not None:
        built.link_field = request.link_field
    if request.threshold is not None:
        built.threshold = request.threshold
    if request.max_links is not None:
        built.max_links = request.max_links
    for name, value in _vector_map(request.vectors).items():
        built.vectors[name].CopyFrom(_graph_vector(value))
    if request.metadata:
        built.metadata.CopyFrom(to_struct(request.metadata))
    return built


@guarded
def entity_link(graph_id: str, request: EntityLinkRequest) -> Any:
    return graph_pb2.EntityLinkRequest(
        graph_id=graph_id, field_name=request.field_name, node_id=request.node_id,
        threshold=request.threshold, max_links=request.max_links,
    )


@guarded
def decay(graph_id: str, max_age_hours: int) -> Any:
    return graph_pb2.DecayRequest(graph_id=graph_id, max_age_hours=max_age_hours)


# ─── Natural-language search ────────────────────────────────────────────────


@guarded
def nl_search_collection(collection_id: str, request: NlSearchRequest) -> Any:
    built = nlsearch_pb2.NlSearchCollectionRequest(
        collection_id=collection_id, query=request.query,
        vector_field=request.vector_field, max_results=request.max_results,
    )
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    return built


@guarded
def nl_search_graph(graph_id: str, request: NlSearchRequest) -> Any:
    built = nlsearch_pb2.NlSearchGraphRequest(
        graph_id=graph_id, query=request.query,
        vector_field=request.vector_field, max_results=request.max_results,
    )
    rerank = _rerank_proto(request.rerank)
    if rerank is not None:
        built.rerank.CopyFrom(rerank)
    return built


# ─── Platform administration (CyrockDbAdminClient) ─────────────────────────


@guarded
def empty() -> Any:
    """The request every administration listing takes."""
    return platform_pb2.Empty()


@guarded
def backup_status() -> Any:
    """The request of the backup status."""
    return backup_pb2.BackupStatusRequest()


@guarded
def restore_points() -> Any:
    """The request of the restore points."""
    return backup_pb2.RestorePointsRequest()


@guarded
def trigger_checkpoint() -> Any:
    """The request of a checkpoint on demand."""
    return backup_pb2.TriggerCheckpointRequest()


@guarded
def create_project(organization_id: str, name: str) -> Any:
    return platform_pb2.CreateProjectRequest(organization_id=organization_id, name=name)


@guarded
def create_api_key(request: NewApiKeyRequest) -> Any:
    """The request creating an API key, as ``AdminProtoRequests.createApiKey`` builds it.

    An absent project, user or expiry is left unset: an organization-wide key, attributed to no user, that does not
    expire. An unset expiry must stay absent rather than be sent as a default timestamp, which the platform would
    read as 1970, so the key would never authenticate.
    """
    built = platform_pb2.CreateApiKeyRequest(
        organization_id = request.organization_id,
        name            = request.name,
        project_id      = request.project_id or "",
        user_id         = request.user_id or "",
        permissions     = list(request.permissions),
    )
    if request.expires_at is not None:
        built.expires_at.FromDatetime(request.expires_at)
    return built
