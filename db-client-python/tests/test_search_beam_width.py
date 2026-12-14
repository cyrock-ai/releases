"""The search beam width, per vector field and per request (#1624).

Mirrors the Java SDK: nullable on the vector field and on the search requests, 1 to 10000, refused at
construction otherwise, sent only when set, and read back as unset when the wire carries none.
"""

from __future__ import annotations

import pytest

from cyrock_db import _proto_requests as requests
from cyrock_db._proto import cyrock_db_platform_pb2 as platform_pb2
from cyrock_db._proto_converters import _to_vector_field
from cyrock_db.types import (
    GraphRecallRequest,
    GraphSearchExpansionRequest,
    HybridSearchRequest,
    MultiVectorSearchRequest,
    SearchRequest,
    SearchSimilarRequest,
    TextQuery,
    VectorFieldDefinition,
    VectorQuery,
)


def test_searchBeamWidth_onEveryRequest_defaultsToUnsetAndIsNotSent() -> None:
    queries = (VectorQuery("embedding", (1.0,)),)

    assert requests.search("c1", SearchRequest("embedding", (1.0,), 5)).HasField("search_beam_width") is False
    assert requests.multi_search("c1", MultiVectorSearchRequest(queries, 5)).HasField("search_beam_width") is False
    assert requests.hybrid_search(
        "c1", HybridSearchRequest(text_queries=(TextQuery("content", "x"),)),
    ).HasField("search_beam_width") is False
    assert requests.search_similar(
        "g1", SearchSimilarRequest("embedding", (1.0,), 5),
    ).HasField("search_beam_width") is False
    assert requests.context_window(
        "g1", GraphSearchExpansionRequest("embedding", (1.0,), 5, 2),
    ).HasField("search_beam_width") is False
    assert requests.recall(
        "g1", GraphRecallRequest("embedding", (1.0,), 5, 24),
    ).HasField("search_beam_width") is False


def test_searchBeamWidth_onEveryRequest_isEncodedWhenSet() -> None:
    queries = (VectorQuery("embedding", (1.0,)),)

    assert requests.search(
        "c1", SearchRequest("embedding", (1.0,), 5, search_beam_width=300),
    ).search_beam_width == 300
    assert requests.multi_search(
        "c1", MultiVectorSearchRequest(queries, 5, search_beam_width=300),
    ).search_beam_width == 300
    assert requests.hybrid_search(
        "c1", HybridSearchRequest(text_queries=(TextQuery("content", "x"),), search_beam_width=300),
    ).search_beam_width == 300
    assert requests.search_similar(
        "g1", SearchSimilarRequest("embedding", (1.0,), 5, search_beam_width=300),
    ).search_beam_width == 300
    assert requests.context_window(
        "g1", GraphSearchExpansionRequest("embedding", (1.0,), 5, 2, search_beam_width=300),
    ).search_beam_width == 300
    assert requests.recall(
        "g1", GraphRecallRequest("embedding", (1.0,), 5, 24, search_beam_width=300),
    ).search_beam_width == 300


@pytest.mark.parametrize("width", [0, -1, 10_001])
def test_searchBeamWidth_outOfRange_isRefusedOnEveryRequest(width: int) -> None:
    with pytest.raises(ValueError, match="from 1 to 10000"):
        SearchRequest("embedding", (1.0,), 5, search_beam_width=width)
    with pytest.raises(ValueError, match="from 1 to 10000"):
        MultiVectorSearchRequest((VectorQuery("embedding", (1.0,)),), 5, search_beam_width=width)
    with pytest.raises(ValueError, match="from 1 to 10000"):
        HybridSearchRequest(text_queries=(TextQuery("content", "x"),), search_beam_width=width)
    with pytest.raises(ValueError, match="from 1 to 10000"):
        SearchSimilarRequest("embedding", (1.0,), 5, search_beam_width=width)
    with pytest.raises(ValueError, match="from 1 to 10000"):
        GraphSearchExpansionRequest("embedding", (1.0,), 5, 2, search_beam_width=width)
    with pytest.raises(ValueError, match="from 1 to 10000"):
        GraphRecallRequest("embedding", (1.0,), 5, 24, search_beam_width=width)


@pytest.mark.parametrize("width", [1, 10_000])
def test_searchBeamWidth_atTheBounds_isAccepted(width: int) -> None:
    assert SearchRequest("embedding", (1.0,), 5, search_beam_width=width).search_beam_width == width


def test_vectorField_searchBeamWidth_defaultsToUnsetAndIsNotSent() -> None:
    field = VectorFieldDefinition(name="embedding", dimension=8)

    assert field.search_beam_width is None
    assert requests._vector_field_proto(field).HasField("search_beam_width") is False


def test_vectorField_searchBeamWidth_isEncodedAndReadBack() -> None:
    field = VectorFieldDefinition(name="embedding", dimension=8, search_beam_width=400)

    proto = requests._vector_field_proto(field)

    assert proto.search_beam_width == 400
    assert _to_vector_field(proto).search_beam_width == 400


def test_vectorField_absentWidthOnTheWire_readsBackAsUnset() -> None:
    proto = platform_pb2.VectorFieldDefinitionProto(name="embedding", dimension=8, similarity_function="COSINE")

    assert _to_vector_field(proto).search_beam_width is None


@pytest.mark.parametrize("width", [0, 10_001])
def test_vectorField_searchBeamWidthOutOfRange_isRefusedNamingTheField(width: int) -> None:
    with pytest.raises(ValueError, match="search_beam_width of vector field 'embedding' must be from 1 to 10000"):
        VectorFieldDefinition(name="embedding", dimension=8, search_beam_width=width)
