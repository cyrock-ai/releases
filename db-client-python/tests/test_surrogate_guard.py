"""A text with an unpaired UTF-16 surrogate is refused before the request leaves, naming what holds it (#1537).

Such a text has no UTF-8 form. The protobuf runtime fails on it where a field is assigned, with an error that names no
field, and the Java client refuses it for every string of every request. These tests pin that the Python client
refuses the same inputs - an external key, a statement, an id, a label, an edge type, a vector field name, a metadata
field name and value, a query text - with a ``ValueError`` that names the argument, on both facades. The client has no
server to reach, so every refusal is the guard's.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from cyrock_db import CyrockDbClient
from cyrock_db.aio import AsyncCyrockDbClient
from cyrock_db.types import AddEdgeRequest, QueryParameters, SearchRequest, Text, UpsertNodeRequest, Vector

CUT = "emb\ud83d"
VECTOR = Vector((1.0, 0.0))

# (family, what the message names, the call)
OPERATIONS: list[tuple[str, str, Callable[[Any], Any]]] = [
    ("document", "vectors", lambda c: c.upsert("c", -1, {CUT: VECTOR}, {})),
    ("document", "metadata", lambda c: c.upsert("c", -1, {}, {"na\ud83dme": "x"})),
    ("document", "metadata", lambda c: c.upsert("c", -1, {}, {"name": ["ok", "x\ud83d"]})),
    ("document", "metadata", lambda c: c.upsert("c", -1, {}, {"vals": [1.0, "x\ud83d", 2.0]})),
    ("document", "collection_id", lambda c: c.get_by_id("c\ud83d", 1)),
    ("by-key", "external_key", lambda c: c.upsert_document("c", "k\ud83d", {}, {})),
    ("by-key", "external_key", lambda c: c.get_document("c", "k\ud83d")),
    ("by-key", "vectors", lambda c: c.upsert_document("c", "k", {CUT: VECTOR}, {})),
    ("graph", "labels", lambda c: c.add_node("g", ["Per\ud83d"], {}, {})),
    ("graph", "vectors", lambda c: c.add_node("g", ["P"], {CUT: VECTOR}, {})),
    ("graph", "metadata", lambda c: c.add_node("g", ["P"], {}, {"vals": [1.0, "x\ud83d", 2.0]})),
    ("graph", "type", lambda c: c.add_edge("g", AddEdgeRequest(1, 2, "KNOWS\ud83d"))),
    ("graph", "request.vectors", lambda c: c.upsert_node("g", UpsertNodeRequest(labels=["P"], vectors={CUT: VECTOR}))),
    ("graph", "field_name", lambda c: c.update_vector("g", 1, CUT, [1.0, 0.0])),
    ("graph", "external_key", lambda c: c.get_node("g", "k\ud83d")),
    ("statement", "statement", lambda c: c.execute_statement("g", "MATCH (n) WHERE n.t = 'a\ud83d' RETURN n")),
    ("statement", "statement", lambda c: c.execute_collection_statement(
        "c", "MATCH (d) WHERE d.t = '\ud83d' RETURN d")),
    ("statement", "params", lambda c: c.execute_statement(
        "g", "MATCH (n) RETURN n", QueryParameters.builder().param("p\ud83d", 1).build())),
    ("search", "request.vector_field", lambda c: c.search(
        "c", SearchRequest(vector_field=CUT, vector=(1.0, 0.0), max_results=5))),
    ("search", "request.query_text", lambda c: c.search(
        "c", SearchRequest(vector_field="v", vector=(), max_results=5, query_text="find \ud83d"))),
    ("search", "request.filter", lambda c: c.search(
        "c", SearchRequest(vector_field="v", vector=(1.0,), max_results=5, filter="t = '\ud83d'"))),
]


def _id(operation: tuple[str, str, Callable[[Any], Any]]) -> str:
    return f"{operation[0]}-{operation[1]}"


def _sync() -> CyrockDbClient:
    return CyrockDbClient(host="127.0.0.1", port=1, api_key="api-key")


def _async() -> AsyncCyrockDbClient:
    return AsyncCyrockDbClient(host="127.0.0.1", port=1, api_key="api-key")


@pytest.mark.parametrize("operation", OPERATIONS, ids=_id)
def test_blockingClient_textWithALoneSurrogate_isRefusedNamingTheArgument(
    operation: tuple[str, str, Callable[[Any], Any]],
) -> None:
    _, named, call = operation
    with _sync() as client, pytest.raises(ValueError, match="unpaired UTF-16 surrogate") as refusal:
        call(client)
    assert named in str(refusal.value)


@pytest.mark.parametrize("operation", OPERATIONS, ids=_id)
def test_asyncClient_textWithALoneSurrogate_isRefusedNamingTheArgument(
    operation: tuple[str, str, Callable[[Any], Any]],
) -> None:
    _, named, call = operation

    async def run() -> None:
        async with _async() as client:
            await call(client)

    with pytest.raises(ValueError, match="unpaired UTF-16 surrogate") as refusal:
        asyncio.run(run())
    assert named in str(refusal.value)


def test_wellFormedText_isNotRefused() -> None:
    from cyrock_db import _proto_requests as requests

    request = requests.upsert_document_by_key("c", "k \U0001f600", {"emb": Text("hi \U0001f600")}, {"t": "\U0001f600"})

    assert request.external_key == "k \U0001f600"
