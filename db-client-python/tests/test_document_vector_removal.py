"""How a document write names the vectors it removes, and keeps (#1567).

A write that names no vector keeps the stored ones, so a document read without its vectors and written back loses
none. A field named with ``None`` (or an empty sequence) is sent with neither values nor text, which the server reads
as a request to remove that field's vector.
"""

from __future__ import annotations

from cyrock_db import _proto_requests as requests
from cyrock_db.types import Text, Vector


def test_upsertDocument_vectorNamedWithNone_isSentWithNeitherValuesNorText() -> None:
    request = requests.upsert_document("c", 1, {"a": None, "b": Vector((1.0, 0.0)), "c": Text("hi")}, {"t": "x"})

    assert "a" in request.vectors
    assert list(request.vectors["a"].values) == []
    assert request.vectors["a"].text == ""
    assert list(request.vectors["b"].values) == [1.0, 0.0]
    assert request.vectors["c"].text == "hi"


def test_upsertDocument_emptySequence_isTheSameRemoval() -> None:
    request = requests.upsert_document("c", 1, {"a": ()}, None)

    assert "a" in request.vectors
    assert list(request.vectors["a"].values) == []


def test_upsertDocument_noVectors_namesNoField() -> None:
    request = requests.upsert_document("c", 1, None, {"t": "x"})

    assert len(request.vectors) == 0
