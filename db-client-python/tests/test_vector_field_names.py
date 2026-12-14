"""The names of a document's vector fields, which a read without vectors still reports (#1630).

Mirrors Java's ``Document.vectorFieldNames()`` and ``NlMatch.vectorFieldNames()``: the names travel in
``vector_field_names`` of the proto whatever ``include_vectors`` says, and a write never sends them.
"""

from __future__ import annotations

from cyrock_db import _proto_converters as converters
from cyrock_db import _proto_requests as requests
from cyrock_db._proto import cyrock_db_data_pb2 as data_pb2
from cyrock_db._proto import cyrock_db_nlsearch_pb2 as nlsearch_pb2
from cyrock_db.types import AUTO_ASSIGN_ID, Document, NlMatch


def test_toDocument_namesWithoutVectors_listsTheNames() -> None:
    proto = data_pb2.DocumentProto(id=1, vector_field_names=["b", "a"])

    document = converters.to_document(proto)

    assert document.vectors == {}
    assert document.vector_field_names == ("a", "b")


def test_toDocument_serverWithoutNames_takesTheNamesFromTheVectors() -> None:
    proto = data_pb2.DocumentProto(id=1)
    proto.vectors["embedding"].values.extend([1.0, 2.0])

    document = converters.to_document(proto)

    assert document.vector_field_names == ("embedding",)


def test_toDocument_documentWithoutVectors_listsNoNames() -> None:
    assert converters.to_document(data_pb2.DocumentProto(id=1)).vector_field_names == ()


def test_document_builtFromVectors_namesTheirFields() -> None:
    document = Document(id=AUTO_ASSIGN_ID, vectors={"b": (1.0,), "a": (2.0,)})

    assert document.vector_field_names == ("a", "b")


def test_document_explicitNames_areKeptSorted() -> None:
    assert Document(id=1, vector_field_names=("b", "a")).vector_field_names == ("a", "b")


def test_upsertBatch_documentWithNames_doesNotSendThem() -> None:
    built = requests.upsert_documents_batch("c1", [Document(id=1, vector_field_names=("a",))])

    assert not hasattr(built.documents[0], "vector_field_names")


def test_toNlSearchResult_matchWithNames_listsTheNames() -> None:
    proto = nlsearch_pb2.NlSearchResponseProto(matches=[
        nlsearch_pb2.NlSearchMatchProto(id=0, score=0.9, vector_field_names=["embedding"]),
        nlsearch_pb2.NlSearchMatchProto(id=1, score=0.5),
    ])

    result = converters.to_nl_search_result(proto)

    assert [each.vector_field_names for each in result.matches] == [("embedding",), ()]


def test_nlMatch_unsortedNames_areSortedLikeADocument() -> None:
    assert NlMatch(id=1, score=0.5, vector_field_names=("b", "a")).vector_field_names == ("a", "b")


def test_nlMatch_withoutNames_hasNone() -> None:
    assert NlMatch(id=1, score=0.5).vector_field_names == ()
