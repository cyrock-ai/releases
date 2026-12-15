"""The keyword classifier skips exactly what the CyQL lexer skips: whitespace, ``//`` and ``/* */`` comments.

``tests/test_cyql_routing.py`` holds the classifier to the parser's fixture, but every fixture entry is
one line without a comment, so it cannot see how the leading keywords are found. The grammar's
``LINE_COMMENT`` is ``'//' ~[\\r\\n]*`` and its ``BLOCK_COMMENT`` is ``'/*' .*? '*/'``. ``--`` is the
relationship shorthand ``(a)--(b)`` since #1326, not a comment. A router that skips some other form, or
misses one of these, sends a commented ``CREATE GRAPH`` to the data plane, which refuses it.

These need no fixture, so unlike that module they run in a published copy too.
"""

from __future__ import annotations

import time

import pytest

from cyrock_db._cyql_routing import is_project_scoped, statement_class
from cyrock_db.types import StatementClass


@pytest.mark.parametrize(
    "statement",
    [
        "// note\nCREATE GRAPH g",
        "// first\n// second\r\n  CREATE GRAPH g",
        "CREATE // the kind follows\nGRAPH g",
        "\t\r\n//\nSHOW GRAPHS",
        "DROP GRAPH// trailing\n",
        "describe collection c // lower case",
        "/* note */ CREATE GRAPH g",
        "/* a block\n   over lines */\nCREATE /* inline */ GRAPH g",
    ],
)
def test_isProjectScoped_leadingOrInterleavedComments_areSkipped(statement: str) -> None:
    assert is_project_scoped(statement) is True


@pytest.mark.parametrize(
    "statement",
    [
        "-- not a CyQL comment\nCREATE GRAPH g",
        "// CREATE GRAPH g",
        "/* CREATE GRAPH g */",
        "/* unterminated CREATE GRAPH g",
        "CREATE (n:Label)",
        "CREATE(n:Label)",
        "// note\nCREATE (n:Label)",
        "",
    ],
)
def test_isProjectScoped_dashDashOrACommentedOutKeywordOrADataWrite_isNotProjectScoped(statement: str) -> None:
    """``--`` is no comment since #1326; the server, not the router, reports a stray one as a syntax error."""
    assert is_project_scoped(statement) is False


def test_statementClass_lineCommentBeforeAlter_classifiesByTheKeyword() -> None:
    assert statement_class("// migrate\nALTER GRAPH g ADD NODE FIELD x STRING") is StatementClass.GRAPH_SCOPED_DDL


def test_isProjectScoped_manyConsecutiveCommentsBeforeANonWord_answersInLinearTime() -> None:
    """A run of comments followed by something that is not a word used to backtrack exponentially (24: ~1 s)."""
    statement = "CREATE" + "/**/" * 200 + "(n)"

    started = time.perf_counter()
    result  = is_project_scoped(statement)
    elapsed = time.perf_counter() - started

    assert result is False
    assert elapsed < 0.5, f"routing took {elapsed:.3f} s"


def test_isProjectScoped_manyConsecutiveCommentsBetweenTheKeywords_areSkipped() -> None:
    assert is_project_scoped("CREATE" + "/**/" * 200 + "GRAPH g") is True


def test_isProjectScoped_manyLineCommentsWithoutCarriageReturns_answersInLinearTime() -> None:
    """Each // comment used to search the whole rest of the statement for a carriage return, so routing was
    quadratic in the number of LF-only line comments."""
    statement = "CREATE" + "\n// note" * 200_000 + "\nGRAPH g"

    started = time.perf_counter()
    result  = is_project_scoped(statement)
    elapsed = time.perf_counter() - started

    assert result is True
    assert elapsed < 0.5, f"routing took {elapsed:.3f} s"
