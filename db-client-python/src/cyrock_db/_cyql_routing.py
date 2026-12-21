"""Classifies a CyQL statement well enough to route it, without parsing it.

``execute``, ``execute_collection``, ``query`` and ``query_collection`` decide client-side whether a
statement belongs to the project (control plane) or to a graph or collection (data plane). The Java
client answers that by parsing: ``Cyql.parseStatement(...).statementClass()``. That parser is sixty
files and is not ported here.

It does not need to be. A statement's class is decided by its leading keyword phrase, and the routing
decision is binary - project-scoped DDL, or everything else - so recognising the eight project-scoped
openings is enough. Everything unrecognised routes to the resource, which is where a plain ``MATCH``,
``INSERT``, ``LOAD CSV`` or ``ALTER`` belongs anyway, and where an unparseable statement should go so
that the server produces the syntax error rather than this module guessing at one.

**``CREATE`` is the trap.** ``CREATE GRAPH g`` is project-scoped DDL; ``CREATE (n:Label)`` is a data
write. The same holds for ``DROP``. So the classifier reads two words, never one, and a bare
``CREATE`` falls through to the data plane - which is correct, and is why the recognised set is
written as pairs rather than as a set of first words.

Drift is guarded by ``tests/test_cyql_routing.py``, which reads a fixture the Java build generates
from the real parser. A grammar change that reclassifies a statement fails the Python build too.
"""

from __future__ import annotations

import re

from .types import StatementClass

__all__ = ["is_project_scoped", "statement_class"]

# The (first, second) keyword pairs whose statements execute on the platform server, which owns the
# resource definitions. Everything else executes on a data server that serves the resource.
_PROJECT_SCOPED: frozenset[tuple[str, str]] = frozenset({
    ("CREATE",   "GRAPH"),
    ("CREATE",   "COLLECTION"),
    ("DROP",     "GRAPH"),
    ("DROP",     "COLLECTION"),
    ("SHOW",     "GRAPHS"),
    ("SHOW",     "COLLECTIONS"),
    ("DESCRIBE", "GRAPH"),
    ("DESCRIBE", "COLLECTION"),
})

# What the CyQL lexer skips between tokens, and nothing more: its WS rule ([ \t\r\n]+), its LINE_COMMENT rule
# ('//' to the end of the line) and its BLOCK_COMMENT rule ('/*' to the first '*/'). '--' is the relationship
# shorthand (a)--(b) since #1326, not a comment, so a statement opening with one is left for the server to reject
# rather than classified past it, and so is an unterminated '/*'. The skipping is a plain scan, not a regular
# expression: a pattern that repeats comment alternatives can backtrack exponentially on a run of comments
# followed by something that is not a word, such as CREATE/**/.../**/(n).
_WHITESPACE: frozenset[str] = frozenset(" \t\r\n")

# A keyword lexes as an identifier ([a-zA-Z_][a-zA-Z0-9_]*), so it ends where such a run ends: CREATE(n) opens with
# CREATE, and GRAPH// with GRAPH.
_WORD = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")

# The end of a // comment: the first carriage return or line feed, found in one scan.
_LINE_END = re.compile(r"[\r\n]")


def _skip_ignored(statement: str,
                  position:  int) -> int:
    """The position of the next token at or after ``position``, past whitespace and comments.

    Linear in the length of what it skips. An unterminated ``/*`` is not skipped, so the caller finds no word there.
    """
    length: int = len(statement)
    while position < length:
        if statement[position] in _WHITESPACE:
            position += 1
        elif statement.startswith("//", position):
            line_end = _LINE_END.search(statement, position)
            position = line_end.start() if line_end is not None else length
        elif statement.startswith("/*", position):
            close = statement.find("*/", position + 2)
            if close == -1:
                return position
            position = close + 2
        else:
            return position
    return position


def _leading_words(statement: str) -> tuple[str, str]:
    """The first two keyword-shaped tokens, upper-cased, skipping whitespace and ``//`` and ``/* */`` comments.

    A missing word comes back empty rather than raising; so does a word that is not the next token, as
    in ``CREATE (n)``, whose second token is a parenthesis.
    """
    text:     str       = statement or ""
    words:    list[str] = []
    position: int       = 0
    while len(words) < 2:
        word = _WORD.match(text, _skip_ignored(text, position))
        if word is None:
            break
        words.append(word.group(0).upper())
        position = word.end()
    words.extend([""] * (2 - len(words)))
    return (words[0], words[1])


def is_project_scoped(statement: str) -> bool:
    """Whether this statement executes on the platform server rather than on a resource.

    The only question the routing methods actually ask. Anything unrecognised is not project-scoped.
    """
    return _leading_words(statement) in _PROJECT_SCOPED


def statement_class(statement: str) -> StatementClass | None:
    """The statement's routing class, as far as keywords can tell, or ``None`` if they cannot.

    ``None`` is returned rather than a guess for anything past the project-scoped set and the two
    resource-scoped ``ALTER`` forms: telling ``MATCH ... SET`` (a write) from ``MATCH ... RETURN``
    (a read) needs the parser, and this module deliberately does not have one. Routing never needs
    that distinction - both go to the resource - so :func:`is_project_scoped` is what the client
    calls. This function exists for the drift fixture, which can check what is claimed and skip what
    is not.
    """
    first, second = _leading_words(statement)
    if (first, second) in _PROJECT_SCOPED:
        return StatementClass.PROJECT_SCOPED_DDL
    if first == "ALTER" and second == "GRAPH":
        return StatementClass.GRAPH_SCOPED_DDL
    if first == "ALTER" and second == "COLLECTION":
        return StatementClass.COLLECTION_SCOPED_DDL
    return None
