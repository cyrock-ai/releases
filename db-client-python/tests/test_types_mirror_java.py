"""Holds the Python enums to the Java ones they mirror.

Several of these cross the wire as strings - ``StatementClass`` and ``StatementType`` are parsed back
by name - so a member added on the Java side and forgotten here is not a cosmetic divergence: it is a
``KeyError`` in ``_proto_converters`` the first time a server sends it. Reading the Java source is
cruder than a shared fixture, but it needs nothing from the Java build and catches the drift at the
only moment anyone is looking.

Skipped when the reactor is not beside us, which is the case in a published copy of ``client-python``
and in a wheel. Nothing here is asserted about the SDK's behaviour, only about its agreement with a
sibling module that a released artifact no longer has.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cyrock_db.types import (
    ApiKeyStatus,
    Cardinality,
    Direction,
    FusionStrategy,
    GetCommunityMembersRequest,
    GetCommunitySummariesRequest,
    GlobalSearchRequest,
    GraphDefinition,
    MetadataFieldType,
    SimilarityFunction,
    StatementClass,
    StatementType,
    VectorCompression,
)

REPO_ROOT     = Path(__file__).resolve().parents[2]
JAVA_DATA_DIR = REPO_ROOT / "data" / "src" / "main" / "java" / "ai" / "cyrock" / "db" / "data"

pytestmark = pytest.mark.skipif(
    not JAVA_DATA_DIR.is_dir(),
    reason="the reactor's data module is not beside this checkout; nothing to compare against",
)

# An enum constant is a bare identifier at the head of a line inside the enum body, ending in a
# comma, a semicolon, or the closing brace. Deliberately narrow: it must not match a method, a field
# or a switch arm, all of which appear in these files.
_CONSTANT = re.compile(r"^\s{4}([A-Z][A-Z0-9_]*)\s*(?:,|;|$)", re.MULTILINE)


def _java_enum_constants(type_name: str) -> list[str]:
    source = (JAVA_DATA_DIR / f"{type_name}.java").read_text()
    body   = source[source.index("{", source.index(f"enum {type_name}")):]
    return _CONSTANT.findall(body)


@pytest.mark.parametrize(
    ("python_enum", "java_name"),
    [
        (StatementClass,     "StatementClass"),
        (StatementType,      "StatementType"),
        (SimilarityFunction, "SimilarityFunction"),
        (FusionStrategy,     "FusionStrategy"),
        (Direction,          "Direction"),
        (Cardinality,        "Cardinality"),
        (MetadataFieldType,  "MetadataFieldType"),
        (VectorCompression,  "VectorCompression"),
        # Both SDKs carry the SDK-only UNKNOWN; the platform's own enum, without it, is held to the Java SDK's by
        # ApiKeyStatusMirrorTest in the platform module.
        (ApiKeyStatus,       "ApiKeyStatus"),
    ],
)
def test_pythonEnum_comparedToTheJavaEnum_hasTheSameMembers(python_enum: type, java_name: str) -> None:
    java_constants   = _java_enum_constants(java_name)
    python_constants = [member.name for member in python_enum]

    assert java_constants, f"parsed no constants out of {java_name}.java; the parser needs fixing, not the enum"
    assert python_constants == java_constants, (
        f"{python_enum.__name__} has drifted from {java_name}.\n"
        f"  only in Java:   {sorted(set(java_constants) - set(python_constants))}\n"
        f"  only in Python: {sorted(set(python_constants) - set(java_constants))}\n"
        "Order matters too: these cross the wire by name and are read as a list in docs."
    )


def test_everyMemberValue_equalsItsName() -> None:
    """The wire form is the member name, so a value that differs from it is a latent mismatch."""
    for enum_type in (StatementClass, StatementType, SimilarityFunction, FusionStrategy, Direction,
                      Cardinality, MetadataFieldType, VectorCompression):
        for member in enum_type:
            assert member.value == member.name, f"{enum_type.__name__}.{member.name} has value {member.value!r}"


_INT_CONSTANT = re.compile(r"public static final int ([A-Z][A-Z0-9_]*)\s*=\s*([0-9_]+);")


@pytest.mark.parametrize(
    ("python_type", "java_name"),
    [
        (GetCommunitySummariesRequest, "GetCommunitySummariesRequest"),
        (GetCommunityMembersRequest,   "GetCommunityMembersRequest"),
    ],
)
def test_requestLimitConstants_comparedToTheJavaRecord_areTheSame(python_type: type, java_name: str) -> None:
    """The Python default limit is what the SDK sends when the caller gives none, so it must be Java's."""
    source         = (JAVA_DATA_DIR / f"{java_name}.java").read_text()
    java_constants = {name: int(value.replace("_", "")) for name, value in _INT_CONSTANT.findall(source)}

    assert java_constants, f"parsed no constants out of {java_name}.java; the parser needs fixing"
    for name, value in java_constants.items():
        assert getattr(python_type, name, None) == value, f"{python_type.__name__}.{name} differs from Java"
    assert python_type(level=0).limit == java_constants["DEFAULT_LIMIT"]


def test_packageVersion_matchesTheReactorPom() -> None:
    """The Python and Java artifacts are released together and must not carry different versions."""
    import re

    from cyrock_db._version import __version__

    pom   = (REPO_ROOT / "pom.xml").read_text()
    maven = re.search(r"<version>([^<]+)</version>", pom)
    assert maven is not None

    expected = maven[1].strip()
    if expected.endswith("-SNAPSHOT"):
        expected = expected.removesuffix("-SNAPSHOT") + ".dev0"
    assert __version__ == expected, (
        f"pyproject builds {__version__} but the reactor is at {maven[1].strip()}; "
        "re-run scripts/generate_proto.py"
    )


def test_globalSearchRequestDefaults_comparedToTheJavaRecord_areTheSame() -> None:
    """The SDK always sends top_k, the member cap and the expand depth, so a default that differs changes the result."""
    source         = (JAVA_DATA_DIR / "GlobalSearchRequest.java").read_text()
    java_constants = {name: int(value.replace("_", "")) for name, value in _INT_CONSTANT.findall(source)}
    request        = GlobalSearchRequest(query="q")

    assert request.top_k == GlobalSearchRequest.DEFAULT_TOP_K == java_constants["DEFAULT_TOP_K"]
    assert request.max_members_per_community == GlobalSearchRequest.DEFAULT_MAX_MEMBERS == java_constants[
        "DEFAULT_MAX_MEMBERS"
    ]
    assert request.expand_depth == GlobalSearchRequest.DEFAULT_EXPAND_DEPTH == java_constants[
        "DEFAULT_EXPAND_DEPTH"
    ]


def test_searchBeamWidthBounds_comparedToTheJavaConstants_areTheSame() -> None:
    """The SDK refuses a width outside the range at construction, so a drifted bound refuses or lets through wrongly."""
    from cyrock_db.types._definitions import MAX_SEARCH_BEAM_WIDTH, MIN_SEARCH_BEAM_WIDTH

    source         = (JAVA_DATA_DIR / "SearchBeamWidth.java").read_text()
    java_constants = {name: int(value.replace("_", "")) for name, value in _INT_CONSTANT.findall(source)}

    assert java_constants["MIN"] == MIN_SEARCH_BEAM_WIDTH
    assert java_constants["MAX"] == MAX_SEARCH_BEAM_WIDTH


_BUILDER_DEFAULT = re.compile(r"private\s+\w+\s+(enableTemporalTracking|autoLinkThreshold)\s*=\s*([^;\s]+)\s*;")


def test_graphDefinitionDefaults_comparedToTheJavaBuilder_areTheSame() -> None:
    """The SDK always sends both, so a Python default that differs from Java's changes the graph."""
    source   = (JAVA_DATA_DIR / "GraphDefinition.java").read_text()
    defaults = dict(_BUILDER_DEFAULT.findall(source))
    python   = GraphDefinition(name="g")

    assert set(defaults) == {"enableTemporalTracking", "autoLinkThreshold"}, "the builder parse needs fixing"
    assert python.enable_temporal_tracking is (defaults["enableTemporalTracking"] == "true")
    assert python.auto_link_threshold == pytest.approx(float(defaults["autoLinkThreshold"].rstrip("fF")))
