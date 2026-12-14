"""Numpy scalars, pandas missing values and unsupported types in the value codec (#1599, #1600, #1280).

The fakes below stand in for numpy and pandas, which are not dependencies of the SDK: the codec recognises
them by the numbers ABCs and by class name and module, so a fake with the same shape exercises the same paths.
The ``importorskip`` tests run against the real libraries where they are installed.
"""

from __future__ import annotations

import numbers
import uuid
from datetime import datetime
from typing import Any

import pytest

from cyrock_db._values_codec import from_value, to_struct, to_value


def _round_trip(value: Any) -> Any:
    return from_value(to_value(value))


class _Dtype:
    def __init__(self, kind: str) -> None:
        self.kind = kind


class _FakeInt64:
    """What ``numpy.int64`` looks like to the codec: registered as ``numbers.Integral``, not an ``int``."""

    def __init__(self, value: int) -> None:
        self._value = value

    def __int__(self) -> int:
        return self._value

    def __index__(self) -> int:
        return self._value


numbers.Integral.register(_FakeInt64)


class _FakeFloat32:
    """What ``numpy.float32`` looks like to the codec: registered as ``numbers.Real``, not a ``float``."""

    def __init__(self, value: float) -> None:
        self._value = value

    def __float__(self) -> float:
        return self._value


numbers.Real.register(_FakeFloat32)


class _FakeNumpyBool:
    """``numpy.bool_``: not registered with ``numbers``, told apart by module and dtype kind."""

    dtype = _Dtype("b")

    def __init__(self, value: bool) -> None:
        self._value = value

    def __bool__(self) -> bool:
        return self._value


_FakeNumpyBool.__module__ = "numpy"


class _FakeNumpyArray:
    """``numpy.ndarray``: ``tolist()`` hands over Python values (a nested list for more dimensions)."""

    def __init__(self, kind: str, values: list[Any]) -> None:
        self.dtype = _Dtype(kind)
        self._values = values

    def tolist(self) -> list[Any]:
        return self._values


_FakeNumpyArray.__module__ = "numpy"


class _FakeNumpyBoolArray(_FakeNumpyArray):
    """A boolean ``numpy.ndarray``: its truth value is ambiguous, so ``bool()`` of it raises."""

    ndim = 1

    def __init__(self, values: list[Any]) -> None:
        super().__init__("b", values)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous.")


_FakeNumpyBoolArray.__module__ = "numpy"

_NAType = type("NAType", (), {"__module__": "pandas._libs.missing"})
_NaTType = type("NaTType", (datetime,), {"__module__": "pandas._libs.tslibs.nattype"})


def test_toValue_integralAbcScalar_isAnIntValue() -> None:
    encoded = to_value(_FakeInt64(2024))
    assert encoded.WhichOneof("kind") == "int_value"
    assert encoded.int_value == 2024


def test_toValue_integralAbcScalarBeyondInt64_isItsExactText() -> None:
    assert _round_trip(_FakeInt64(2**70)) == str(2**70)


def test_toValue_realAbcScalar_isADoubleValue() -> None:
    encoded = to_value(_FakeFloat32(0.75))
    assert encoded.WhichOneof("kind") == "double_value"
    assert encoded.double_value == 0.75


def test_toValue_numpyBool_isABoolValue() -> None:
    assert _round_trip(_FakeNumpyBool(True)) is True
    assert _round_trip(_FakeNumpyBool(False)) is False


def test_toValue_listOfIntegralAbcScalars_isAListOfInts() -> None:
    assert _round_trip([_FakeInt64(1), _FakeInt64(2)]) == [1, 2]


def test_toValue_numpyArray_isAList() -> None:
    assert _round_trip(_FakeNumpyArray("i", [1, 2, 3])) == [1, 2, 3]
    assert _round_trip(_FakeNumpyArray("f", [0.5, 1.5])) == [0.5, 1.5]
    assert _round_trip(_FakeNumpyArray("i", [[1], [2]])) == [[1], [2]]


def test_toValue_numpyBoolArray_isAListOfBools() -> None:
    assert _round_trip(_FakeNumpyBoolArray([True, False])) == [True, False]


def test_toValue_zeroDimensionalNumpyArray_isItsScalar() -> None:
    array = _FakeNumpyArray("i", 7)  # type: ignore[arg-type]
    array.ndim = 0  # type: ignore[attr-defined]
    assert _round_trip(array) == 7


def test_toValue_numpyArrayOfAnUnsupportedKind_isRefused() -> None:
    with pytest.raises(TypeError, match="numpy"):
        to_value(_FakeNumpyArray("M", []))


def test_toValue_pandasNA_isNull() -> None:
    assert to_value(_NAType()).WhichOneof("kind") == "null_value"


def test_toValue_pandasNaT_isNullNotADatetime() -> None:
    assert to_value(_NaTType(1970, 1, 1)).WhichOneof("kind") == "null_value"


def test_toStruct_pandasNA_isAPresentNullNotTheText() -> None:
    decoded = from_value(to_value({"author": _NAType()}))
    assert decoded == {"author": None}


def test_toValue_uuid_isItsText() -> None:
    identifier = uuid.UUID("00000000-0000-0000-0000-000000000001")
    assert _round_trip(identifier) == str(identifier)


def test_toStruct_unsupportedType_isRefusedNamingTheKeyAndTheType() -> None:
    with pytest.raises(TypeError) as refused:
        to_struct({"window": object()})
    assert "'window'" in str(refused.value)
    assert "object" in str(refused.value)


def test_toStruct_unsupportedTypeInAList_isRefusedNamingTheElement() -> None:
    with pytest.raises(TypeError, match=r"'skus\[1\]'"):
        to_struct({"skus": ["a", object()]})


def test_toStruct_unsupportedTypeInAMap_isRefusedNamingThePath() -> None:
    with pytest.raises(TypeError, match=r"'m\.k'"):
        to_struct({"m": {"k": object()}})


def test_toValue_unsupportedTypeAtTheTop_isRefused() -> None:
    with pytest.raises(TypeError, match="cannot be sent"):
        to_value(object())


def test_toValue_realNumpyScalars_areNumbers() -> None:
    numpy = pytest.importorskip("numpy")
    assert to_value(numpy.int64(2024)).int_value == 2024
    assert to_value(numpy.int32(7)).int_value == 7
    assert to_value(numpy.uint8(7)).int_value == 7
    assert to_value(numpy.float32(0.75)).double_value == 0.75
    assert _round_trip(numpy.bool_(True)) is True
    assert _round_trip(numpy.array([1, 2, 3])) == [1, 2, 3]
    assert _round_trip(numpy.array([True, False])) == [True, False]
    assert _round_trip(numpy.array(7)) == 7
    assert _round_trip([numpy.int64(1), numpy.float32(0.5)]) == [1, 0.5]
    with pytest.raises(TypeError):
        to_value(numpy.datetime64("2024-01-01"))


def test_toValue_realPandasMissingValues_areNull() -> None:
    pandas = pytest.importorskip("pandas")
    assert to_value(pandas.NA).WhichOneof("kind") == "null_value"
    assert to_value(pandas.NaT).WhichOneof("kind") == "null_value"
    papers = pandas.DataFrame({"author": ["Ada", None]}, dtype="string")
    assert to_value(papers.loc[1, "author"]).WhichOneof("kind") == "null_value"
    assert _round_trip(papers["author"]) == ["Ada", None]
    assert _round_trip(pandas.Timestamp("2024-01-02T03:04:05")) == "2024-01-02T03:04:05"
