"""The ``CyrockValue`` wire codec: Python values to and from the shared value type.

The Python counterpart of ``CyrockValues`` (``proto/src/main/java/ai/cyrock/db/proto/value``). This
is the encoding for everything a caller supplies - node, edge and document metadata, CyQL row values
and query parameters - so it is worth stating why the wire type is not
``google.protobuf.Value``: that type inherits JSON's single numeric kind, a double, and this system
offers a ``LONG`` distinct from ``INTEGER``. A LONG past 2^53 does not survive a double, and used to
be rounded silently, with no exception and no warning. That is issue #121, and this codec exists to
make it impossible.

**Two ordering traps, both load-bearing.**

``bool`` is checked before ``int`` because in Python ``bool`` *is* a subclass of ``int``:
``isinstance(True, int)`` is ``True``. Check ints first and ``True`` goes out as ``int_value=1`` and
comes back as ``1``. The Java codec puts ``Boolean`` ahead of its ``Number`` branch for a different
reason - a ``Boolean`` is not a ``Number`` there - but the consequence of getting it wrong is the
same silent type change this whole type exists to prevent.

``str`` and ``bytes`` are checked before the sequence branch because both are sequences in Python. A
string would otherwise be encoded as a list of one-character strings.

**Integers wider than int64.** Python integers are arbitrary precision, so this is routine here
rather than exotic: an ``int`` that does not fit a signed 64-bit field is encoded as its exact
decimal text, matching what the Java codec does with a large ``BigInteger``. Text keeps every digit;
a double would drop most of them. The value reads back as a string, which is lossy in type but not
in magnitude - the alternative is to be wrong about the number itself.

**Temporal values** cross as ISO-8601 text, as the Java codec's ``toString`` arm sends ``LocalDate``,
``LocalTime``, ``LocalDateTime`` and ``Instant``, because that is what the server's
``MetadataFieldType.coerce`` parses back. ``str(datetime)`` is not that text - it separates date and
time with a space, which ``LocalDateTime.parse`` and ``Instant.parse`` both reject - so each type is
encoded explicitly: a naive ``datetime`` as a local date-time (``2024-01-02T10:15:30``, Java's
``LocalDateTime``), a timezone-aware one as the instant it denotes, in UTC with a ``Z``
(``2024-01-02T09:15:30Z``, Java's ``Instant``), a ``date`` as ``LocalDate`` and a naive ``time`` as
``LocalTime``. The text is the one Java's ``toString`` prints, not ``isoformat``'s: the fraction has
3 or 6 digits, as few as hold it (``.123``, not ``.123000``), and a local time or date-time without
seconds stops at the minutes (``10:15``). It matters where the value lands in a ``STRING`` field,
which stores the text as sent. A timezone-aware ``time`` is refused: ``LocalTime`` has no offset and
the server cannot parse one. A ``datetime`` is checked before ``date`` because it is a subclass of
it.

**Numpy and pandas values** are recognised without importing either library, which are not dependencies of the SDK.
Numpy registers its integer and floating-point scalars with ``numbers.Integral`` and ``numbers.Real`` (``numpy.int64``
is not an ``int``, ``numpy.float32`` is not a ``float``), so those are encoded as ``int`` and ``float``; ``numpy.bool_``
and an ``ndarray`` or a pandas ``Series`` or ``Index`` are recognised by their module and ``dtype.kind`` and encoded
as a bool and a list (#1599). A pandas missing value, ``pandas.NA`` or ``pandas.NaT``, is encoded as null like
``None``, and must be checked before the temporal branch because ``NaT`` is a ``datetime`` (#1600).

**A type with no wire form is refused**, with a ``TypeError`` naming the key and the type, as the Java codec's strict
encoder does with an ``IllegalArgumentException`` (#1280), instead of being sent as
``str(value)``: such a text is what a numpy scalar and ``pandas.NA`` used to become, and neither a filter nor a typed
field can use it.
"""

from __future__ import annotations

import numbers
import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Any

from ._proto import cyrock_db_value_pb2 as value_pb2

__all__ = ["from_struct", "from_value", "to_struct", "to_value"]

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def to_value(value: Any) -> Any:
    """Encodes one Python value as a ``CyrockValue``.

    :raises TypeError: if the value, or an element of it, has a type with no wire form.
    """
    return _encode(value, None)


def _encode(
    value: Any,
    name:  str | None,
) -> Any:
    """Encodes ``value``; ``name`` is the path of the value in the enclosing struct, for the error message."""
    encoded = value_pb2.CyrockValue()

    if value is None or _is_pandas_missing(value):
        # Presence-only: the payload is never read, only the field being set means anything. Before the temporal
        # branch, because pandas.NaT is a datetime.
        encoded.null_value = True
    elif isinstance(value, bool):
        # Before int. See the module docstring.
        encoded.bool_value = value
    elif isinstance(value, int):
        _set_integer(encoded, value)
    elif isinstance(value, float):
        encoded.double_value = value
    elif isinstance(value, str):
        # Before the sequence branch: a str is a Sequence.
        encoded.string_value = value
    elif isinstance(value, bytes | bytearray | memoryview):
        # Carried as bytes, not as a base64 string.
        encoded.bytes_value = bytes(value)
    elif isinstance(value, Decimal):
        # Arbitrary precision by definition: neither int64 nor double can be relied on to hold one, so
        # the exact text is the only encoding that does not quietly change the value. "f" is
        # Python's plain-string format - no exponent - matching BigDecimal.toPlainString.
        encoded.string_value = format(value, "f")
    elif isinstance(value, datetime | date | time):
        encoded.string_value = _temporal_text(value)
    elif isinstance(value, Mapping):
        encoded.struct_value.CopyFrom(_to_struct(value, "" if name is None else name + "."))
    elif isinstance(value, Sequence | set | frozenset):
        encoded.list_value.CopyFrom(_to_list(value, name))
    elif isinstance(value, uuid.UUID):
        encoded.string_value = str(value)
    elif isinstance(value, numbers.Integral):
        # numpy.int8 ... numpy.uint64, which are not int subclasses but are registered here.
        _set_integer(encoded, int(value))
    elif isinstance(value, numbers.Real) and not isinstance(value, numbers.Rational):
        # numpy.float16 and numpy.float32; a Fraction is exact where a double is not, so it is not sent as one.
        encoded.double_value = float(value)
    elif _numpy_kind(value) == "b" and getattr(value, "ndim", 0) == 0:
        # Scalars only: bool() of a boolean array is ambiguous and raises, so arrays fall through to the list branch.
        encoded.bool_value = bool(value)
    elif _is_array_like(value) and getattr(value, "ndim", 1) == 0:
        # A zero-dimensional array: tolist() hands back the scalar itself, which is encoded as that scalar.
        return _encode(value.tolist(), name)
    elif _is_array_like(value):
        encoded.list_value.CopyFrom(_to_list(value.tolist(), name))
    else:
        where = "A value" if name is None else f"Value '{name}'"
        raise TypeError(
            f"{where} has the type {type(value).__module__}.{type(value).__qualname__}, which cannot be sent. "
            "Use a str, bool, int, float, bytes, Decimal, date, time, datetime, UUID, or a dict, list, tuple or set "
            "of those (numpy numbers, bools and arrays and pandas missing values are converted)."
        )

    return encoded


def _set_integer(
    encoded: Any,
    value:   int,
) -> None:
    if INT64_MIN <= value <= INT64_MAX:
        encoded.int_value = value
    else:
        # Wider than int64. Exact text rather than a double that would lose digits.
        encoded.string_value = str(value)


def _is_pandas_missing(value: Any) -> bool:
    """``pandas.NA`` and ``pandas.NaT``, told apart by class name and module so that pandas is not imported."""
    kind = type(value)
    return kind.__module__.startswith("pandas") and kind.__name__ in ("NAType", "NaTType")


def _numpy_kind(value: Any) -> str | None:
    """The ``dtype.kind`` of a numpy scalar or array, ``None`` for anything else."""
    if not type(value).__module__.startswith("numpy"):
        return None
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    return kind if isinstance(kind, str) else None


def _is_array_like(value: Any) -> bool:
    """A numpy array of numbers, bools or text, or a pandas ``Series`` or ``Index``; ``tolist()`` gives its values.

    A numpy array of another kind (datetimes, objects) is not accepted: ``tolist()`` turns a nanosecond datetime64
    into an integer, which would be a different value.
    """
    module = type(value).__module__
    if module.startswith("numpy"):
        return _numpy_kind(value) in ("b", "i", "u", "f", "U", "S") and callable(getattr(value, "tolist", None))
    if module.startswith("pandas"):
        return type(value).__name__ in ("Series", "Index") and callable(getattr(value, "tolist", None))
    return False


def _temporal_text(value: datetime | date | time) -> str:
    """The ISO-8601 text the Java codec sends for the matching ``java.time`` type. See the module docstring.

    :raises ValueError: if ``value`` is a timezone-aware ``time``, which ``LocalTime`` cannot carry.
    """
    if isinstance(value, datetime):
        # Before date: a datetime is a date.
        if value.utcoffset() is None:
            return value.date().isoformat() + "T" + _java_time_text(value.time(), always_seconds=False)
        instant = value.astimezone(timezone.utc)
        # Instant.toString always prints the seconds, unlike LocalDateTime.
        return instant.date().isoformat() + "T" + _java_time_text(instant.time(), always_seconds=True) + "Z"
    if isinstance(value, time):
        if value.utcoffset() is not None:
            raise ValueError(f"a time with a time zone cannot be sent, the server's TIME has none: {value}")
        return _java_time_text(value, always_seconds=False)
    return value.isoformat()


def _java_time_text(
    value:          time,
    always_seconds: bool,
) -> str:
    """``HH:mm[:ss[.fff|.ffffff]]`` as ``LocalTime.toString`` prints it (seconds always, for an ``Instant``)."""
    text = f"{value.hour:02d}:{value.minute:02d}"
    if not always_seconds and value.second == 0 and value.microsecond == 0:
        return text
    text += f":{value.second:02d}"
    if value.microsecond == 0:
        return text
    if value.microsecond % 1000 == 0:
        return text + f".{value.microsecond // 1000:03d}"
    return text + f".{value.microsecond:06d}"


def _to_list(
    values: Any,
    name:   str | None,
) -> Any:
    encoded = value_pb2.CyrockList()
    for index, element in enumerate(values):
        encoded.values.append(_encode(element, None if name is None else f"{name}[{index}]"))
    return encoded


def to_struct(mapping: Mapping[Any, Any] | None) -> Any:
    """Encodes a mapping as a ``CyrockStruct``. Keys are stringified, as on the Java side.

    :raises TypeError: naming the key and the type of a value that has no wire form.
    :raises ValueError: for a text with an unpaired surrogate or a timezone-aware ``time``.
    """
    return _to_struct(mapping, "")


def _to_struct(
    mapping: Mapping[Any, Any] | None,
    prefix:  str,
) -> Any:
    encoded = value_pb2.CyrockStruct()
    if mapping:
        for key, value in mapping.items():
            name = str(key)
            try:
                encoded.fields[name].CopyFrom(_encode(value, prefix + name))
            except UnicodeEncodeError as unencodable:
                # A text cut inside an emoji leaves an unpaired surrogate, which has no UTF-8 form. Refused, naming the
                # field, as the Java client and the server do (#1537), instead of an error that names no field.
                raise ValueError(
                    f"Field '{name}' holds an unpaired UTF-16 surrogate, which cannot be carried as UTF-8 text; "
                    "cut the text at a character boundary."
                ) from unencodable
    return encoded


def from_value(value: Any) -> Any:
    """Decodes a ``CyrockValue``."""
    if value is None:
        return None

    kind = value.WhichOneof("kind")
    if kind is None or kind == "null_value":
        # `None` covers both the explicit null and a kind this build does not know, which is what a
        # newer peer sending a new kind looks like. Not an exception: one unreadable field should not
        # cost the caller the whole message.
        return None
    if kind == "string_value":
        return value.string_value
    if kind == "int_value":
        return value.int_value
    if kind == "double_value":
        return value.double_value
    if kind == "bool_value":
        return value.bool_value
    if kind == "bytes_value":
        return value.bytes_value
    if kind == "list_value":
        return [from_value(element) for element in value.list_value.values]
    if kind == "struct_value":
        return from_struct(value.struct_value)
    return None


def from_struct(struct: Any) -> dict[str, Any]:
    """Decodes a ``CyrockStruct`` into a plain dict."""
    if struct is None:
        return {}
    return {key: from_value(value) for key, value in struct.fields.items()}
