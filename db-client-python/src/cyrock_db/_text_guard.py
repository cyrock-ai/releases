"""One check for every string a request carries: an unpaired UTF-16 surrogate is refused, naming where it is (#1537).

A text cut by UTF-16 length - ``title[:12]`` over an emoji cannot do it in Python, but a string that came through a
JSON ``\\ud83d`` escape or a UTF-16 decoder can - may hold the first half of a surrogate pair. It has no UTF-8 form, and
the protobuf runtime fails on it where a field is assigned, with an error that names no field. The Java client refuses
the same inputs for every string of every request (``ProtoStringsInterceptor``); here every public request builder is
wrapped with :func:`guarded`, which walks its arguments - strings, mapping keys and values, sequences, dataclasses -
and raises a :class:`ValueError` that names the argument, the dataclass field or the key. The facades build every
request through those builders, so no operation has to remember the check.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
from collections.abc import Callable, Mapping, Sequence, Set
from typing import Any, TypeVar, cast

__all__ = ["guarded", "require_well_formed"]

_F = TypeVar("_F", bound=Callable[..., Any])


def _unpaired(text: str) -> int:
    """The index of the first surrogate in ``text``, -1 if it has none.

    A Python ``str`` holds a pair as one character, so any surrogate code point is an unpaired one.
    """
    for index, character in enumerate(text):
        if "\ud800" <= character <= "\udfff":
            return index
    return -1


def require_well_formed(subject: str, text: str) -> None:
    """Refuses ``text`` if it holds an unpaired surrogate.

    :param subject: what the text is, for the message.
    :raises ValueError: naming ``subject``.
    """
    index = _unpaired(text)
    if index >= 0:
        raise ValueError(
            f"{subject} holds an unpaired UTF-16 surrogate (U+{ord(text[index]):04X} at index {index}), "
            "which cannot be carried as UTF-8 text; cut the text at a character boundary."
        )


def _walk(path: str, value: Any) -> None:
    if isinstance(value, str):
        require_well_formed(f"The request field '{path}'", value)
    elif value is None or isinstance(value, bool | int | float | bytes | bytearray | memoryview):
        return
    elif isinstance(value, Mapping):
        for key, element in value.items():
            if isinstance(key, str):
                require_well_formed(f"A key of the request field '{path}'", key)
            _walk(f"{path}[{ascii(key)}]", element)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for each in dataclasses.fields(value):
            _walk(f"{path}.{each.name}", getattr(value, each.name))
    elif isinstance(value, Sequence | Set):
        # An embedding is a long run of floats with nothing to check: one pass at C speed tells it from a list that
        # holds a text, which is walked element by element.
        if isinstance(value, Sequence) and all(type(element) is float for element in value):
            return
        for index, element in enumerate(value):
            _walk(f"{path}[{index}]", element)


def guarded(function: _F) -> _F:
    """Wraps a request builder so that it refuses a text with an unpaired surrogate in any argument.

    :raises ValueError: from the wrapped builder, naming the argument or the field of it that holds the text.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        for name, value in signature.bind(*args, **kwargs).arguments.items():
            _walk(name, value)
        return function(*args, **kwargs)

    return cast(_F, wrapper)
