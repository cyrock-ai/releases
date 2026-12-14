"""Refuses calls on a client that has been closed.

Mirrors the ``IllegalStateException`` ``client-java``'s closed-client interceptor throws, so both SDKs say
the same thing in the same kind of exception: a programming error, which no retry cures, and not a
``CyrockDbClientException`` - least of all a retryable one, as the "server unavailable" a closed channel would
otherwise report.

The check sits in front of everything else, because what lies behind it is not safe to call: grpcio registers a
method on its channel the first time the method is called, and does so on a closed channel by crashing the
interpreter with a segmentation fault (#1301). Which call dies depends on which method happens to come first
after the close, so the guard has to stop all of them.

It cannot stop a call that passed the check an instant before another thread closed the client. That window is
inherent in closing a client other threads are still using, and is the caller's to avoid.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import grpc

__all__ = ["CLOSED_MESSAGE", "ClosedGuardInterceptor", "closed_error"]

CLOSED_MESSAGE = "The client is closed"


def closed_error() -> RuntimeError:
    """The error every operation on a closed client raises."""
    return RuntimeError(CLOSED_MESSAGE)


class ClosedGuardInterceptor(grpc.UnaryUnaryClientInterceptor, grpc.UnaryStreamClientInterceptor):
    """Raises :func:`closed_error` for every call once ``is_closed`` says so, unary or streaming."""

    def __init__(self, is_closed: Callable[[], bool]) -> None:
        self._is_closed = is_closed

    def intercept_unary_unary(self, continuation: Any, client_call_details: Any, request: Any) -> Any:
        if self._is_closed():
            raise closed_error()
        return continuation(client_call_details, request)

    def intercept_unary_stream(self, continuation: Any, client_call_details: Any, request: Any) -> Any:
        if self._is_closed():
            raise closed_error()
        return continuation(client_call_details, request)
