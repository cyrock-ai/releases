"""Exchanges an API key for a short-lived JWT, and keeps it fresh.

A port of ``client-java``'s ``GrpcTokenManager``, including the parts that are not obvious.

**Refreshes are coalesced.** The cache holds the exchange itself rather than its result, so the
first caller to find the token missing or expired starts one exchange and everyone arriving while it
is in flight waits on that same one. This matters because a token expires for everybody at once: fan
out a few hundred calls just after expiry and the naive alternative - a lock held across the exchange
RPC - queues every one of them behind a round trip it could have shared.

**A failed exchange is not cached.** It is evicted *before* the waiting callers are failed, so the
next call starts a fresh exchange rather than replaying the failure for the rest of the token's
notional lifetime. An exchange in flight is never stale, so an entry left in place after failing
would be handed to every later caller for the life of the process. That is the one failure here that
is unrecoverable rather than merely wrong, which is why every failure path routes through
:meth:`_fail`.

**No caller owns an exchange it shares.** An exchange that ends without an answer - not a failure the server
reported, but the caller running it being interrupted or its task cancelled - is evicted and resolved
like any other failure, so it cannot stay cached unresolved and never stale (#1456, #1458). The
blocking manager hands such an exchange over: its waiters do not fail with the interrupted caller's
interrupt, one of them runs the exchange again. The asyncio manager runs the exchange as a task of its
own, so no caller's cancellation reaches it, and every waiter awaits it through ``asyncio.shield`` so a
cancelled waiter cancels itself and nobody else (#1456, #1457).

Both managers can be closed, after which asking for a token fails at once with :class:`RuntimeError`
rather than reaching a channel that is gone (#1301).

This class is thread-safe.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import Future

import grpc

from ._auth import API_KEY_HEADER
from ._closed_guard import closed_error
from ._proto import cyrock_db_platform_pb2 as platform_pb2
from ._proto import cyrock_db_platform_pb2_grpc as platform_grpc
from .exceptions import (
    CyrockDbClientException,
    UnauthorizedException,
    UnavailableException,
    from_rpc_error,
)

__all__ = ["AsyncTokenManager", "TokenManager"]

LOG = logging.getLogger(__name__)

# Refresh this long before the server's stated expiry, so a token is never used on its last legs.
SAFETY_MARGIN_SECONDS = 30.0


class _ExchangeAbandoned(Exception):
    """Resolves an exchange its caller abandoned, so the callers waiting on it run it again themselves.

    Private: it never reaches a caller. It marks "nobody answered, nobody refused", as opposed to a failure,
    which every waiter shares.
    """


class _Exchange:
    """One token exchange, cached in place of its result so concurrent callers share it.

    ``expires_at`` starts at infinity and is set to the real expiry when the response lands, which is
    what makes an in-flight exchange never stale: a caller arriving mid-exchange joins it rather than
    starting a second one.
    """

    __slots__ = ("expires_at", "token")

    def __init__(self) -> None:
        self.token: Future[str] = Future()
        self.expires_at: float  = float("inf")

    def is_stale(self) -> bool:
        return time.monotonic() >= self.expires_at


class _AsyncExchange:
    """One token exchange for the asyncio manager. See :class:`_Exchange`."""

    __slots__ = ("expires_at", "token")

    def __init__(self) -> None:
        # get_running_loop, not get_event_loop: this is only ever constructed from inside a
        # coroutine, and get_event_loop is deprecated when called with no loop running - it would
        # start warning, and eventually fail, on a client constructed outside one.
        self.token: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self.expires_at: float          = float("inf")

    def is_stale(self) -> bool:
        return time.monotonic() >= self.expires_at


class TokenManager:
    """Holds the current JWT, exchanging a new one when there is none or it is about to expire."""

    def __init__(
        self,
        channel:      grpc.Channel,
        api_key:      str,
        call_timeout: float | None = None,
    ) -> None:
        """
        :param call_timeout: seconds the exchange may take, retries included - the client's own
            ``call_timeout``, as Java's deadline interceptor applies it to the exchange too. ``None`` for none
        """
        # grpcio-tools generates .pyi stubs for the _pb2 messages but not for the _pb2_grpc
        # service stubs, so every generated stub constructor is untyped as far as --strict is
        # concerned. Ignored at each construction site rather than by relaxing the setting for the
        # whole module, so real untyped calls in our own code still fail.
        self._stub     = platform_grpc.TokenGrpcServiceStub(channel)  # type: ignore[no-untyped-call]
        self._api_key  = api_key
        self._timeout  = call_timeout
        self._lock     = threading.Lock()
        self._current: _Exchange | None = None
        self._closed   = False

    def close(self) -> None:
        """Refuses every later request for a token. Idempotent.

        A token already cached is not touched; there is nothing to release. What changes is that :meth:`token`
        raises instead of reaching for a channel that is closed, which in grpcio can crash the interpreter.
        """
        self._closed = True

    def token(self) -> str:
        """The cached token, exchanging a new one if there is none or it is about to expire.

        :raises CyrockDbClientException: if the exchange fails. A transport failure keeps its own status -
            an :class:`UnavailableException` or :class:`DeadlineExceededException` a caller can retry - while
            an empty or missing token stays an :class:`UnauthorizedException` (issue #456).
        :raises RuntimeError: if the manager is closed
        :raises BaseException: whatever interrupts this caller while it runs the exchange - a
            ``KeyboardInterrupt``, say - after the exchange has been evicted, so the next call starts a new one
        """
        while True:
            if self._closed:
                raise closed_error()
            exchange, is_leader = self._claim()
            if is_leader:
                self._exchange(exchange)
            # Whether we ran the exchange or joined one, the result arrives the same way. Waiting outside
            # the lock is the point: a follower blocks on the future, not on the mutex.
            try:
                return exchange.token.result()
            except _ExchangeAbandoned:
                # The caller that ran it was interrupted. Nothing was decided, so go round again: the entry
                # is evicted, and one of the callers that waited on it starts the next exchange.
                continue

    def invalidate(self) -> None:
        """Drops the cached token, so the next call exchanges a fresh one."""
        with self._lock:
            self._current = None

    def invalidate_if_current(self, rejected: str) -> None:
        """Drops the cached token if it is the one the server rejected, so the next call exchanges a fresh one.

        A token the server stops accepting - its signing key changed, as on every start of the all-in-one
        image - would otherwise stay cached until it expires. Comparing against the rejected token is what
        keeps a burst of calls that all carried the old token from throwing away the fresh one, one exchange
        each. An exchange still in flight or failed is left alone: the server has not seen its token.

        :param rejected: the token a call carried when the server answered ``UNAUTHENTICATED``
        """
        with self._lock:
            current = self._current
            if (
                current is not None
                and current.token.done()
                and current.token.exception() is None
                and current.token.result() == rejected
            ):
                self._current = None

    def _claim(self) -> tuple[_Exchange, bool]:
        """Returns the exchange to wait on, and whether this caller must run it.

        The lock covers only the decision, never the RPC. Holding it across the round trip is exactly
        the queue this design exists to avoid.
        """
        with self._lock:
            current = self._current
            if current is not None and not current.is_stale():
                return current, False
            started = _Exchange()
            self._current = started
            return started, True

    def _exchange(self, exchange: _Exchange) -> None:
        try:
            self._run(exchange)
        finally:
            # Only a BaseException that skipped every handler below gets here with the exchange unresolved - a
            # KeyboardInterrupt while the call blocks. The entry is cached and, in flight, never stale, so it
            # would otherwise be handed to every later caller to wait on for ever (#1458). It propagates after.
            if not exchange.token.done():
                self._fail(exchange, _ExchangeAbandoned())

    def _run(self, exchange: _Exchange) -> None:
        try:
            response = self._stub.Exchange(
                platform_pb2.Empty(), metadata=((API_KEY_HEADER, self._api_key),), timeout=self._timeout
            )
        except grpc.RpcError as error:
            # Starting or completing the call failed. Project the transport status the way from_rpc_error
            # does, so an UNAVAILABLE or DEADLINE_EXCEEDED reaches the caller as the retryable exception it
            # is rather than a flat 401 that reads as a bad credential and is never retried (issue #456).
            # Without evicting, this entry - never stale, because it never got an expiry - would be served
            # to every later caller forever.
            self._fail(exchange, from_rpc_error(error))
            return
        except Exception as error:  # noqa: BLE001 - see below
            # A channel in a state that refuses newCall, or an interceptor that throws. Not a transport
            # status, so it stays a 401, matching the Java manager. The entry is already cached by now, so
            # letting this propagate would wedge the manager permanently.
            self._fail(exchange, UnauthorizedException(f"Failed to start token exchange: {error}"))
            return

        if not response.token or not response.token.strip():
            # An OK carrying no token has to be a failed exchange rather than a successful one:
            # caching it would leave every later call failing on a token that is present, unusable,
            # and - being cached and unexpired - never refreshed. The server answered and its answer was
            # unusable, so this stays a 401. A protobuf string field is "" when unset, so this is what an
            # empty response actually looks like.
            self._fail(exchange, UnauthorizedException("Token exchange returned an empty token"))
            return

        exchange.expires_at = time.monotonic() + (response.expires_in - SAFETY_MARGIN_SECONDS)
        LOG.debug("Obtained new JWT token via gRPC, expires in %ss", response.expires_in)
        exchange.token.set_result(response.token)

    def _fail(self, exchange: _Exchange, failure: Exception) -> None:
        """Fails an exchange, evicting it first.

        The order matters: whoever retries after a failure must start a new exchange rather than be
        handed this one's failure again for the rest of the token's notional lifetime.
        """
        with self._lock:
            if self._current is exchange:
                self._current = None
        if not exchange.token.done():
            exchange.token.set_exception(failure)


class AsyncTokenManager:
    """The asyncio counterpart of :class:`TokenManager`.

    Same contract, same failure handling. The claim needs no lock: it reads and replaces
    ``_current`` with no ``await`` between, and asyncio will not interleave another coroutine inside
    that. Where the synchronous version has a follower block on a future, here it awaits one, which
    is the whole reason the asynchronous client exists - a refresh no longer parks a thread per
    waiting caller.

    The exchange runs as a task of the manager's own, started by whichever caller finds no usable token, and
    that caller then waits for it like everyone else. So cancelling a caller - ``asyncio.wait_for`` timing out,
    a task group cancelling its children - cancels that caller and nothing else: not the exchange, and not
    the other callers waiting on it (#1456). Each caller awaits the shared future through ``asyncio.shield``,
    because cancelling a task that awaits a plain future cancels the future itself, and with it the answer
    every other caller is waiting for (#1457).
    """

    def __init__(
        self,
        channel:      grpc.aio.Channel,
        api_key:      str,
        call_timeout: float | None = None,
    ) -> None:
        """:param call_timeout: as for :class:`TokenManager`"""
        self._stub    = platform_grpc.TokenGrpcServiceStub(channel)  # type: ignore[no-untyped-call]
        self._api_key = api_key
        self._timeout = call_timeout
        self._current: _AsyncExchange | None = None
        self._closed  = False
        # The loop keeps only a weak reference to a task, so one that nothing else refers to can be collected
        # while it still waits on its call.
        self._tasks: set[asyncio.Task[None]] = set()

    def close(self) -> None:
        """Refuses every later request for a token, and ends an exchange in flight. Idempotent.

        The callers waiting on that exchange fail with a :class:`CyrockDbClientException` rather than
        being cancelled, as they would be if the channel were closed under them.
        """
        self._closed = True
        self._current = None
        for task in list(self._tasks):
            task.cancel()

    async def token(self) -> str:
        """The cached token, exchanging a new one if there is none or it is about to expire.

        :raises CyrockDbClientException: if the exchange fails. A transport failure keeps its own status -
            an :class:`UnavailableException` or :class:`DeadlineExceededException` a caller can retry - while
            an empty or missing token stays an :class:`UnauthorizedException` (issue #456).
        :raises RuntimeError: if the manager is closed
        """
        if self._closed:
            raise closed_error()
        exchange = self._claim()
        return await asyncio.shield(exchange.token)

    def invalidate(self) -> None:
        """Drops the cached token, so the next call exchanges a fresh one."""
        self._current = None

    def invalidate_if_current(self, rejected: str) -> None:
        """Drops the cached token if it is the one the server rejected. See :meth:`TokenManager.invalidate_if_current`.

        :param rejected: the token a call carried when the server answered ``UNAUTHENTICATED``
        """
        current = self._current
        if (
            current is not None
            and current.token.done()
            and not current.token.cancelled()
            and current.token.exception() is None
            and current.token.result() == rejected
        ):
            self._current = None

    def _claim(self) -> _AsyncExchange:
        """Returns the exchange to wait on, starting one if there is none that is usable."""
        current = self._current
        if current is not None and not current.is_stale():
            return current
        started = _AsyncExchange()
        self._current = started
        task = asyncio.get_running_loop().create_task(self._exchange(started))
        self._tasks.add(task)
        task.add_done_callback(lambda ended: self._exchange_ended(ended, started))
        return started

    def _exchange_ended(
        self,
        task:     asyncio.Task[None],
        exchange: _AsyncExchange,
    ) -> None:
        """Runs when the task of an exchange is done, however it ended.

        A task cancelled before its first step never runs its coroutine, so the ``finally`` of :meth:`_exchange`
        cannot end the wait of the callers; this can. The exchange is normally resolved by now and nothing is done.
        """
        self._tasks.discard(task)
        if not exchange.token.done():
            self._fail_abandoned(exchange)

    def _fail_abandoned(self, exchange: _AsyncExchange) -> None:
        """Ends the wait on an exchange that can no longer finish, with the closed-client or the retryable error."""
        if self._closed:
            self._fail(exchange, CyrockDbClientException(499, "Channel closed!"))
        else:
            self._fail(exchange, UnavailableException("The token exchange was abandoned before it finished"))

    async def _exchange(self, exchange: _AsyncExchange) -> None:
        try:
            await self._run(exchange)
        finally:
            # Reached unresolved only by a BaseException that skipped every handler below: the task being
            # cancelled, by close() or by the loop shutting down. Failing it evicts the entry, which in flight
            # is never stale, and ends the wait of every caller instead of leaving them on it for ever (#1456).
            if not exchange.token.done():
                self._fail_abandoned(exchange)

    async def _run(self, exchange: _AsyncExchange) -> None:
        try:
            response = await self._stub.Exchange(
                platform_pb2.Empty(), metadata=((API_KEY_HEADER, self._api_key),), timeout=self._timeout
            )
        except grpc.aio.AioRpcError as error:
            self._fail(exchange, from_rpc_error(error))
            return
        except Exception as error:  # noqa: BLE001 - as in the synchronous manager
            self._fail(exchange, UnauthorizedException(f"Failed to start token exchange: {error}"))
            return

        if not response.token or not response.token.strip():
            self._fail(exchange, UnauthorizedException("Token exchange returned an empty token"))
            return

        exchange.expires_at = time.monotonic() + (response.expires_in - SAFETY_MARGIN_SECONDS)
        LOG.debug("Obtained new JWT token via gRPC, expires in %ss", response.expires_in)
        exchange.token.set_result(response.token)

    def _fail(self, exchange: _AsyncExchange, failure: CyrockDbClientException) -> None:
        """Fails an exchange, evicting it first. See :meth:`TokenManager._fail`."""
        if self._current is exchange:
            self._current = None
        if not exchange.token.done():
            exchange.token.set_exception(failure)
            # Marked as retrieved: when every caller that waited has been cancelled, nobody ever reads it, and
            # asyncio would log "exception was never retrieved" for a failure that was handled by being evicted.
            exchange.token.exception()
