"""What cancelling, interrupting or closing does to a token exchange that several callers share.

The exchange is cached in place of its result, so every caller that needs a token while one is in flight
waits on that one. These tests pin that no single caller's fate - cancelled, interrupted, closed under it -
decides the fate of the others or leaves the manager holding an exchange that can never finish (#1456, #1457,
#1458). The stubs here hang on purpose: a fake server that answers at once cannot show any of this.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import grpc
import pytest

from cyrock_db._proto import cyrock_db_platform_pb2 as platform_pb2
from cyrock_db._token import AsyncTokenManager, TokenManager
from cyrock_db.exceptions import CyrockDbClientException, RetryableException

WAIT_SECONDS = 5.0


def _response() -> Any:
    return platform_pb2.TokenExchangeResponse(token="jwt", expires_in=300)


class _HungAsyncStub:
    """A token service that does not answer until the test lets it."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls   = 0

    async def Exchange(self, request: Any, metadata: Any = None, timeout: Any = None) -> Any:  # noqa: N802
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return _response()


class _HungStub:
    """The blocking counterpart: ``Exchange`` blocks until released, or raises what the test asks for."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.raises: list[BaseException] = []
        self.calls = 0

    def Exchange(self, request: Any, metadata: Any = None, timeout: Any = None) -> Any:  # noqa: N802
        self.calls += 1
        self.started.set()
        self.release.wait(WAIT_SECONDS)
        if self.raises:
            raise self.raises.pop(0)
        return _response()


@pytest.fixture
async def async_manager() -> AsyncIterator[tuple[AsyncTokenManager, _HungAsyncStub]]:
    channel = grpc.aio.insecure_channel("127.0.0.1:1")
    manager = AsyncTokenManager(channel, "api-key")
    stub    = _HungAsyncStub()
    manager._stub = stub  # type: ignore[assignment]
    try:
        yield manager, stub
    finally:
        stub.release.set()
        await channel.close()


@pytest.fixture
def blocking_manager() -> Iterator[tuple[TokenManager, _HungStub]]:
    channel = grpc.insecure_channel("127.0.0.1:1")
    manager = TokenManager(channel, "api-key")
    stub    = _HungStub()
    manager._stub = stub  # type: ignore[assignment]
    try:
        yield manager, stub
    finally:
        stub.release.set()
        channel.close()


async def _started(stub: _HungAsyncStub) -> None:
    await asyncio.wait_for(stub.started.wait(), WAIT_SECONDS)


async def test_token_followerCancelled_leaderAndOtherFollowersStillGetTheToken(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    """Cancelling a task that awaits a plain future cancels the future itself, for everybody (#1457)."""
    manager, stub = async_manager
    leader    = asyncio.ensure_future(manager.token())
    await _started(stub)
    cancelled = asyncio.ensure_future(manager.token())
    other     = asyncio.ensure_future(manager.token())
    await asyncio.sleep(0)

    cancelled.cancel()
    await asyncio.sleep(0)
    stub.release.set()

    assert await asyncio.wait_for(leader, WAIT_SECONDS) == "jwt"
    assert await asyncio.wait_for(other, WAIT_SECONDS) == "jwt"
    assert await asyncio.wait_for(manager.token(), WAIT_SECONDS) == "jwt", "a later call must not see a poisoned token"
    assert stub.calls == 1


async def test_token_leaderCancelled_followersAndLaterCallsStillGetTheToken(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    """The exchange belongs to the manager, not to the first caller's task (#1456)."""
    manager, stub = async_manager
    leader   = asyncio.ensure_future(manager.token())
    await _started(stub)
    follower = asyncio.ensure_future(manager.token())
    await asyncio.sleep(0)

    leader.cancel()
    await asyncio.sleep(0)
    stub.release.set()

    assert await asyncio.wait_for(follower, WAIT_SECONDS) == "jwt"
    assert await asyncio.wait_for(manager.token(), WAIT_SECONDS) == "jwt"
    assert stub.calls == 1, "the exchange must be shared, not restarted because its first caller went away"


async def test_token_everyCallerCancelled_exchangeStillCompletesForTheNextCall(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    manager, stub = async_manager
    only = asyncio.ensure_future(manager.token())
    await _started(stub)

    only.cancel()
    await asyncio.sleep(0)
    stub.release.set()

    assert await asyncio.wait_for(manager.token(), WAIT_SECONDS) == "jwt"
    assert stub.calls == 1


async def test_token_exchangeEndedByBaseException_isEvictedAndTheNextCallRetries(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    """Whatever ends an exchange - here the loop cancelling its task - evicts it and fails its waiters (#1456)."""
    manager, stub = async_manager
    waiting = asyncio.ensure_future(manager.token())
    await _started(stub)
    exchange_task = next(iter(manager._tasks))

    exchange_task.cancel()

    with pytest.raises(CyrockDbClientException):
        await asyncio.wait_for(waiting, WAIT_SECONDS)
    assert manager._current is None, "an abandoned exchange must not stay cached"
    stub.release.set()
    assert await asyncio.wait_for(manager.token(), WAIT_SECONDS) == "jwt"
    assert stub.calls == 2


async def test_close_withAnExchangeInFlight_failsTheWaitersWithAClientException(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    manager, stub = async_manager
    waiting = asyncio.ensure_future(manager.token())
    await _started(stub)

    manager.close()

    with pytest.raises(CyrockDbClientException):
        await asyncio.wait_for(waiting, WAIT_SECONDS)
    with pytest.raises(RuntimeError, match="closed"):
        await manager.token()


async def test_close_beforeTheExchangeTaskStarts_failsTheWaitersInsteadOfLeavingThemWaiting(
    async_manager: tuple[AsyncTokenManager, _HungAsyncStub],
) -> None:
    manager, stub = async_manager
    waiting = asyncio.ensure_future(manager.token())
    # One turn of the loop: the waiter has claimed the exchange, whose task has not taken its first step yet. A task
    # cancelled before its first step never runs its coroutine, so no finally of the coroutine can end the wait.
    await asyncio.sleep(0)

    manager.close()

    with pytest.raises(CyrockDbClientException):
        await asyncio.wait_for(waiting, WAIT_SECONDS)
    assert stub.calls == 0


def test_token_exchangeInterrupted_isEvictedAndTheNextCallRetries(
    blocking_manager: tuple[TokenManager, _HungStub],
) -> None:
    """A KeyboardInterrupt is a BaseException: it must not leave an unresolved exchange cached (#1458)."""
    manager, stub = blocking_manager
    stub.raises.append(KeyboardInterrupt())
    stub.release.set()

    with pytest.raises(KeyboardInterrupt):
        manager.token()

    result: list[Any] = []
    worker = threading.Thread(target=lambda: result.append(manager.token()), daemon=True)
    worker.start()
    worker.join(WAIT_SECONDS)
    assert result == ["jwt"], "the call after an interrupted exchange must exchange again, not wait for ever"
    assert stub.calls == 2


def test_token_leaderInterrupted_followerTakesOverAndGetsTheToken(
    blocking_manager: tuple[TokenManager, _HungStub],
) -> None:
    """One caller's Ctrl-C is not another caller's failure: the follower runs the exchange again (#1458)."""
    manager, stub = blocking_manager
    stub.raises.append(KeyboardInterrupt())
    leader_outcome:   list[BaseException] = []
    follower_outcome: list[Any]           = []

    def lead() -> None:
        try:
            manager.token()
        except BaseException as error:  # noqa: BLE001 - the point is what the leader sees
            leader_outcome.append(error)

    leader = threading.Thread(target=lead, daemon=True)
    leader.start()
    assert stub.started.wait(WAIT_SECONDS)
    follower = threading.Thread(target=lambda: follower_outcome.append(manager.token()), daemon=True)
    follower.start()
    # Let the follower reach the wait on the leader's exchange before the leader is interrupted.
    follower.join(0.3)
    stub.release.set()

    leader.join(WAIT_SECONDS)
    follower.join(WAIT_SECONDS)
    assert [type(error) for error in leader_outcome] == [KeyboardInterrupt]
    assert follower_outcome == ["jwt"], "the follower must not hang, nor be failed by the leader's interrupt"


def test_token_afterClose_raisesTheClosedErrorWithoutReachingTheChannel(
    blocking_manager: tuple[TokenManager, _HungStub],
) -> None:
    manager, stub = blocking_manager
    manager.close()

    with pytest.raises(RuntimeError, match="closed") as raised:
        manager.token()
    assert stub.calls == 0
    assert not isinstance(raised.value, RetryableException), "nothing about a closed client can succeed on a retry"
