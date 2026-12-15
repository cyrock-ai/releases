"""What a closed client does with the calls made on it, and with the ones that were in flight when it closed.

A call on a closed client must fail at once with a clear error that no retry can cure, and never reach
grpcio: asked for a method it had not registered before, a closed channel crashes the interpreter with a
segmentation fault (#1301). A call already in flight when the client is closed fails with the client's own
exception type, as it does on the blocking client, and not with ``asyncio.CancelledError``, which belongs to
tasks that were cancelled (#1359).
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
import textwrap
from typing import Any

import pytest

from cyrock_db import CyrockDbClient
from cyrock_db.aio import AsyncCyrockDbClient
from cyrock_db.exceptions import CyrockDbClientException, RetryableException
from cyrock_db.types import WatchOptions

COLLECTION = "collection-1"
GRAPH      = "graph-1"


def test_getCollection_afterClose_raisesInsteadOfCrashingTheProcess() -> None:
    # The reproducer of #1301: an operation the closed client has not called before, in a child interpreter so
    # that the crash fails this test rather than killing pytest.
    code = textwrap.dedent("""
        from cyrock_db import CyrockDbClient
        client = CyrockDbClient(host="localhost", port=7290)
        client.close()
        try:
            client.get_collection("00000000-0000-0000-0000-000000000000")
        except Exception as e:
            print(type(e).__name__)
    """)
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)

    assert result.returncode == 0, f"exit {result.returncode}: {result.stderr.strip()[-300:]}"
    assert result.stdout.strip() == "RuntimeError"


def test_operations_afterClose_raiseTheClosedErrorBeforeReachingTheChannel(token_server: Any) -> None:
    server = token_server()
    client = CyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    client.list_collections("project-1")  # used before the close, as in the issue
    client.close()
    sent = len(server.collections.requests)

    for operation in (
        lambda: client.list_collections("project-1"),
        lambda: client.get_collection("collection-1"),
        lambda: client.get_by_id(COLLECTION, 1),
        lambda: client.list(COLLECTION, 0, 10),
        lambda: client.delete_collection("project-1", COLLECTION),
    ):
        with pytest.raises(RuntimeError, match="closed") as raised:
            operation()
        assert not isinstance(raised.value, (CyrockDbClientException, RetryableException))

    assert len(server.collections.requests) == sent, "nothing may be sent on a closed client"


def test_watch_afterClose_raisesTheClosedErrorInsteadOfStartingAThread(token_server: Any) -> None:
    server = token_server()
    client = CyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    client.close()

    with pytest.raises(RuntimeError, match="closed"):
        client.watch_graph(GRAPH, WatchOptions.from_now(), lambda _event: None)
    with pytest.raises(RuntimeError, match="closed"):
        client.watch_collection(COLLECTION, WatchOptions.from_now(), lambda _event: None)


def test_close_isIdempotentAndLeavesTheClientClosed(token_server: Any) -> None:
    server = token_server()
    client = CyrockDbClient(host="127.0.0.1", port=server.port)
    client.close()
    client.close()

    with pytest.raises(RuntimeError, match="closed"):
        client.get_collection("collection-1")


async def test_asyncOperations_afterClose_raiseTheClosedError(token_server: Any) -> None:
    server = token_server()
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    await client.list_collections("project-1")
    await client.close()

    with pytest.raises(RuntimeError, match="closed") as raised:
        await client.get_collection("collection-1")
    assert not isinstance(raised.value, (CyrockDbClientException, RetryableException))
    with pytest.raises(RuntimeError, match="closed"):
        await client.list(COLLECTION, 0, 10)
    with pytest.raises(RuntimeError, match="closed"):
        await client.watch_graph(GRAPH, WatchOptions.from_now())


async def test_asyncClose_inFlightCalls_raiseClientExceptionsNotCancelledError(token_server: Any) -> None:
    """The reproducer of #1359, against a server slow enough that every call is still in flight at the close."""
    server = token_server(docs={"delay_seconds": 1.5})
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    outcome: list[str] = []

    async def read() -> None:
        try:
            await client.list(COLLECTION, 0, 10)
            outcome.append("completed")
        except CyrockDbClientException as error:
            outcome.append(type(error).__name__)
        except asyncio.CancelledError:
            outcome.append("CancelledError")  # nobody cancelled this task
            raise

    tasks = [asyncio.ensure_future(read()) for _ in range(4)]
    await asyncio.sleep(0.5)
    await client.close()
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)

    assert "CancelledError" not in outcome, outcome
    assert outcome == ["CyrockDbClientException"] * 4


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Task.cancelling() counts the cancellation requests from 3.11")
async def test_asyncClose_aTaskThatSwallowedAnEarlierCancellation_stillGetsTheClientException(
    token_server: Any,
) -> None:
    """A task that caught a CancelledError keeps its cancellation count, which is not a cancel of this call."""
    server = token_server(docs={"delay_seconds": 1.5})
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    outcome: list[str] = []

    async def read() -> None:
        # swallowed: the task now counts one cancellation request that no call of it made
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(10)
        try:
            await client.list(COLLECTION, 0, 10)
        except CyrockDbClientException as error:
            outcome.append(type(error).__name__)
        except asyncio.CancelledError:
            outcome.append("CancelledError")
            raise

    task = asyncio.ensure_future(read())
    await asyncio.sleep(0.2)
    task.cancel()
    await asyncio.sleep(0.5)
    await client.close()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10)

    assert outcome == ["CyrockDbClientException"], outcome


async def test_asyncClose_afterTheCallsEnded_theClientHoldsNoTaskOfThem(token_server: Any) -> None:
    """The tasks remembered for close() are dropped as their calls end, not kept for the life of the client."""
    server = token_server(docs={"delay_seconds": 1.5})
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")

    async def read() -> None:
        with pytest.raises(CyrockDbClientException):
            await client.list(COLLECTION, 0, 10)

    tasks = [asyncio.ensure_future(read()) for _ in range(3)]
    await asyncio.sleep(0.5)
    await client.close()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert not client._in_flight
    assert not client._cancelled_by_close


async def test_asyncWatchIterator_consumedAfterClose_raisesTheClosedError(token_server: Any) -> None:
    """The iterator is created before the close and opens its stream only when it is first consumed.

    Without an API key there is no token manager whose refusal would end the call first, so the iterator itself has
    to refuse.
    """
    server = token_server()
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port)
    changes = await client.watch_graph(GRAPH, WatchOptions.from_now())
    await client.close()

    with pytest.raises(RuntimeError, match="closed"):
        await changes.__anext__()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Task.cancelling() tells the two cancellations apart from 3.11")
async def test_asyncClose_aCallCancelledByItsCaller_staysCancelled(token_server: Any) -> None:
    server = token_server(docs={"delay_seconds": 1.5})
    client = AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")
    task = asyncio.ensure_future(client.list(COLLECTION, 0, 10))
    await asyncio.sleep(0.5)

    task.cancel()
    await client.close()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
