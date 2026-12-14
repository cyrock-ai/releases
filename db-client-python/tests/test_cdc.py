"""Change Data Capture: the cursor, the reconnect, and the discontinuity contract.

The call itself is one server-streaming RPC and is the least interesting part. What these test is
the behaviour around it, because each rule exists to prevent a specific way of being quietly wrong:
a cursor that does not advance replays forever, one that advances too eagerly loses events, and a
consumer not told about a discontinuity reads on with a hole in its state.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import grpc
import pytest

import cyrock_db
from conftest import change_event
from cyrock_db import ChangeListener, ChangeStreamSubscription, CyrockDbClient
from cyrock_db._proto import cyrock_db_cdc_pb2 as cdc_pb2
from cyrock_db._watch import PERMANENT_FAILURES
from cyrock_db.aio import AsyncCyrockDbClient
from cyrock_db.exceptions import ForbiddenException, UnauthorizedException
from cyrock_db.types import (
    ChangeEvent,
    ChangeFilter,
    ChangeOp,
    EntityKind,
    RecordTooLarge,
    WatchOptions,
    WatchStart,
)

GRAPH      = "graph-1"
COLLECTION = "collection-1"


def _client(server: Any) -> CyrockDbClient:
    return CyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key")


class Collector:
    """A listener that records everything, and lets a test wait for a count without sleeping."""

    def __init__(self) -> None:
        self.events:         list[ChangeEvent]     = []
        self.discontinuities: list[ChangeEvent]    = []
        self.snapshots:      int                   = 0
        self.lives:          int                   = 0
        self.errors:         list[BaseException]   = []
        self._arrived = threading.Condition()

    def on_change(self, event: ChangeEvent) -> None:
        with self._arrived:
            self.events.append(event)
            self._arrived.notify_all()

    def on_discontinuity(self, event: ChangeEvent) -> None:
        self.discontinuities.append(event)

    def on_snapshot_complete(self) -> None:
        with self._arrived:
            self.snapshots += 1
            self._arrived.notify_all()

    def on_live(self) -> None:
        with self._arrived:
            self.lives += 1
            self._arrived.notify_all()

    def on_error(self, error: BaseException) -> None:
        with self._arrived:
            self.errors.append(error)
            self._arrived.notify_all()

    def wait_for(self, count: int, timeout: float = 5.0) -> None:
        with self._arrived:
            assert self._arrived.wait_for(
                lambda: len(self.events) >= count or self.errors, timeout=timeout
            ), f"only {len(self.events)} events arrived, wanted {count}"

    def wait_for_error(self, timeout: float = 5.0) -> BaseException:
        with self._arrived:
            assert self._arrived.wait_for(lambda: bool(self.errors), timeout=timeout), "no error arrived"
        return self.errors[0]


# ─── Delivery ──────────────────────────────────────────────────────────────


def test_watchGraph_deliversEventsAndTracksTheCursor(token_server: Any) -> None:
    server    = token_server(cdc={"batches": [[change_event(10), change_event(11)]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), collector) as sub:
        collector.wait_for(2)

        assert [each.lsn for each in collector.events] == [10, 11]
        assert collector.events[0].op is ChangeOp.CREATE
        assert collector.events[0].entity_kind is EntityKind.NODE
        assert sub.last_lsn == 11, "the cursor is what a consumer checkpoints"


def test_aPlainCallable_isAcceptedAsAListener(token_server: Any) -> None:
    """The common case should not need a class."""
    server   = token_server(cdc={"batches": [[change_event(1)]]})
    received: list[ChangeEvent] = []
    done     = threading.Event()

    def on_event(event: ChangeEvent) -> None:
        received.append(event)
        done.set()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), on_event):
        assert done.wait(5.0)
    assert received[0].lsn == 1


def test_snapshotComplete_isAMarker_andAdvancesTheCursor(token_server: Any) -> None:
    """The marker is a real record at a real LSN, unlike the snapshot rows before it."""
    server    = token_server(cdc={"batches": [[
        change_event(0, op="SNAPSHOT", entity_id=1),
        change_event(0, op="SNAPSHOT", entity_id=2),
        change_event(7, snapshot_complete=True),
        change_event(8),
    ]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(
        GRAPH, WatchOptions.with_snapshot(), collector
    ) as sub:
        collector.wait_for(3)

    assert collector.snapshots == 1
    assert sub.last_lsn == 8
    assert [each.op for each in collector.events][:2] == [ChangeOp.SNAPSHOT, ChangeOp.SNAPSHOT]


def test_liveMarker_callsOnLive_andAdvancesTheCursor(token_server: Any) -> None:
    """The marker is not a change, but its LSN is the stream's position, so a reconnect resumes after it."""
    server    = token_server(cdc={"batches": [[change_event(4, live=True), change_event(5)]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(
        GRAPH, WatchOptions.from_now(), collector
    ) as sub:
        collector.wait_for(1)

    assert collector.lives == 1
    assert [each.lsn for each in collector.events] == [5]
    assert sub.last_lsn == 5


def test_liveMarker_isRequestedByTheListenerSubscription_only(token_server: Any) -> None:
    """The async iterator yields every event it receives, so it leaves the marker off and yields nothing new."""
    server    = token_server(cdc={"batches": [[change_event(1)]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), collector):
        collector.wait_for(1)

    async def collect() -> list[int]:
        async with AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key") as client:
            return [event.lsn async for event in await client.watch_graph(GRAPH, WatchOptions.from_now())]

    asyncio.run(collect())
    assert server.cdc.requests[0].live_marker
    assert not server.cdc.requests[-1].live_marker


def test_snapshotRows_doNotMoveTheCursor(token_server: Any) -> None:
    """Snapshot rows are current state, not log positions; resuming from one would skip the log."""
    server    = token_server(cdc={"batches": [[change_event(0, op="SNAPSHOT", snapshot_watermark_lsn=99)]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(
        GRAPH, WatchOptions.with_snapshot(), collector
    ) as sub:
        collector.wait_for(1)
        assert sub.last_lsn == -1, "a snapshot row must not be mistaken for a log position"


def test_watchGraph_streamBreaksDuringTheSnapshot_reconnectResumesItAfterTheLastSnapshotEvent(
    token_server: Any,
) -> None:
    """A snapshot a broken stream did not complete goes on after the last snapshot event, not over (#1439).

    Once the snapshot is complete, a reconnect resumes after its watermark as before.
    """
    server    = token_server(cdc={"batches": [
        [change_event(7, op="SNAPSHOT", entity_id=1), change_event(7, op="SNAPSHOT", entity_id=2)],
        grpc.StatusCode.UNAVAILABLE,
        [change_event(7, op="SNAPSHOT", entity_id=3), change_event(7, snapshot_complete=True)],
        grpc.StatusCode.UNAVAILABLE,
        [change_event(8)],
    ]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.with_snapshot(), collector):
        collector.wait_for(4, timeout=15.0)

    assert [each.entity_id for each in collector.events] == [1, 2, 3, 1]
    first, resumed, after_snapshot = server.cdc.requests[0], server.cdc.requests[2], server.cdc.requests[4]
    assert first.with_snapshot and not first.HasField("snapshot_resume"), "a new snapshot starts at the beginning"
    assert resumed.with_snapshot
    assert (resumed.snapshot_resume.watermark_lsn, resumed.snapshot_resume.entity_id) == (7, 2)
    assert resumed.snapshot_resume.entity_kind == cdc_pb2.EntityKind.NODE
    assert after_snapshot.HasField("from_lsn") and after_snapshot.from_lsn == 7, (
        "a complete snapshot resumes after its watermark"
    )


# ─── Discontinuity ─────────────────────────────────────────────────────────


def test_watchGraph_snapshotRowsAsTheServerSendsThem_resumeWithTheWatermarkOfTheirOwnField(
    token_server: Any,
) -> None:
    """A snapshot row has LSN 0 and the watermark in its own field, which a resumed snapshot sends (#1527)."""
    server    = token_server(cdc={"batches": [
        [
            change_event(0, op="SNAPSHOT", entity_id=1, snapshot_watermark_lsn=7),
            change_event(0, op="SNAPSHOT", entity_id=2, snapshot_watermark_lsn=7),
        ],
        grpc.StatusCode.UNAVAILABLE,
        [change_event(0, op="SNAPSHOT", entity_id=3, snapshot_watermark_lsn=7)],
    ]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.with_snapshot(), collector):
        collector.wait_for(3, timeout=15.0)

    resumed = server.cdc.requests[2]
    assert (resumed.snapshot_resume.watermark_lsn, resumed.snapshot_resume.entity_id) == (7, 2)
    assert [each.snapshot_watermark_lsn for each in collector.events] == [7, 7, 7]


def test_watchGraph_snapshotRowOfAServerBeforeTheWatermarkField_resumesWithTheRowsLsn(token_server: Any) -> None:
    """A server before the field sent the watermark as the row's LSN, which is read when the field is unset."""
    server    = token_server(cdc={"batches": [
        [change_event(7, op="SNAPSHOT", entity_id=1)],
        grpc.StatusCode.UNAVAILABLE,
        [change_event(7, op="SNAPSHOT", entity_id=2)],
    ]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.with_snapshot(), collector):
        collector.wait_for(2, timeout=15.0)

    assert server.cdc.requests[2].snapshot_resume.watermark_lsn == 7
    assert collector.events[0].snapshot_watermark_lsn is None


def test_watchGraph_consumerCheckpointsEveryEventsLsnAndRestartsDuringTheSnapshot_replaysTheLog(
    token_server: Any,
) -> None:
    """The mistake of #1527: the LSN of a snapshot row is no checkpoint that skips the rest of the snapshot.

    The consumer stores ``event.lsn`` of every event, as the async iterator page used to show, and its process
    restarts after the first rows with ``resume_from(stored)``. The stored LSN is 0, the start of the log, and not the
    snapshot's watermark 7 that said everything up to the end of the log was applied.
    """
    server    = token_server(cdc={"batches": [
        [
            change_event(0, op="SNAPSHOT", entity_id=1, snapshot_watermark_lsn=7),
            change_event(0, op="SNAPSHOT", entity_id=2, snapshot_watermark_lsn=7),
        ],
    ]})
    stored    = -1
    collector = Collector()

    with _client(server) as client:
        with client.watch_graph(GRAPH, WatchOptions.with_snapshot(), collector):
            collector.wait_for(2)
            stored = collector.events[-1].lsn
        with client.watch_graph(GRAPH, WatchOptions.resume_from(stored), Collector()):
            for _ in range(500):
                if len(server.cdc.requests) >= 2:
                    break
                time.sleep(0.01)

    assert stored == 0, "a snapshot row names no position in the log"
    assert len(server.cdc.requests) >= 2, "the restarted stream opened"
    assert server.cdc.requests[1].HasField("from_lsn") and server.cdc.requests[1].from_lsn == 0, (
        "a stored 0 replays the log from its start, where the watermark 7 would skip the rest of the snapshot"
    )


def test_aDiscontinuity_isReportedTwice_andAdvancesThePastIt(token_server: Any) -> None:
    """It reaches on_discontinuity *and* on_change, and the cursor moves past it.

    Not advancing would have every reconnect receive the same marker forever; what is lost is lost,
    and resuming from before it cannot bring the changes back.
    """
    server    = token_server(cdc={"batches": [[change_event(50, op="DISCONTINUITY")]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(
        GRAPH, WatchOptions.from_now(), collector
    ) as sub:
        collector.wait_for(1)

    assert len(collector.discontinuities) == 1
    assert collector.discontinuities[0].op is ChangeOp.DISCONTINUITY
    assert collector.events[-1].op is ChangeOp.DISCONTINUITY, "it is delivered as a change too"
    assert sub.last_lsn == 50


# ─── Reconnection ──────────────────────────────────────────────────────────


def test_aTransientFailure_reconnects_resumingFromTheLastLsn(token_server: Any) -> None:
    """The reconnect must resume from where delivery got to, not from where the caller started."""
    server = token_server(cdc={"batches": [
        [change_event(10)],
        grpc.StatusCode.UNAVAILABLE,
        [change_event(11)],
    ]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), collector):
        collector.wait_for(2, timeout=15.0)

    assert [each.lsn for each in collector.events] == [10, 11]
    resumed = server.cdc.requests[-1]
    assert resumed.HasField("from_lsn") and resumed.from_lsn == 10, (
        "the reconnect resumed from the last delivered LSN"
    )


class RaisingCollector(Collector):
    """A collector whose ``on_change`` records the event and then raises for the LSNs it is told to."""

    def __init__(self, failing_lsns: set[int]) -> None:
        super().__init__()
        self._failing_lsns = failing_lsns

    def on_change(self, event: ChangeEvent) -> None:
        super().on_change(event)
        if event.lsn in self._failing_lsns:
            raise RuntimeError(f"listener failed at LSN {event.lsn}")


def test_watchGraph_listenerRaises_logsAndKeepsTheStreamRunning(
    token_server: Any,
    caplog:       pytest.LogCaptureFixture,
) -> None:
    """As in Java: the connection whose callback raised is dropped and the stream resumes after that event.

    The first connection sends 10 and 11, and the listener raises on 10, so 11 never reaches it there. The
    reconnect resumes after 10 - the cursor already stood at it - and delivers 11. Nothing reaches on_error.
    """
    server    = token_server(cdc={"batches": [
        [change_event(10), change_event(11)],
        [change_event(11)],
    ]})
    collector = RaisingCollector(failing_lsns={10})

    with caplog.at_level(logging.ERROR, logger="cyrock_db._watch"), _client(server) as client, \
            client.watch_graph(GRAPH, WatchOptions.from_now(), collector) as subscription:
        collector.wait_for(2, timeout=15.0)

        assert subscription.closed is False
        assert subscription.last_lsn == 11

    assert [each.lsn for each in collector.events] == [10, 11]
    assert collector.errors == [], "a listener that raises is not a permanent failure"
    resumed = server.cdc.requests[-1]
    assert resumed.HasField("from_lsn") and resumed.from_lsn == 10, "the event that raised is not delivered again"
    failures = [record for record in caplog.records if record.exc_info is not None]
    assert failures, "the listener's exception is logged with its traceback"
    assert isinstance(failures[0].exc_info[1], RuntimeError)


def test_watchGraph_eventCannotBeDecoded_stopsTheStreamAndReportsIt(
    token_server: Any,
    monkeypatch:  pytest.MonkeyPatch,
) -> None:
    """Only a listener's failure reconnects. A failure to decode an event is not the listener's and would fail
    again on every reconnect, so it ends the stream and reaches on_error instead of looping."""
    from cyrock_db import _watch

    def fail_to_decode(message: Any) -> ChangeEvent:
        raise ValueError("cannot decode")

    monkeypatch.setattr(_watch.converters, "to_change_event", fail_to_decode)
    server    = token_server(cdc={"batches": [[change_event(1)], [change_event(2)]]})
    collector = Collector()

    with _client(server) as client, \
            client.watch_graph(GRAPH, WatchOptions.from_now(), collector) as subscription:
        error = collector.wait_for_error(timeout=15.0)

        assert isinstance(error, ValueError)
        assert subscription.closed is True

    assert collector.events == []
    assert len(server.cdc.requests) == 1, "a decoding failure does not reconnect"


def test_watchGraph_listenerKeepsRaisingOnASnapshotRow_backsOffFurtherOnEveryReconnect(
    token_server: Any,
    monkeypatch:  pytest.MonkeyPatch,
) -> None:
    """A server that does not resume a snapshot sends the row the listener keeps failing on again on every
    reconnect. Receiving it must not reset the backoff, or the stream retries every second forever instead of
    backing off up to the cap."""
    from cyrock_db import _watch

    monkeypatch.setattr(_watch, "INITIAL_BACKOFF_SECONDS", 0.01)
    delays: list[float] = []
    next_backoff = ChangeStreamSubscription._next_backoff

    def recording_next_backoff(self: ChangeStreamSubscription) -> float:
        delay = next_backoff(self)
        delays.append(delay)
        return delay

    monkeypatch.setattr(ChangeStreamSubscription, "_next_backoff", recording_next_backoff)
    server    = token_server(cdc={"batches": [[change_event(99, op="SNAPSHOT")]]})
    collector = RaisingCollector(failing_lsns={99})

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.with_snapshot(), collector):
        collector.wait_for(4, timeout=15.0)

    assert delays[:3] == [0.01, 0.02, 0.04], "each reconnect to the same failing row waits twice as long"
    assert collector.errors == []


def test_aRaisingPlainCallable_doesNotStopTheStream_either(token_server: Any) -> None:
    server   = token_server(cdc={"batches": [[change_event(1)], [change_event(2)]]})
    received: list[int] = []
    done     = threading.Event()

    def on_event(event: ChangeEvent) -> None:
        received.append(event.lsn)
        if event.lsn == 1:
            raise ValueError("first one fails")
        done.set()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), on_event) as subscription:
        assert done.wait(15.0), "the stream stopped after the listener raised"
        assert subscription.closed is False

    assert received == [1, 2]


def test_theFirstRequest_carriesTheCallersStartPosition(token_server: Any) -> None:
    server = token_server(cdc={"batches": [[]]})
    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.with_snapshot(), Collector()):
        _wait_for_request(server)

    first = server.cdc.requests[0]
    assert first.HasField("with_snapshot") and first.with_snapshot is True


def test_resumeFrom_sendsThatLsn(token_server: Any) -> None:
    server = token_server(cdc={"batches": [[]]})
    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.resume_from(42), Collector()):
        _wait_for_request(server)

    assert server.cdc.requests[0].from_lsn == 42


@pytest.mark.parametrize("code", sorted(PERMANENT_FAILURES, key=str))
def test_aPermanentFailure_stopsAndSurfaces(token_server: Any, code: grpc.StatusCode) -> None:
    """These fail identically forever; retrying would just hide the reason."""
    server    = token_server(cdc={"batches": [code]})
    collector = Collector()

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        collector.wait_for_error()

        assert subscription.closed is True
        assert server.cdc.connections == 1, "a permanent failure must not be retried"


def test_watchGraph_eventLargerThanTheClientAccepts_stopsAndReportsItInsteadOfReconnecting(
    token_server: Any,
) -> None:
    """A reconnect resumes before the event and receives it again, so retried it never got past it (#1441)."""
    too_large = change_event(2)
    too_large.external_key = "x" * (2 * 1024 * 1024)
    server    = token_server(cdc={"batches": [[too_large]]})
    collector = Collector()

    with CyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key",
                        max_inbound_message_size=1024 * 1024) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        error        = collector.wait_for_error(timeout=10.0)

        assert subscription.closed is True
        assert server.cdc.connections == 1, "an event too large for the client must not be fetched again"
        assert "max_inbound_message_size" in str(error)


def test_watchGraph_recordTooLargeEvent_isDeliveredWithTheLimitAndTheStreamGoesOn(token_server: Any) -> None:
    """The server sends a record stored before cyrock.db.max-record-size existed without its metadata (#1441)."""
    too_large = change_event(2)
    too_large.record_too_large.size  = 6_000_087
    too_large.record_too_large.limit = 4_194_304
    server    = token_server(cdc={"batches": [[too_large, change_event(3)]]})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), collector):
        collector.wait_for(2)

    assert collector.events[0].record_too_large == RecordTooLarge(size=6_000_087, limit=4_194_304)
    assert collector.events[1].record_too_large is None
    assert collector.events[1].lsn == 3


def test_aPermanentFailure_arrivesAsTheMatchingException(token_server: Any) -> None:
    server    = token_server(cdc={"batches": [grpc.StatusCode.PERMISSION_DENIED]})
    collector = Collector()

    with _client(server) as client:
        client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        assert isinstance(collector.wait_for_error(), ForbiddenException)


def test_unauthenticated_isRetryable_becauseAReconnectFetchesAFreshToken() -> None:
    """The one status that looks permanent and is not."""
    assert grpc.StatusCode.UNAUTHENTICATED not in PERMANENT_FAILURES
    assert grpc.StatusCode.PERMISSION_DENIED in PERMANENT_FAILURES


def test_watchingABranch_isRefusedPermanently(token_server: Any) -> None:
    """A branch is an overlay with no retained log, so the server answers FAILED_PRECONDITION."""
    server    = token_server(cdc={"batches": [grpc.StatusCode.FAILED_PRECONDITION]})
    collector = Collector()

    with _client(server) as client:
        client.watch_graph("branch-0", WatchOptions.from_now(), collector)
        collector.wait_for_error()

    assert server.cdc.connections == 1


def test_watchGraph_resumePositionBeyondTheLog_stopsAndReportsIt(token_server: Any) -> None:
    """A resume position beyond the end of the change log, after a restore from a backup, is OUT_OF_RANGE (#1394).

    Every reconnect from it would be refused the same way, so the subscription stops and the consumer decides, for
    example to take a new snapshot.
    """
    server    = token_server(cdc={"batches": [grpc.StatusCode.OUT_OF_RANGE]})
    collector = Collector()

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.resume_from(20), collector)
        collector.wait_for_error()

        assert subscription.closed is True
        assert server.cdc.connections == 1, "a refused position is not tried again"


def test_watchGraph_tokenExchangeRefusesTheKey_stopsAndReportsIt(token_server: Any) -> None:
    """A revoked or expired API key is refused by the token exchange, and no reconnect can fix that (#1328)."""
    server    = token_server(
        fail_with=grpc.StatusCode.UNAUTHENTICATED, fail_detail="Invalid API key", cdc={"batches": [[]]}
    )
    collector = Collector()

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        error = collector.wait_for_error()
        time.sleep(1.5)

        assert isinstance(error, UnauthorizedException)
        assert subscription.closed is True
        assert len(collector.errors) == 1, "on_error is called once"
        assert len(server.service.requests) == 1, "a refused key is not exchanged again"


def test_watchGraph_tokenExchangeForbidden_stopsAndReportsIt(token_server: Any) -> None:
    """A key the platform will not exchange (its owner disabled, for example) is as permanent as a refused one."""
    server    = token_server(fail_with=grpc.StatusCode.PERMISSION_DENIED, cdc={"batches": [[]]})
    collector = Collector()

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)

        assert isinstance(collector.wait_for_error(), ForbiddenException)
        assert subscription.closed is True


def test_watchGraph_tokenExchangeUnavailable_keepsReconnecting(token_server: Any) -> None:
    """The platform being briefly unreachable during the token exchange is transient, as in Java (#1302)."""
    server    = token_server(fail_with=grpc.StatusCode.UNAVAILABLE, cdc={"batches": [[]]})
    collector = Collector()

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        deadline = time.monotonic() + 10.0
        while len(server.service.requests) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)

        assert len(server.service.requests) >= 2, "the exchange is tried again"
        assert collector.errors == [], "and the failure is not reported"
        assert subscription.closed is False
        subscription.close()


def test_watchGraph_whileTheServerIsUnreachable_keepsReconnecting() -> None:
    """A consumer that starts before its server, or runs through a server restart, keeps its stream (#1302)."""
    collector = Collector()

    with CyrockDbClient(host="localhost", port=1, api_key="any-key") as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), collector)
        time.sleep(3)

        assert subscription.closed is False, f"the subscription gave up: {collector.errors}"
        assert collector.errors == []
        subscription.close()


def test_lastLsn_resumedFrom50BeforeTheFirstEvent_is50(token_server: Any) -> None:
    """The resume position is the checkpoint until a new event arrives, as in Java (#1251)."""
    server = token_server(cdc={"batches": [[]]})

    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.resume_from(50), Collector())
        try:
            assert subscription.last_lsn == 50
        finally:
            subscription.close()


# ─── Public surface ────────────────────────────────────────────────────────


def test_changeStreamTypes_areExportedFromThePackage() -> None:
    """watch_graph takes a ChangeListener and returns a ChangeStreamSubscription, so a caller can name both."""
    assert "ChangeListener" in cyrock_db.__all__
    assert "ChangeStreamSubscription" in cyrock_db.__all__


def test_watchGraph_returnsTheExportedSubscriptionType(token_server: Any) -> None:
    server = token_server(cdc={"batches": [[]]})
    listener: ChangeListener = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), listener) as subscription:
        assert isinstance(subscription, ChangeStreamSubscription)


# ─── Options and filters ───────────────────────────────────────────────────


def test_theFilter_isEncodedInFull(token_server: Any) -> None:
    server  = token_server(cdc={"batches": [[]]})
    options = WatchOptions(
        start=WatchStart.FROM_NOW,
        include_vectors=True,
        filter=ChangeFilter(
            ops=[ChangeOp.CREATE, ChangeOp.DELETE],
            entity_kinds=[EntityKind.NODE],
            labels=["Concept"],
            metadata_predicate="rank > 1",
        ),
    )
    with _client(server) as client, client.watch_graph(GRAPH, options, Collector()):
        _wait_for_request(server)

    sent = server.cdc.requests[0]
    assert sent.include_vectors is True
    assert list(sent.filter.labels) == ["Concept"]
    assert sent.filter.metadata_predicate == "rank > 1"
    assert len(sent.filter.ops) == 2 and len(sent.filter.entity_kinds) == 1


def test_theFilter_metadataPredicateParameters_areEncodedAsAStruct(token_server: Any) -> None:
    server  = token_server(cdc={"batches": [[]]})
    options = WatchOptions(
        start=WatchStart.FROM_NOW,
        filter=ChangeFilter(metadata_predicate="owner = $o", metadata_predicate_parameters={"o": "alice"}),
    )
    with _client(server) as client, client.watch_graph(GRAPH, options, Collector()):
        _wait_for_request(server)

    sent = server.cdc.requests[0]
    assert sent.filter.metadata_predicate == "owner = $o"
    assert sent.filter.metadata_predicate_parameters.fields["o"].string_value == "alice"


def test_changeFilter_noneParameterValue_raisesValueError() -> None:
    with pytest.raises(ValueError):
        ChangeFilter(metadata_predicate="owner = $o", metadata_predicate_parameters={"o": None})


def test_watchCollection_sendsTheCollectionResourceKind(token_server: Any) -> None:
    from cyrock_db._proto import cyrock_db_cdc_pb2 as cdc_pb2

    server = token_server(cdc={"batches": [[]]})
    with _client(server) as client, client.watch_collection(
        COLLECTION, WatchOptions.from_now(), Collector()
    ):
        _wait_for_request(server)

    assert server.cdc.requests[0].resource_kind == cdc_pb2.ResourceKind.COLLECTION
    assert server.cdc.requests[0].resource_id == COLLECTION


def test_watchOptions_negativeResumeLsn_isRejected() -> None:
    with pytest.raises(ValueError, match="from_lsn must not be negative"):
        WatchOptions.resume_from(-1)


def test_close_isIdempotent(token_server: Any) -> None:
    server = token_server(cdc={"batches": [[]]})
    with _client(server) as client:
        subscription = client.watch_graph(GRAPH, WatchOptions.from_now(), Collector())
        subscription.close()
        subscription.close()
        assert subscription.closed is True


# ─── The asyncio form ──────────────────────────────────────────────────────


def test_theAsyncClient_yieldsEventsAsAnIterator(token_server: Any) -> None:
    server = token_server(cdc={"batches": [[change_event(1), change_event(2)]]})

    async def collect() -> list[int]:
        async with AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key") as client:
            return [
                event.lsn
                async for event in await client.watch_graph(GRAPH, WatchOptions.from_now())
            ]

    assert asyncio.run(collect()) == [1, 2]


def test_theAsyncClient_sendsTheExchangedTokenOnTheStream(token_server: Any) -> None:
    """grpc.aio consults an interceptor only for the first call type it implements, so the auth interceptor
    has to be registered for streams separately - without that, the stream carried no credential at all."""
    server = token_server(token="jwt-stream", cdc={"batches": [[change_event(1)]]})

    async def collect() -> list[int]:
        async with AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key") as client:
            return [event.lsn async for event in await client.watch_graph(GRAPH, WatchOptions.from_now())]

    assert asyncio.run(collect()) == [1]
    assert ("authorization", "Bearer jwt-stream") in server.cdc.metadata


def test_theAsyncIterator_decodesTheSameEventsAsTheListener(token_server: Any) -> None:
    server    = token_server(cdc={"batches": [[change_event(5, labels=("A",))]] * 2})
    collector = Collector()

    with _client(server) as client, client.watch_graph(GRAPH, WatchOptions.from_now(), collector):
        collector.wait_for(1)

    async def collect() -> list[ChangeEvent]:
        async with AsyncCyrockDbClient(host="127.0.0.1", port=server.port, api_key="api-key") as client:
            return [e async for e in await client.watch_graph(GRAPH, WatchOptions.from_now())]

    assert asyncio.run(collect())[0] == collector.events[0]


def _wait_for_request(server: Any, timeout: float = 5.0) -> None:
    """Waits until the stream has actually opened, so an assertion is not racing the thread."""
    deadline = threading.Event()
    for _ in range(int(timeout * 100)):
        if server.cdc.requests:
            return
        deadline.wait(0.01)
    raise AssertionError("the change stream never opened")
