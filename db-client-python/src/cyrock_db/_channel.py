"""Connection settings, and the channel they build.

Mirrors ``CyrockDbClientGrpc.Builder`` and its ``newChannelBuilder`` / ``applyChannelOptions``. Java
exposes these through a fluent builder; Python takes them as keyword arguments, which is the same
set of knobs with the same defaults and one less type to learn.

``retry_policy`` becomes a channel option too, though Java sets it differently: Java hands the channel
builder a service config map, here it is the same config as JSON in the ``grpc.service_config``
argument. Both are built from the same ``idempotency_level`` options in the protocol, so both SDKs
retry the same operations.

The one option that is not a channel option is ``call_timeout``. Java installs a
``CallDeadlineInterceptor`` because a deadline set on a stub is an absolute instant, fixed when the
stub is built, so a long-lived client would see every call after the first few minutes fail
immediately. grpc-python takes a per-call ``timeout`` in seconds instead, which is relative and has
no such trap - so the facades pass it on each unary call and leave streaming calls alone. A Change
Data Capture subscription is meant to stay open; a request timeout on it would tear the stream down
on a schedule and the reconnect loop would look like a flapping server.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import grpc

from ._retry_config import service_config
from .types import RetryPolicy

__all__ = ["ClientOptions"]

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 7290


def _checked_timeout(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if value <= 0:
        raise ValueError(f"{name} must be positive, was {value}")
    return value


@dataclass(frozen=True)
class ClientOptions:
    """How to reach the server, and how calls on that connection behave.

    ``port`` defaults to 7290, the client gateway that fronts both planes. That default matters: the
    client sends platform-plane calls (the API-key exchange) and data-plane calls over one channel,
    so a bare data-server port such as 7292 is not a usable target - it serves the data plane only,
    and the client connects successfully and then fails during the key exchange rather than at
    connect time.

    :param host: hostname or IP (default ``localhost``)
    :param port: gRPC port (default 7290)
    :param use_plaintext: ``True`` for plaintext, ``False`` for TLS (default ``True``)
    :param api_key: exchanged for a short-lived JWT and attached to every call; ``None`` for
        unauthenticated access
    :param channel_credentials: custom credentials, e.g. mutual TLS. Takes precedence over
        ``use_plaintext``
    :param call_timeout: seconds a single request may take before it fails with
        ``DeadlineExceededException``. Per request, not a budget for the client's lifetime. Change
        Data Capture subscriptions are exempt. ``None`` for none, the default. With a ``retry_policy``
        it covers the request and all its retries, so it also bounds how long a caller waits for a
        server that is coming back
    :param retry_policy: how a call that failed with ``UNAVAILABLE`` is retried - reads only, unless the
        policy also retries writes. See :class:`~cyrock_db.types.RetryPolicy`. ``None`` for no retries,
        the default
    :param keepalive_time: seconds the channel stays idle before sending an HTTP/2 keep-alive ping.
        Worth setting when the connection crosses a load balancer or NAT that drops idle connections
        silently: without a ping, the client discovers the connection is gone only when a request
        fails on it. The servers and the all-in-one image's gateway permit a ping every 10 seconds, so
        set 10 or more: a shorter interval is answered with ``GOAWAY too_many_pings``
    :param keepalive_timeout: seconds to wait for a keep-alive ping to be answered before treating
        the connection as dead
    :param max_inbound_message_size: the largest response accepted, in bytes; 0, the default, for
        :attr:`DEFAULT_MAX_INBOUND_MESSAGE_SIZE` (64 MiB), which takes a record of the server's maximum record size
        (4 MiB by default) and a result of its maximum result size (32 MiB by default). gRPC's own default of 4 MiB
        took neither
    :param consistent_reads: ``True`` to have every call ask for a consistent read: the data server first asks
        the storage whether another data server committed to the collection or graph the call reads, one more
        round trip on the server, so the call sees every write that returned before it was sent, whichever data
        server took it. ``False``, the default, reads what the data server holds, which includes every write it
        took itself and another data server's within one notification latency. Writes always work on the
        current data. Create a second client with it for the reads that need it. A consistent read sees such a
        write in every part of the collection or graph, also in the parts the data server had read before: it
        waits for the write's change notification, at most 5 seconds. Should the notification not arrive by
        then, the data server logs a warning and a part it had read before may still be read as it was
    """

    host:                    str                            = DEFAULT_HOST
    port:                    int                            = DEFAULT_PORT
    use_plaintext:           bool                           = True
    api_key:                 str | None                     = None
    channel_credentials:     grpc.ChannelCredentials | None = None
    call_timeout:            float | None                   = None
    retry_policy:            RetryPolicy | None             = None
    keepalive_time:          float | None                   = None
    keepalive_timeout:       float | None                   = None
    max_inbound_message_size: int                           = 0
    consistent_reads:        bool                           = False

    DEFAULT_MAX_INBOUND_MESSAGE_SIZE: ClassVar[int] = 64 * 1024 * 1024
    """The largest response accepted when ``max_inbound_message_size`` is 0, as Java's
    ``CyrockDbClientGrpc.DEFAULT_MAX_INBOUND_MESSAGE_SIZE`` (#1441, #1503)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_timeout",      _checked_timeout("call_timeout", self.call_timeout))
        object.__setattr__(self, "keepalive_time",    _checked_timeout("keepalive_time", self.keepalive_time))
        object.__setattr__(self, "keepalive_timeout", _checked_timeout("keepalive_timeout", self.keepalive_timeout))
        if self.retry_policy is not None and not isinstance(self.retry_policy, RetryPolicy):
            raise TypeError(f"retry_policy must be a RetryPolicy, was {type(self.retry_policy).__name__}")
        if self.max_inbound_message_size < 0:
            raise ValueError(f"max_inbound_message_size must not be negative, was {self.max_inbound_message_size}")

    @property
    def target(self) -> str:
        return f"{self.host}:{self.port}"

    def channel_arguments(self) -> list[tuple[str, int | str]]:
        """The gRPC channel arguments these settings imply."""
        arguments: list[tuple[str, int | str]] = []
        if self.keepalive_time is not None:
            arguments.append(("grpc.keepalive_time_ms", int(self.keepalive_time * 1000)))
        if self.keepalive_timeout is not None:
            arguments.append(("grpc.keepalive_timeout_ms", int(self.keepalive_timeout * 1000)))
        arguments.append((
            "grpc.max_receive_message_length",
            self.max_inbound_message_size if self.max_inbound_message_size > 0
            else self.DEFAULT_MAX_INBOUND_MESSAGE_SIZE,
        ))
        if self.retry_policy is not None:
            arguments.append(("grpc.enable_retries", 1))
            arguments.append(("grpc.service_config", service_config(self.retry_policy)))
        return arguments

    def credentials(self) -> grpc.ChannelCredentials | None:
        """The credentials to build a channel with, or ``None`` to build an insecure one."""
        if self.channel_credentials is not None:
            return self.channel_credentials
        return None if self.use_plaintext else grpc.ssl_channel_credentials()
