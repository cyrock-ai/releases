"""Platform administration types: projects, API keys and backups.

Mirrors ``ProjectInfo``, ``ApiKeyInfo``, ``ApiKeyStatus``, ``NewApiKeyRequest``, ``CreatedApiKey``, ``BackupStatus``
and ``RestorePoints`` from the ``data`` module, which the administration clients (``CyrockDbAdminClient``) take and
return.

Timestamps are timezone-aware :class:`~datetime.datetime` values in UTC, where Java has ``Instant``; an absent
one is ``None``. Permission sets are ``frozenset`` where Java has an unmodifiable ``Set``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

__all__ = [
    "MAX_EXPIRES_AT",
    "ApiKeyInfo",
    "ApiKeyStatus",
    "BackupStatus",
    "CreatedApiKey",
    "NewApiKeyRequest",
    "ProjectInfo",
    "RestorePoints",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

MAX_EXPIRES_AT = datetime.max.replace(tzinfo=timezone.utc)
"""The latest expiry a key can have, as Java's ``NewApiKeyRequest.MAX_EXPIRES_AT``: the end of year 9999 in UTC, the
end of the protobuf ``Timestamp`` range. For a key that never expires, leave ``expires_at`` as ``None``."""


class ApiKeyStatus(Enum):
    """The lifecycle state of an API key, as the platform reports it by name."""

    ACTIVE  = "ACTIVE"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"
    """The key is past its ``expires_at`` and authenticates nothing. The platform works this out when it reads the
    key and stores nothing: a key reads ``ACTIVE`` until its expiry passes and ``EXPIRED`` from then on."""
    UNKNOWN = "UNKNOWN"
    """A status this SDK version does not know, which a newer platform reports: the SDK's own member, never sent by
    the platform. It keeps a listing from a newer platform readable; upgrade the SDK to read the status itself."""


def _require_text(component: str, value: str | None) -> None:
    if value is None or not value.strip():
        raise ValueError(f"{component} must not be blank")


def _require_aware(component: str, value: datetime | None) -> None:
    # A naive datetime has no instant: read as local time on one machine and as UTC on the server, it would name two
    # different moments. Java's Instant cannot be ambiguous, so neither may this.
    if value is not None and value.utcoffset() is None:
        raise ValueError(f"{component} must be timezone-aware, was {value!r}")


@dataclass(frozen=True)
class ProjectInfo:
    """A project as the platform reports it to an administrator.

    :param id: the project's id
    :param organization_id: the organization that owns the project
    :param name: the project's display name
    :param created_at: when the project was created, or ``None`` if the platform did not report it
    :param enabled: whether the project is enabled
    """

    id:              str
    organization_id: str
    name:            str
    created_at:      datetime | None = None
    enabled:         bool            = True

    def __post_init__(self) -> None:
        _require_aware("created_at", self.created_at)


@dataclass(frozen=True)
class ApiKeyInfo:
    """An API key as the platform lists it: everything about it except its secret.

    The platform stores only a hash of a key's secret, so no listing can show it; it is handed out once, as
    :attr:`CreatedApiKey.secret`.

    :param id: the key's id. Not the secret; it authenticates nothing
    :param name: the key's display name
    :param user_id: the user the key acts for, or ``None`` for a key attributed to no user
    :param organization_id: the organization the key belongs to
    :param project_id: the project the key is pinned to, or ``None`` for an organization-wide key
    :param permissions: the permission names the key was granted, such as ``DOCUMENTS_READ``
    :param status: the key's lifecycle state
    :param created_at: when the key was created, or ``None`` if the platform did not report it
    :param expires_at: when the key expires, or ``None`` if it does not
    :param last_used_at: when the key last authenticated, or ``None`` if it never has
    :param revoked_at: when the key was revoked, or ``None`` if it has not been
    :param created_by_user_id: the id of the user whose credential minted the key, or ``None`` when a credential
        that names no user did (the setup token, the bootstrap, a key attributed to nobody) or the key was minted
        before the platform recorded it. Not always ``user_id``: an administrator may attribute a key to another
        person
    """

    id:                 str
    name:               str
    user_id:            str | None
    organization_id:    str
    project_id:         str | None
    permissions:        frozenset[str]
    status:             ApiKeyStatus
    created_at:         datetime | None = None
    expires_at:         datetime | None = None
    last_used_at:       datetime | None = None
    revoked_at:         datetime | None = None
    created_by_user_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        if not isinstance(self.status, ApiKeyStatus):
            raise ValueError(f"status must be an ApiKeyStatus, was {self.status!r}")
        for component in ("created_at", "expires_at", "last_used_at", "revoked_at"):
            _require_aware(component, getattr(self, component))


@dataclass(frozen=True)
class NewApiKeyRequest:
    """What an API key to create should be: its name, its tenant, the user it acts for and what it may do.

    The platform bounds every key twice, so a request asking for more is refused rather than narrowed: a key cannot
    be granted a permission the creating key does not hold, and a key attributed to a user cannot be granted one
    that user does not hold where the key acts. A key pinned to a project acts in that project only; one without a
    project acts across the organization.

    A blank ``project_id`` or ``user_id`` is read as absent. The permissions keep the order given.

    :param organization_id: the organization the key belongs to
    :param name: the key's display name
    :param project_id: the project the key is pinned to, or ``None`` for an organization-wide key. A creating key
        that is itself pinned to a project may only create keys pinned to that same project
    :param user_id: the user the key acts for, or ``None`` for none. A key attributed to a user is bounded by that
        user's membership on every call
    :param permissions: the permission names to grant, such as ``DOCUMENTS_READ``
    :param expires_at: when the key stops authenticating, timezone-aware, after the epoch and at most
        :data:`MAX_EXPIRES_AT`, or ``None`` for a key that does not expire
    :raises ValueError: if the organization, the name or a permission name is blank, or ``expires_at`` is naive, not
        after the epoch or after :data:`MAX_EXPIRES_AT`
    """

    organization_id: str
    name:            str
    project_id:      str | None      = None
    user_id:         str | None      = None
    permissions:     tuple[str, ...] = ()
    expires_at:      datetime | None = None

    def __post_init__(self) -> None:
        _require_text("organization_id", self.organization_id)
        _require_text("name", self.name)
        object.__setattr__(self, "project_id", _blank_to_none(self.project_id))
        object.__setattr__(self, "user_id", _blank_to_none(self.user_id))
        permissions = tuple(dict.fromkeys(_permissions(self.permissions)))
        for permission in permissions:
            _require_text("permission", permission)
        object.__setattr__(self, "permissions", permissions)
        _require_aware("expires_at", self.expires_at)
        # The platform reads a zero timestamp as no expiry, so the epoch would silently become a key that never
        # expires; an instant before it names no sensible expiry either.
        if self.expires_at is not None and self.expires_at <= _EPOCH:
            raise ValueError(f"expires_at must be after the epoch, was {self.expires_at.isoformat()}")
        # A datetime cannot pass year 9999 in its own zone, but in a zone behind UTC it can name an instant past
        # the end of 9999 in UTC, beyond the protobuf Timestamp range. Compared as instants, which cannot overflow.
        if self.expires_at is not None and self.expires_at > MAX_EXPIRES_AT:
            raise ValueError(
                f"expires_at must be at most {MAX_EXPIRES_AT.isoformat()}, was {self.expires_at.isoformat()}"
            )


def _blank_to_none(value: str | None) -> str | None:
    return value if value is not None and value.strip() else None


def _permissions(value: Iterable[str]) -> Iterable[str]:
    # A bare string is iterable too, and would grant one permission per character.
    if isinstance(value, str):
        raise ValueError(f"permissions must be a collection of names, not the string {value!r}")
    return value


@dataclass(frozen=True)
class CreatedApiKey:
    """A newly created API key together with its secret, which the platform shows this once.

    The platform keeps only a hash of the secret, so nothing can show it again: store it now. A lost secret is
    replaced by creating a new key and revoking the old one.

    Where Java hands out a zeroable ``char[]``, this is a ``str``: Python strings are immutable and cannot be zeroed,
    so there is nothing to gain from another type. The secret is left out of ``repr``, so printing or logging this
    object never shows it.

    :param api_key: the created key, as a listing would show it
    :param secret: the key's plaintext secret: what a client sends as its API key
    :raises ValueError: if the secret is empty
    """

    api_key: ApiKeyInfo
    secret:  str = field(repr=False)

    def __post_init__(self) -> None:
        if not self.secret:
            raise ValueError("secret must not be empty")


@dataclass(frozen=True)
class BackupStatus:
    """The incremental backup of one storage behind a deployment, as the platform reports it to a system operator:
    the platform server's own store, or a data server's embedded storage. On a storage server or cluster the data
    servers run no backup of their own; the engine's backup is watched on the engine side.

    Returned by :meth:`~cyrock_db.CyrockDbAdminClient.get_backup_status`.

    :param storage: which storage: ``platform`` for the platform server's store, a data server's instance id for
        its embedded storage, or the id of the storage server's or cluster's storage a data server on the remote
        backend uses
    :param enabled: whether the storage is backed up at all; every other field is unset if it is not
    :param target: the target directory the storage is mirrored into, or ``None``
    :param running: whether the backup thread is draining its queue right now
    :param lag_seconds: how long the oldest queued chunk has been waiting, 0 when nothing waits: how far the target
        is behind the storage
    :param queued_items: the chunks waiting to be shipped
    :param queued_bytes: the bytes they will ship
    :param shipped_bytes: the bytes shipped since the backup thread started
    :param failures: the copies that failed since the backup thread started, each tried again
    :param last_failure_at: when the last copy failed, or ``None`` if none did
    :param last_failure: what the last failure was, or ``None``
    :param last_checkpoint_at: when a cell last checkpointed its segment files into the target, or ``None`` if none
        did since the start
    :param last_hub_files_at: when the storage's own files were last copied into the target, or ``None`` if never
    :param error: why the storage could not be asked, e.g. a data server that did not answer, or ``None`` for a
        status the storage reported itself
    :param remote: whether the storage is a storage server's or cluster's, reported through a data server on the
        remote backend: its backup runs on the engine side, so the target is not known, and a cluster's state is
        its hub's and cell groups' combined
    :raises ValueError: if ``storage`` is blank, or a timestamp is naive
    """

    storage:            str
    enabled:            bool     = False
    target:             str | None = None
    running:            bool     = False
    lag_seconds:        float    = 0.0
    queued_items:       int      = 0
    queued_bytes:       int      = 0
    shipped_bytes:      int      = 0
    failures:           int      = 0
    last_failure_at:    datetime | None = None
    last_failure:       str | None = None
    last_checkpoint_at: datetime | None = None
    last_hub_files_at:  datetime | None = None
    error:              str | None = None
    remote:             bool     = False

    def __post_init__(self) -> None:
        _require_text("storage", self.storage)
        _require_aware("last_failure_at", self.last_failure_at)
        _require_aware("last_checkpoint_at", self.last_checkpoint_at)
        _require_aware("last_hub_files_at", self.last_hub_files_at)


@dataclass(frozen=True)
class RestorePoints:
    """The times one storage behind a deployment can be restored to from its incremental backup, as the platform
    reports them to a system operator, see :class:`BackupStatus`.

    Returned by :meth:`~cyrock_db.CyrockDbAdminClient.list_restore_points`.

    :param storage: which storage, as :attr:`BackupStatus.storage`
    :param enabled: whether the storage is backed up at all; every other field is unset if it is not
    :param oldest: the earliest time a restore can go back to: the oldest checkpoint still kept of the cell whose
        history the target holds the least of; ``None`` while every cell's history is complete in the target, when
        any time since the storage was created can be restored
    :param newest: the newest state the target holds, now less the backup's lag; ``None`` if the backup has not
        started
    :param cells: the cells the target holds, deleted ones included
    :param checkpoints: the checkpoints kept for them in all
    :param error: why the storage could not be asked, or ``None``, as :attr:`BackupStatus.error`
    :param remote: as :attr:`BackupStatus.remote`: the data server cannot read the target of a storage server or
        cluster, so only the newest state is known, from the backup's lag; the oldest and the counts are unset
    :raises ValueError: if ``storage`` is blank, or a timestamp is naive
    """

    storage:     str
    enabled:     bool = False
    oldest:      datetime | None = None
    newest:      datetime | None = None
    cells:       int = 0
    checkpoints: int = 0
    error:       str | None = None
    remote:      bool = False

    def __post_init__(self) -> None:
        _require_text("storage", self.storage)
        _require_aware("oldest", self.oldest)
        _require_aware("newest", self.newest)


@dataclass(frozen=True)
class CheckpointReport:
    """What a checkpoint on demand did for one storage behind a deployment, as the platform reports it to a system
    operator, see :class:`BackupStatus`: every active cell copied the segment files new since its last checkpoint
    into the backup target and the storage's own files were copied, so that a restore made afterwards replays the
    fewest chunks.

    Returned by :meth:`~cyrock_db.CyrockDbAdminClient.trigger_checkpoint`.

    :param storage: which storage, as :attr:`BackupStatus.storage`
    :param enabled: whether the storage is backed up at all; nothing was asked for a storage that is not
    :param cells_asked: the cells asked
    :param cells_checkpointed: the cells that wrote a checkpoint; the others had nothing changed since their last one
    :param cells_deferred: the cells that could not checkpoint yet, since their segment files hold stores the target
        does not have, which the next checkpoint takes
    :param hub_files: whether the storage's own files were copied
    :param error: why the storage could not be asked, or why its checkpoint failed, or ``None``
    :param cells_failed: the cells whose checkpoint the target refused, e.g. a target unreachable or full; the cells
        stay in service and the next checkpoint takes them. Last, after the fields that were there before it, so
        that a report built positionally keeps its meaning
    :raises ValueError: if ``storage`` is blank
    """

    storage:            str
    enabled:            bool = False
    cells_asked:        int  = 0
    cells_checkpointed: int  = 0
    cells_deferred:     int  = 0
    hub_files:          bool = False
    error:              str | None = None
    cells_failed:       int  = 0

    def __post_init__(self) -> None:
        _require_text("storage", self.storage)
