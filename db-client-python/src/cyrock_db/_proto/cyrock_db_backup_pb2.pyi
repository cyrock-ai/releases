import datetime

from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class BackupStatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class RestorePointsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class TriggerCheckpointRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class BackupStatusProto(_message.Message):
    __slots__ = ("storage", "enabled", "target", "running", "lag_seconds", "queued_items", "queued_bytes", "shipped_bytes", "failures", "last_failure_at", "last_failure", "last_checkpoint_at", "last_hub_files_at", "error", "remote")
    STORAGE_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    TARGET_FIELD_NUMBER: _ClassVar[int]
    RUNNING_FIELD_NUMBER: _ClassVar[int]
    LAG_SECONDS_FIELD_NUMBER: _ClassVar[int]
    QUEUED_ITEMS_FIELD_NUMBER: _ClassVar[int]
    QUEUED_BYTES_FIELD_NUMBER: _ClassVar[int]
    SHIPPED_BYTES_FIELD_NUMBER: _ClassVar[int]
    FAILURES_FIELD_NUMBER: _ClassVar[int]
    LAST_FAILURE_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_FAILURE_FIELD_NUMBER: _ClassVar[int]
    LAST_CHECKPOINT_AT_FIELD_NUMBER: _ClassVar[int]
    LAST_HUB_FILES_AT_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    REMOTE_FIELD_NUMBER: _ClassVar[int]
    storage: str
    enabled: bool
    target: str
    running: bool
    lag_seconds: float
    queued_items: int
    queued_bytes: int
    shipped_bytes: int
    failures: int
    last_failure_at: _timestamp_pb2.Timestamp
    last_failure: str
    last_checkpoint_at: _timestamp_pb2.Timestamp
    last_hub_files_at: _timestamp_pb2.Timestamp
    error: str
    remote: bool
    def __init__(self, storage: _Optional[str] = ..., enabled: bool = ..., target: _Optional[str] = ..., running: bool = ..., lag_seconds: _Optional[float] = ..., queued_items: _Optional[int] = ..., queued_bytes: _Optional[int] = ..., shipped_bytes: _Optional[int] = ..., failures: _Optional[int] = ..., last_failure_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., last_failure: _Optional[str] = ..., last_checkpoint_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., last_hub_files_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., error: _Optional[str] = ..., remote: bool = ...) -> None: ...

class BackupStatusList(_message.Message):
    __slots__ = ("storages",)
    STORAGES_FIELD_NUMBER: _ClassVar[int]
    storages: _containers.RepeatedCompositeFieldContainer[BackupStatusProto]
    def __init__(self, storages: _Optional[_Iterable[_Union[BackupStatusProto, _Mapping]]] = ...) -> None: ...

class RestorePointsProto(_message.Message):
    __slots__ = ("storage", "enabled", "oldest", "newest", "cells", "checkpoints", "error", "remote")
    STORAGE_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    OLDEST_FIELD_NUMBER: _ClassVar[int]
    NEWEST_FIELD_NUMBER: _ClassVar[int]
    CELLS_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINTS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    REMOTE_FIELD_NUMBER: _ClassVar[int]
    storage: str
    enabled: bool
    oldest: _timestamp_pb2.Timestamp
    newest: _timestamp_pb2.Timestamp
    cells: int
    checkpoints: int
    error: str
    remote: bool
    def __init__(self, storage: _Optional[str] = ..., enabled: bool = ..., oldest: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., newest: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., cells: _Optional[int] = ..., checkpoints: _Optional[int] = ..., error: _Optional[str] = ..., remote: bool = ...) -> None: ...

class RestorePointsList(_message.Message):
    __slots__ = ("storages",)
    STORAGES_FIELD_NUMBER: _ClassVar[int]
    storages: _containers.RepeatedCompositeFieldContainer[RestorePointsProto]
    def __init__(self, storages: _Optional[_Iterable[_Union[RestorePointsProto, _Mapping]]] = ...) -> None: ...

class CheckpointReportProto(_message.Message):
    __slots__ = ("storage", "enabled", "cells_asked", "cells_checkpointed", "cells_deferred", "hub_files", "error", "cells_failed")
    STORAGE_FIELD_NUMBER: _ClassVar[int]
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    CELLS_ASKED_FIELD_NUMBER: _ClassVar[int]
    CELLS_CHECKPOINTED_FIELD_NUMBER: _ClassVar[int]
    CELLS_DEFERRED_FIELD_NUMBER: _ClassVar[int]
    HUB_FILES_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    CELLS_FAILED_FIELD_NUMBER: _ClassVar[int]
    storage: str
    enabled: bool
    cells_asked: int
    cells_checkpointed: int
    cells_deferred: int
    hub_files: bool
    error: str
    cells_failed: int
    def __init__(self, storage: _Optional[str] = ..., enabled: bool = ..., cells_asked: _Optional[int] = ..., cells_checkpointed: _Optional[int] = ..., cells_deferred: _Optional[int] = ..., hub_files: bool = ..., error: _Optional[str] = ..., cells_failed: _Optional[int] = ...) -> None: ...

class CheckpointReportList(_message.Message):
    __slots__ = ("storages",)
    STORAGES_FIELD_NUMBER: _ClassVar[int]
    storages: _containers.RepeatedCompositeFieldContainer[CheckpointReportProto]
    def __init__(self, storages: _Optional[_Iterable[_Union[CheckpointReportProto, _Mapping]]] = ...) -> None: ...
