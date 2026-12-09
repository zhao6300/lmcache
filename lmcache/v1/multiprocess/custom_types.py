# SPDX-License-Identifier: Apache-2.0
"""Old import path of the shared protocol types in
:mod:`lmcache.v1.common.custom_types`."""

# First Party
from lmcache.v1.common.custom_types import (
    KV_EVENT_KIND_REMOVED,
    KV_EVENT_KIND_STORED,
    KV_EVENT_MEDIUM_CPU,
    NO_SESSION_END_INFO,
    TRANSFER_QUERY,
    BlockAllocationRecord,
    CBMatchResult,
    CBUnifiedLookupResult,
    GroupLayout,
    IPCCacheServerKey,
    KVEventBatch,
    KVEventRecord,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
    RegisterEngineDrivenContextResponse,
    RegisterKVCacheResponse,
    RequestSnapshot,
    RequestSnapshotEntry,
    SessionEndInfo,
)
from lmcache.v1.platform.base.ipc_wrapper import KVCache

__all__ = [
    "KV_EVENT_KIND_REMOVED",
    "KV_EVENT_KIND_STORED",
    "KV_EVENT_MEDIUM_CPU",
    "NO_SESSION_END_INFO",
    "TRANSFER_QUERY",
    "BlockAllocationRecord",
    "CBMatchResult",
    "CBUnifiedLookupResult",
    "GroupLayout",
    "IPCCacheServerKey",
    "KVCache",
    "KVEventBatch",
    "KVEventRecord",
    "PrepareRetrieveResponse",
    "PrepareStoreResponse",
    "RegisterEngineDrivenContextPayload",
    "RegisterEngineDrivenContextResponse",
    "RegisterKVCacheResponse",
    "RequestSnapshot",
    "RequestSnapshotEntry",
    "SessionEndInfo",
]
