# SPDX-License-Identifier: Apache-2.0
"""NUMA-aware L1: placement by the requesting GPU's node, and spill when full."""

# Standard
from collections.abc import Callable, Iterator
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.system_detection import NumaTopology
from lmcache.v1.distributed.api import (
    UNFULL_CHUNK_ATTRIBUTE,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    UNFULL_CHUNK_L1_TAG,
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.storage_controllers import write_policy
from lmcache.v1.distributed.storage_manager import StorageManager
from tests.v1.distributed.utils import l1_managers_of, record_l1_managers
import lmcache.v1.memory_management as memory_management

pytestmark = pytest.mark.no_shared_allocator

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
OBJECT_BYTES = 4096

# GPUs 0-1 on node 0, GPU 2 on node 1, GPU 3 on node 2. Node 2 is nearer to
# node 0 than node 1 is.
TOPOLOGY = NumaTopology(
    gpu_to_node={0: 0, 1: 0, 2: 1, 3: 2},
    node_cpus={0: (0,), 1: (1,), 2: (2,)},
    node_distances={
        0: {0: 10, 1: 32, 2: 21},
        1: {0: 32, 1: 10, 2: 21},
        2: {0: 21, 1: 21, 2: 10},
    },
)
NumaStoreFactory = Callable[..., tuple[StorageManager, tuple[BaseL1Manager, ...]]]


def key(index: int, tail: bool = False) -> ObjectKey:
    """Return a deterministic test key; ``tail`` marks an unfull chunk's."""
    obj_key = ObjectKey(ObjectKey.IntHash2Bytes(index), "numa-test", 0)
    if tail:
        obj_key.extra_attributes[UNFULL_CHUNK_ATTRIBUTE] = True
    return obj_key


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


@pytest.fixture
def numa_store(monkeypatch: pytest.MonkeyPatch) -> Iterator[NumaStoreFactory]:
    """Create stores with one L1 per node; replace only host pinning and detection."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    monkeypatch.setattr(write_policy, "get_numa_topology", lambda: TOPOLOGY)
    stores: list[StorageManager] = []

    def create(
        objects_per_node: tuple[int, ...] = (2, 2, 2),
        unfull_chunk_objects: int = 0,
    ) -> tuple[StorageManager, tuple[BaseL1Manager, ...]]:
        configs = [
            L1ManagerConfig(
                L1MemoryManagerConfig(
                    size_in_bytes=count * OBJECT_BYTES,
                    use_lazy=False,
                    shm_name="",
                    numa_node=node,
                ),
                tag=f"numa{node}",
            )
            for node, count in enumerate(objects_per_node)
        ]
        store = StorageManager(
            StorageManagerConfig(
                l1_manager_config=configs[0],
                eviction_config=EvictionConfig("noop"),
                l1_manager_configs=configs,
                write_policy="numa",
                unfull_chunk_l1_size_in_bytes=unfull_chunk_objects * OBJECT_BYTES,
            )
        )
        stores.append(store)
        return store, tuple(cast(BaseL1Manager, m) for m in l1_managers_of(store))

    yield create
    for store in reversed(stores):
        store.close()


def owner_tag(store: StorageManager, owners: dict) -> set[str]:
    """Return the tags of the L1s ``reserve_write`` reports holding the keys."""
    by_id = {m.l1_manager_id: m.config.tag for m in l1_managers_of(store)}
    return {by_id[owner] for owner in owners.values()}


@pytest.mark.parametrize(
    "origin, expected_tag",
    [
        (0, "numa0"),
        (1, "numa0"),
        (2, "numa1"),
        (torch.device("cuda", 3), "numa2"),
        # No origin, or a GPU whose node is unknown, behaves like the default.
        (None, "numa0"),
        (9, "numa0"),
    ],
)
def test_store_goes_to_the_l1_of_the_gpus_node(
    numa_store: NumaStoreFactory, origin: torch.device | int | None, expected_tag: str
) -> None:
    store, _ = numa_store()
    _, owners = store.reserve_write([key(1)], LAYOUT, origin_device=origin)
    assert owner_tag(store, owners) == {expected_tag}


def test_full_l1_spills_to_the_nearest_node_first(
    numa_store: NumaStoreFactory,
) -> None:
    store, (node0, node1, node2) = numa_store((1, 1, 1))
    placed = []
    for index in range(1, 4):
        objects, owners = store.reserve_write([key(index)], LAYOUT, origin_device=0)
        assert len(objects) == 1
        placed.append(owner_tag(store, owners))

    # Own node first, then node 2 (distance 21), then node 1 (distance 32).
    assert placed == [{"numa0"}, {"numa2"}, {"numa1"}]
    assert store.reserve_write([key(4)], LAYOUT, origin_device=0) == ({}, {})
    assert [m.get_memory_usage()[0] for m in (node0, node1, node2)] == [
        OBJECT_BYTES
    ] * 3


def test_a_batch_that_does_not_fit_moves_together(
    numa_store: NumaStoreFactory,
) -> None:
    store, (node0, _, node2) = numa_store((1, 1, 2))
    objects, owners = store.reserve_write([key(1), key(2)], LAYOUT, origin_device=0)

    assert set(objects) == {key(1), key(2)}
    assert owner_tag(store, owners) == {"numa2"}
    assert node0.get_memory_usage()[0] == 0


def test_spilled_objects_complete_and_read_from_the_node_that_holds_them(
    numa_store: NumaStoreFactory,
) -> None:
    store, (node0, _, node2) = numa_store((1, 1, 1))
    for index in (1, 2):
        objects, owners = store.reserve_write([key(index)], LAYOUT, origin_device=0)
        store.finish_write(list(objects), owners)

    assert node0.get_object_state(key(1)) is not None
    assert node2.get_object_state(key(2)) is not None
    assert node0.get_object_state(key(2)) is None


def test_numa_aware_reports_whether_l1s_are_bound(
    numa_store: NumaStoreFactory,
) -> None:
    store, _ = numa_store()
    assert store.numa_aware


def test_unfull_chunks_go_to_the_unfull_chunk_l1(
    numa_store: NumaStoreFactory,
) -> None:
    """Tails keep their own pool; the rest of the store follows its GPU."""
    store, managers = numa_store(unfull_chunk_objects=2)
    tags = {m.l1_manager_id: m.config.tag for m in managers}

    _, owners = store.reserve_write(
        [key(1, tail=True), key(2)], LAYOUT, origin_device=2
    )

    assert {k.chunk_hash: tags[o] for k, o in owners.items()} == {
        key(1).chunk_hash: UNFULL_CHUNK_L1_TAG,
        key(2).chunk_hash: "numa1",
    }


def test_full_nodes_do_not_spill_into_the_unfull_chunk_l1(
    numa_store: NumaStoreFactory,
) -> None:
    """The unfull-chunk L1 is sized for tails only, so a full chunk that no
    node L1 can hold fails instead of taking a tail's room."""
    store, (*nodes, tail_l1) = numa_store((1, 1, 1), unfull_chunk_objects=2)
    for index in range(1, 4):
        objects, _ = store.reserve_write([key(index)], LAYOUT, origin_device=0)
        assert len(objects) == 1

    assert store.reserve_write([key(4)], LAYOUT, origin_device=0) == ({}, {})
    assert tail_l1.get_memory_usage()[0] == 0
