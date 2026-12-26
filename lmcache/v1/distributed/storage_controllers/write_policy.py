# SPDX-License-Identifier: Apache-2.0
"""
Write policy interface and default implementation for L1 placement decisions.

The write policy decides, for every key an engine store reserves, which L1
manager holds the object. ``StorageManager.reserve_write`` asks it once per
batch, before any allocation.
"""

# Standard
from abc import ABC, abstractmethod

# Third Party
import torch

# First Party
from lmcache.v1.common.frozen_interface import frozen_interface
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.system_detection import NumaTopology, get_numa_topology
from lmcache.v1.distributed.api import L1ManagerId, ObjectKey, is_unfull_chunk
from lmcache.v1.distributed.config import UNFULL_CHUNK_L1_TAG
from lmcache.v1.distributed.internal_api import L1ManagerInterface

logger = init_logger(__name__)


def _split_unfull_chunks(
    keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]
) -> tuple[dict[L1ManagerId, list[ObjectKey]], list[ObjectKey]]:
    """Place unfull-chunk keys in the unfull-chunk L1.

    Returns:
        The placement of the unfull-chunk keys, and the keys left for the
        caller to place. Without an unfull-chunk L1 every key is left, with a
        warning when some are unfull-chunk keys.
    """
    unfull = [key for key in keys if is_unfull_chunk(key)]
    if not unfull:
        return {}, list(keys)
    unfull_l1 = next(
        (m for m in l1_managers if m.config.tag == UNFULL_CHUNK_L1_TAG), None
    )
    if unfull_l1 is None:
        logger.warning(
            "No unfull-chunk L1: placing %d unfull-chunk keys with the full "
            "chunks, please use --unfull-chunk-l1-size-gb to configure memory "
            "for unfull chunks",
            len(unfull),
        )
        return {}, list(keys)
    rest = [key for key in keys if not is_unfull_chunk(key)]
    return {unfull_l1.l1_manager_id: unfull}, rest


@frozen_interface
class WritePolicy(ABC):
    """
    Abstract interface for L1 write placement.

    The write policy is called by the StorageManager to decide which L1
    manager each key is reserved in (select_write_targets).
    """

    @abstractmethod
    def select_write_targets(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """
        Decide which L1 manager reserves each key.

        Args:
            keys: Keys an engine store is about to write.
            l1_managers: The L1 managers in placement order. A policy may
                read their memory tags, memory usage or configuration to
                decide.

        Returns:
            Mapping from ``l1_manager_id`` to the keys to reserve there.
            Every key appears exactly once across the mapping.
        """

    def select_write_targets_from(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
        origin_device: torch.device | int | None,
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """
        Decide which L1 manager reserves each key for a store from one GPU.

        Policies that place by origin override this. The default ignores the
        origin and defers to :meth:`select_write_targets`.

        Args:
            keys: Keys an engine store is about to write.
            l1_managers: The L1 managers in placement order.
            origin_device: The GPU the store reads from, or ``None`` when the
                caller does not know it.

        Returns:
            Same contract as :meth:`select_write_targets`.
        """
        return self.select_write_targets(keys, l1_managers)

    def select_spill_targets(
        self,
        l1_manager_id: L1ManagerId,
        origin_device: torch.device | int | None,
        l1_managers: list[L1ManagerInterface],
    ) -> list[L1ManagerId]:
        """
        Name the L1 managers to try, in order, when one runs out of memory.

        Args:
            l1_manager_id: The L1 manager that returned out-of-memory.
            origin_device: The GPU the store reads from, or ``None``.
            l1_managers: The L1 managers in placement order.

        Returns:
            ``l1_manager_id`` values to retry the failed keys on, nearest
            first. Empty, the default, keeps an out-of-memory failure as is.
        """
        return []


# -----------------------------------------------------------------------------
# Registry: write policy name -> policy class
# -----------------------------------------------------------------------------

_WRITE_POLICY_REGISTRY: dict[str, type[WritePolicy]] = {}


def register_write_policy(
    name: str,
    policy_cls: type[WritePolicy],
) -> None:
    """
    Register a write policy class under a name.

    Each policy module should call this at import time.

    Args:
        name: Policy name (e.g. "default").
        policy_cls: A concrete WritePolicy subclass.

    Raises:
        ValueError: If ``name`` is already registered.
    """
    if name in _WRITE_POLICY_REGISTRY:
        raise ValueError(f"Write policy already registered: {name!r}")
    _WRITE_POLICY_REGISTRY[name] = policy_cls


def get_registered_write_policies() -> list[str]:
    """Return the list of registered write policy names."""
    return list(_WRITE_POLICY_REGISTRY)


def create_write_policy(name: str) -> WritePolicy:
    """
    Create a write policy instance by name.

    Args:
        name: Registered policy name.

    Returns:
        A new WritePolicy instance.

    Raises:
        ValueError: If no policy is registered under the given name.
    """
    if name not in _WRITE_POLICY_REGISTRY:
        known = ", ".join(sorted(_WRITE_POLICY_REGISTRY)) or "(none)"
        raise ValueError(f"Unknown write policy {name!r}. Known: {known}")
    return _WRITE_POLICY_REGISTRY[name]()


class DefaultWritePolicy(WritePolicy):
    """
    Default write policy: unfull-chunk keys (see
    :func:`~lmcache.v1.distributed.api.is_unfull_chunk`) go to the unfull-chunk
    L1, every other key to the first L1 in placement order.
    """

    def select_write_targets(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """Reserve unfull-chunk keys in the unfull-chunk L1, the rest in the
        first L1.

        Without an unfull-chunk L1, unfull-chunk keys also go to the first L1,
        with a warning.
        """
        targets, rest = _split_unfull_chunks(keys, l1_managers)
        if rest:
            targets.setdefault(l1_managers[0].l1_manager_id, []).extend(rest)
        return targets


class NumaWritePolicy(WritePolicy):
    """
    Place a store in the L1 of the NUMA node its GPU is on.

    When that L1 is out of memory the keys spill to the other nodes' L1s,
    nearest node first, so a full node does not fail a store another node can
    hold. A store without a known origin goes to the first L1, as in the
    default policy. Unfull-chunk keys go to the unfull-chunk L1, as in the
    default policy, and no other key is placed or spilled there: it is sized
    for tails only.
    """

    def __init__(self, topology: NumaTopology | None = None) -> None:
        """
        Args:
            topology: The host's NUMA topology; detected on first use if None.
        """
        self._topology = topology

    def select_write_targets(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """Reserve unfull-chunk keys in the unfull-chunk L1, the rest in the
        first node L1."""
        return self.select_write_targets_from(keys, l1_managers, None)

    def select_write_targets_from(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
        origin_device: torch.device | int | None,
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """Reserve unfull-chunk keys in the unfull-chunk L1, the rest in the
        L1 on the origin GPU's NUMA node."""
        targets, rest = _split_unfull_chunks(keys, l1_managers)
        if rest:
            owner = self._preferred(self._node_l1s(l1_managers), origin_device)
            targets.setdefault(owner, []).extend(rest)
        return targets

    def select_spill_targets(
        self,
        l1_manager_id: L1ManagerId,
        origin_device: torch.device | int | None,
        l1_managers: list[L1ManagerInterface],
    ) -> list[L1ManagerId]:
        """Return the other node L1s ordered by NUMA distance from the full
        one; none for the unfull-chunk L1 or an L1 not bound to a node."""
        by_id = {m.l1_manager_id: m for m in l1_managers}
        node = by_id[l1_manager_id].config.memory_config.numa_node
        if node is None:
            return []
        nodes_by_distance = self._get_topology().nodes_by_distance(node)
        others = [
            m for m in self._node_l1s(l1_managers) if m.l1_manager_id != l1_manager_id
        ]
        return [
            m.l1_manager_id
            for m in sorted(
                others,
                key=lambda m: self._rank(m, nodes_by_distance),
            )
        ]

    @staticmethod
    def _node_l1s(
        l1_managers: list[L1ManagerInterface],
    ) -> list[L1ManagerInterface]:
        return [m for m in l1_managers if m.config.tag != UNFULL_CHUNK_L1_TAG]

    def _get_topology(self) -> NumaTopology:
        if self._topology is None:
            self._topology = get_numa_topology()
        return self._topology

    def _preferred(
        self,
        l1_managers: list[L1ManagerInterface],
        origin_device: torch.device | int | None,
    ) -> L1ManagerId:
        gpu_index = (
            origin_device.index
            if isinstance(origin_device, torch.device)
            else origin_device
        )
        if gpu_index is None:
            return l1_managers[0].l1_manager_id
        node = self._get_topology().node_of_gpu(gpu_index)
        for manager in l1_managers:
            if manager.config.memory_config.numa_node == node:
                return manager.l1_manager_id
        return l1_managers[0].l1_manager_id

    @staticmethod
    def _rank(manager: L1ManagerInterface, nodes_by_distance: list[int]) -> int:
        node = manager.config.memory_config.numa_node
        if node in nodes_by_distance:
            return nodes_by_distance.index(node)
        return len(nodes_by_distance)


register_write_policy("default", DefaultWritePolicy)
register_write_policy("numa", NumaWritePolicy)
