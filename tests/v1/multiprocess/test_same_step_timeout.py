# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the same-step RETRIEVE timeout path.

A same-step load waits on the server's raw RETRIEVE response. Two different
server-side failures produce the same client-side symptom:

- the RETRIEVE handler is blocked and never returns (A);
- the handler returned but the response never resolves the client future (B).

Both must surface as ``LMCacheTimeoutError`` from
``DeviceMessagingFuture.wait_on_stream``. The client cannot tell them apart;
only server-side call-duration metrics can. These tests pin the client-side
contract so a future change cannot turn the timeout into a silent success or
a different exception.
"""

# Standard
import threading

# Third Party
import pytest
import torch
import zmq

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.mp_observability.errors import LMCacheTimeoutError
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.futures import MessagingFuture

# The CPU device has a stub event backend, so the device-aware future can be
# exercised without a GPU.
_CPU_DEVICE = torch.device("cpu")
_TIMEOUT_S = 0.2


class _BlockingRetrieveModule:
    """A server module whose RETRIEVE handler blocks until released."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int,
    ) -> tuple[bytes, bool]:
        """Block the affinity worker, simulating a stuck handler."""
        del key, instance_id, block_ids, event_ipc_handle, skip_first_n_tokens
        self.entered.set()
        self.release.wait(timeout=10.0)
        return b"", False


def _key() -> IPCCacheServerKey:
    """Build a small key for the simulated RETRIEVE request."""
    return IPCCacheServerKey(
        model_name="sim",
        world_size=1,
        worker_id=0,
        token_bytes=pack_token_ids(range(8)),
        start=0,
        end=8,
        request_id="same-step-timeout",
    )


def test_blocked_retrieve_handler_times_out() -> None:
    """A blocked RETRIEVE handler leaves the same-step wait pending until timeout."""
    module = _BlockingRetrieveModule()
    config = MPServerConfig(
        transport="zmq",
        host="127.0.0.1",
        port=0,
        max_gpu_workers=1,
        max_cpu_workers=1,
    )
    server = create_request_server([module], config)
    url = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    server.start()
    client = RequestClientFactory.create(url, context=zmq.Context.instance())
    raw_future: MessagingFuture[tuple[bytes, bool]] | None = None
    try:
        raw_future = client.retrieve(_key(), 1, [[0]], b"", 0)
        assert module.entered.wait(2.0), "server RETRIEVE handler never ran"
        assert not raw_future.wait(_TIMEOUT_S)

        device_future = raw_future.to_device_future(device=_CPU_DEVICE)
        with pytest.raises(
            LMCacheTimeoutError,
            match="raw result not available within timeout",
        ):
            device_future.wait_on_stream(None, timeout=_TIMEOUT_S)
    finally:
        module.release.set()
        if raw_future is not None:
            assert raw_future.wait(2.0), "future did not complete after release"
        client.close()
        server.close()


def test_lost_retrieve_response_times_out() -> None:
    """A response that never resolves the future has the same timeout symptom."""
    raw_future: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()
    assert not raw_future.wait(_TIMEOUT_S)

    device_future = raw_future.to_device_future(device=_CPU_DEVICE)
    with pytest.raises(
        LMCacheTimeoutError,
        match="raw result not available within timeout",
    ):
        device_future.wait_on_stream(None, timeout=_TIMEOUT_S)
