# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The copy path: a block being copied out is held, not pinned.

A store copies a GPU block to the CPU tier. The block must not be handed to a
new request while that copy is in flight, and it must go back to the allocator
when the copy lands or fails. The offload scheduler expresses the first half
with `BlockPool.unpin_blocks(..., hold=...)`: the pool counts the block free
again, and skips it until `release_hold()`. A failed copy must not read as a
landed one -- its block ids go to the engine as invalid.
"""

import queue
import threading
import time

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
    SimpleCPUOffloadConnector,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload import copy_backend as cb
from vllm.v1.simple_kv_offload.manager import (
    BoundaryStoreStats,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


def make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_blocks, enable_caching=False, hash_block_size=16)


def make_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with just the state the store hold needs."""
    manager = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    manager._gpu_block_pool = pool
    manager._lazy_mode = False
    manager._store_held_gpu_blocks = set()
    return manager


def free_ids(pool: BlockPool) -> list[int]:
    return [block.block_id for block in pool.free_block_queue.iter_blocks_after(None)]


def queued_store(pool: BlockPool, num_blocks: int) -> list[int]:
    """Take blocks, pin them for a transfer, and queue their store."""
    blocks = pool.get_new_blocks(num_blocks)
    pool.touch(blocks)  # the transfer pin, as prepare_store_specs takes it
    return [block.block_id for block in blocks]


def test_a_block_being_copied_is_not_handed_out_mid_copy():
    """The store's block is free but held, so no request gets it."""
    pool = make_pool()
    manager = make_scheduler(pool)
    # Fill the pool: every block a request could be given is a copy source, so
    # the hold is the only thing keeping its bytes out of a new request.
    free_before = pool.get_num_free_blocks()
    block_ids = queued_store(pool, free_before)
    # Queue the store: the transfer pin becomes a hold, so the blocks count as
    # free while the copy is in flight.
    manager._hold_store_blocks(block_ids)
    # The request finishes and releases its own refs.
    pool.unpin_blocks(
        [pool.blocks[block_id] for block_id in block_ids],
        on_reuse=lambda block: None,
    )

    assert set(free_ids(pool)) == set(block_ids)
    # The blocks are queued but a held block is not advertised free, so the
    # count drops by every block being copied and the request is refused.
    assert pool.get_num_free_blocks() == free_before - len(block_ids)
    with pytest.raises(ValueError):
        pool.get_new_blocks(1)


def test_the_hold_is_released_when_the_copy_lands():
    """A landed copy drops the hold and the block is allocatable again."""
    pool = make_pool()
    manager = make_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    blocks = [pool.blocks[block_id] for block_id in block_ids]
    pool.unpin_blocks(blocks, on_reuse=lambda block: None)

    # The store event completes: the hold is dropped, nothing is freed twice.
    manager._finish_gpu_store_blocks(block_ids)

    assert manager._store_held_gpu_blocks == set()
    # No hold survives: every free block is advertised again.
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks

    # The released blocks go to the back of the free queue, so they are not
    # necessarily the next two handed out; drain until they appear.
    handed: set[int] = set()
    for _ in range(pool.get_num_free_blocks()):
        handed |= {block.block_id for block in pool.get_new_blocks(1)}
    assert set(block_ids) <= handed


def test_a_store_block_that_never_took_a_hold_is_freed():
    """A store block whose hold was never registered still loses its pin.

    The completion path owns the release for blocks the manager does not hold
    -- a store abandoned before `_hold_store_blocks` ran, or one whose hold a
    reset dropped. Without that release the transfer pin leaks and the block
    never returns to the pool.
    """
    pool = make_pool()
    manager = make_scheduler(pool)
    block = pool.get_new_blocks(1)[0]  # the transfer pin, held by nobody
    assert block.block_id not in manager._store_held_gpu_blocks

    manager._finish_gpu_store_blocks([block.block_id])

    assert block.ref_cnt == 0
    assert block.block_id in free_ids(pool)


class _FailedEvent:
    """Stands in for the event a failed copy leaves unrecorded."""

    def record(self, stream: object) -> None:
        raise AssertionError("a failed copy must not record its event")

    def query(self) -> bool:
        return True


def test_a_failure_through_the_backends_own_queues_is_reported(monkeypatch):
    """`init()` must wire the copy loop to the reporting the worker reads.

    Both copy kinds go through the backend's own queues and its own thread, so
    a loop started with a private failure object -- one no caller ever drains
    -- cannot pass: the GPU block ids and the store event index must come back
    out of the public accessors, and shutdown must stop the thread.
    """

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb, "build_params", lambda *args, **kwargs: object())
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    backend.init({}, {}, "cpu", None, None)
    events: list = []
    backend.launch_copy(
        [1, 2], [11, 12], is_store=False, event_idx=0, events_list=events
    )
    backend.launch_copy(
        [1, 2], [21, 22], is_store=True, event_idx=7, events_list=events
    )

    deadline = time.monotonic() + 10.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    # Both items still complete, so no waiter blocks on a copy that failed.
    assert {event_idx for event_idx, _ in events} == {0, 7}
    assert backend.take_load_failures() == {11, 12}
    assert backend.take_store_failures() == {7}

    backend.shutdown()
    assert backend._thread is not None
    assert not backend._thread.is_alive()


def test_a_failed_copy_reports_the_block_and_drops_the_hold(monkeypatch):
    """A raising copy reports its blocks and releases the hold it took."""

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, backend._failures
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A load (is_store=False) whose destination GPU blocks are 11 and 12.
    load_queue.put(([1, 2], [11, 12], None, False, 0, events, None))
    # A sentinel per queue: whichever one the loop takes first, the other ends
    # the loop, so the join below really joins instead of timing out.
    load_queue.put(None)
    store_queue.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()
    # The item completed, so no waiter blocks forever.
    assert events and events[0][0] == 0

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    connector.worker_handler = worker

    assert connector.get_block_ids_with_load_errors() == {11, 12}
    # Drained: a block id is reported once, not on every step.
    assert connector.get_block_ids_with_load_errors() == set()

    # A failed store still completes its transfer, so the hold it took on the
    # GPU blocks is dropped and they are allocatable again.
    pool = make_pool()
    manager = make_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    blocks = [pool.blocks[block_id] for block_id in block_ids]
    pool.unpin_blocks(blocks, on_reuse=lambda block: None)
    manager._finish_gpu_store_blocks(block_ids)
    assert manager._store_held_gpu_blocks == set()
    got = pool.get_new_blocks(2)
    handed = {block.block_id for block in got}
    for _ in range(pool.get_num_free_blocks()):
        handed |= {block.block_id for block in pool.get_new_blocks(1)}
    assert set(block_ids) <= handed


def make_reset_scheduler(pool: BlockPool) -> SimpleCPUOffloadScheduler:
    """A scheduler manager with the state `reset()` walks over left empty."""
    manager = make_scheduler(pool)
    manager._pending_cpu_hits = {}
    manager._pending_local_hits = {}
    manager._store_event_to_blocks = {}
    manager._pending_finished_stores = {}
    manager._in_flight_store_gpu_blocks = set()
    manager._reqs_to_load = {}
    manager._reqs_to_store = {}
    manager._store_event_to_reqs = {}
    manager._store_event_pending_counts = {}
    manager._abandoned_store_event_to_blocks = {}
    manager._abandoned_reqs_to_load = {}
    manager.boundary_store_stats = BoundaryStoreStats()
    manager._boundary_stats_snapshot = BoundaryStoreStats()
    return manager


def test_reset_keeps_the_hold_of_an_abandoned_store():
    """A store abandoned by reset() still owns its hold, so the DMA that
    reports in later drops the hold instead of freeing the blocks again."""
    pool = make_pool()
    manager = make_reset_scheduler(pool)
    block_ids = queued_store(pool, 2)
    manager._hold_store_blocks(block_ids)
    pool.unpin_blocks(
        [pool.blocks[block_id] for block_id in block_ids],
        on_reuse=lambda block: None,
    )
    manager._store_event_to_blocks[0] = TransferMeta(
        gpu_block_ids=block_ids, cpu_block_ids=[]
    )
    manager._store_event_pending_counts = {0: 1}

    assert manager.reset() is False  # the copy may still be reading them
    # The abandoned store still owns its holds: the blocks are queued but not
    # advertised free.
    assert pool.get_num_free_blocks() == (
        pool.free_block_queue.num_free_blocks - len(block_ids)
    )

    # The abandoned store reports completion: one release, no second free.
    manager._finish_gpu_store_blocks(block_ids)

    assert [pool.blocks[block_id].ref_cnt for block_id in block_ids] == [0, 0]
    assert manager._store_held_gpu_blocks == set()
    assert pool.get_num_free_blocks() == pool.free_block_queue.num_free_blocks


def test_a_failure_after_a_poll_is_still_reported():
    """Taking the failures must not orphan the set the copy loop writes to.

    The loop holds a reference to the set captured at `init()`; if
    `take_load_failures` rebinds the attribute instead of clearing it in
    place, every later failure lands in a set nobody reads.
    """
    backend = cb.DmaCopyBackend()
    loop_set = backend._failures.loads  # what the background loop holds

    loop_set.update({11, 12})
    assert backend.take_load_failures() == {11, 12}

    loop_set.update({13})  # the loop keeps writing to its own reference

    assert backend.take_load_failures() == {13}


def test_the_shutdown_sentinel_ends_the_copy_loop(monkeypatch):
    """A None sentinel must stop the loop, not spin on it.

    `while item is None:` treated the sentinel as "nothing dequeued yet", so
    the loop never exited and every shutdown waited out its join timeout. The
    thread's own exception is captured so a crash cannot pass this test.
    """
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, cb.CopyFailures()
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # `shutdown()` sends one sentinel per queue; draining must not pop the
    # second one and try to unpack it.
    load_queue.put(None)
    store_queue.put(None)
    thread.join(timeout=2.0)

    assert not caught, caught
    assert not thread.is_alive()


def test_the_shutdown_handles_a_sentinel_on_both_queues(monkeypatch):
    """Both queues get a sentinel; the drain path must not unpack the second."""
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, cb.CopyFailures()
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    load_queue.put(None)  # load sentinel lands first, then the store one
    store_queue.put(None)
    thread.join(timeout=2.0)

    assert not caught, caught
    assert not thread.is_alive()


def test_a_failed_store_is_reported_not_completed(monkeypatch):
    """A store copy that raises must not read as a landed store.

    The copy thread used to record load failures only, so a failed store
    completed its event anyway and the manager cached CPU blocks that never
    received the data. The event index must reach the worker, so the manager
    can drop the transfer instead of hashing it.
    """

    def boom(src_blocks, dst_blocks, params):
        raise RuntimeError("dma failed")

    monkeypatch.setattr(cb, "copy_blocks", boom)
    monkeypatch.setattr(cb.current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(cb.torch, "Event", _FailedEvent)

    backend = cb.DmaCopyBackend()
    load_queue: queue.SimpleQueue = queue.SimpleQueue()
    store_queue: queue.SimpleQueue = queue.SimpleQueue()
    events: list = []
    caught: list[BaseException] = []

    def run() -> None:
        try:
            cb.DmaCopyBackend._copy_loop(
                load_queue, store_queue, "cpu", None, None, backend._failures
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            caught.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    # A store (is_store=True) of GPU blocks 1, 2 into CPU blocks 21, 22.
    store_queue.put(([1, 2], [21, 22], None, True, 7, events, None))
    store_queue.put(None)
    thread.join(timeout=10.0)

    assert not caught, caught
    assert not thread.is_alive()

    # The item still completes: no waiter blocks on a store that will never
    # land, and the failure is recorded against the event, not the CPU blocks.
    assert events and events[0][0] == 7
    assert backend._failures.loads == set()

    worker = SimpleCPUOffloadWorker.__new__(SimpleCPUOffloadWorker)
    worker._backend = backend
    worker._store_events = events
    worker._store_hwm = -1
    worker._pending_store_event_indices = {7}
    worker._completed_store_events = {}
    worker._failed_store_events = {}

    meta = worker.build_connector_worker_meta()

    assert meta is not None
    assert meta.completed_store_events == {}
    assert meta.failed_store_events == {7: 1}
    # Reported once, not on every step.
    assert backend.take_store_failures() == set()


def make_completion_scheduler(gpu_pool: BlockPool, cpu_pool: BlockPool):
    """A scheduler manager with the state a store completion walks over."""
    manager = make_scheduler(gpu_pool)
    manager.cpu_block_pool = cpu_pool
    manager._store_event_to_blocks = {}
    manager._abandoned_store_event_to_blocks = {}
    manager._store_event_pending_counts = {}
    manager._store_event_to_reqs = {}
    manager._in_flight_store_gpu_blocks = set()
    manager._reqs_to_store = {}
    manager._pending_finished_stores = {}
    manager.enable_kv_cache_events = False
    return manager


def test_a_failed_store_leaves_no_cached_blocks():
    """A failed store releases its refs without making the CPU blocks cached."""
    gpu_pool = make_pool(4)
    cpu_pool = make_pool(4)
    manager = make_completion_scheduler(gpu_pool, cpu_pool)

    gpu_ids = queued_store(gpu_pool, 2)
    cpu_ids = [block.block_id for block in cpu_pool.get_new_blocks(2)]
    manager._store_event_to_blocks[3] = TransferMeta(
        gpu_block_ids=gpu_ids, cpu_block_ids=cpu_ids
    )
    manager._hold_store_blocks(gpu_ids)

    meta = SimpleCPUOffloadWorkerMetadata(
        completed_store_events={}, failed_store_events={3: 1}
    )  # noqa: E501
    manager.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=meta))

    # Nothing was hashed, so no restore can find a block that never arrived.
    assert all(block.block_hash is None for block in cpu_pool.blocks)
    assert not cpu_pool.cached_block_hashes_by_block
    # The CPU blocks are back in the pool and the GPU holds are dropped, so
    # neither tier treats the failed transfer as pending or as cached.
    assert set(cpu_ids) <= set(free_ids(cpu_pool))
    assert cpu_pool.get_num_free_blocks() == 3  # every block but the null one
    assert manager._store_held_gpu_blocks == set()
    assert not manager.has_pending_stores()
