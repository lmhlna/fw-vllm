# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side interface of a KV store.

A store answers which keys it holds and keeps the keys it will serve from
being evicted. Which keys a request can use is decided by core's prefix-cache
rules (`find_prefix_cache_hit`), never by the store.
"""

import enum
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from vllm.v1.core.kv_cache_utils import BlockHash


@dataclass(frozen=True, slots=True)
class KVKey:
    """The KV of one block of a KV cache group, up to a prefix boundary.

    The block of group `group_id` that starts at token `start` holds this KV
    for tokens `[start, end)`: `end` is the block's end, or a hash boundary
    inside the block for a sub-block hit. `block_hash` is the request's
    chained hash of the prefix ending at `end`, so equal keys hold equal KV.
    A load may read a key that ends past the hit; the tokens after the hit
    are computed again.
    """

    group_id: int
    start: int
    end: int
    block_hash: BlockHash


class LookupResult(enum.Enum):
    HIT = enum.auto()
    MISS = enum.auto()
    PENDING = enum.auto()
    """Not known yet."""


class KVStoreConnector(ABC):
    """Scheduler side of a KV store.

    Core calls these methods on the engine thread; they must return promptly.
    `block_hashes` are the request's chained hashes, one per `hash_block_size`
    tokens: a store that keeps a key's KV in several objects names them by
    these.
    """

    @abstractmethod
    def lookup(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[LookupResult]:
        """Whether the store holds each of `keys`.

        Nonblocking: a key whose answer is not known yet is PENDING, and core
        asks again with the same keys.
        """

    def prefetch(  # noqa: B027
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> None:
        """Start finding `keys` for a request that has just arrived, so the
        answer can be ready when the request is first scheduled."""

    @abstractmethod
    def prepare_load(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[bool] | None:
        """Keep `keys` from being evicted until their load completes.

        Returns whether each key is kept, or None while the store is still
        securing them. A key not kept is gone, and core plans without it.
        """

    def release(self, request_id: str) -> None:  # noqa: B027
        """Drop what the store keeps for the request's lookups: its load is
        planned, or it finished or was preempted."""
