"""Routed-query memory backed by Catapult's LSH bucket system.

Drop-in alternative to :class:`src.peer.LinearRoutedQueryMemory`. Instead of
comparing a new query against every remembered routed query, the query is
hashed into one of ``2**num_hash`` buckets by Catapult's ``PairEngineStarter``
and only the routed queries cached in that bucket are compared exactly.

All memory state lives in the Rust buckets as ``(query_index,
original_peer_id)`` pairs; each bucket evicts its least recently used pair
once ``bucket_capacity`` is full, so a peer remembers at most
``2**num_hash * bucket_capacity`` routed queries and ``max_routed_queries``
does not apply. Query embeddings are read from the shared dataset table, both
to hash a recorded query and to score candidates.

Each candidate scored counts one routed-query-memory comparison. The hash is
counted apart, in ``routed_query_memory_hash_dot_products``, on every lookup:
peers are not assumed to share hyperplanes, so a querier's signature is no use
to another peer and each peer the query reaches hashes it itself. ``record``
re-hashes the query today but charges nothing, since the peer records a query
right after looking it up and can reuse that lookup's hash. Routing only uses
a referral's peer and similarity, so ``closest_doc_id`` is left empty.

Requires the ``catapultpy`` bindings (``maturin develop`` in
``catapult/bindings``); the import is deferred so the default linear memory
does not need them.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.peer import Referral, RoutedQuery, VectorComparisonCounts


class CatapultBucketRoutedQueryMemory:
    __slots__ = (
        "_starter",
        "_resolve_query_embedding",
        "_num_hash",
        "_bucket_capacity",
        "bucket_traffic",
        "inserts",
    )

    def __init__(
        self,
        *,
        dim: int,
        resolve_query_embedding: Callable[[int], np.ndarray],
        num_hash: int = 8,
        bucket_capacity: int = 40,
        seed: int = 42,
        bucket_traffic=None,
    ) -> None:
        from catapultpy import PairEngineStarter

        self._starter = PairEngineStarter(num_hash, bucket_capacity, dim, seed=seed)
        self._resolve_query_embedding = resolve_query_embedding
        self._num_hash = num_hash
        self._bucket_capacity = bucket_capacity
        # Optional src.bucket_usage.BucketTraffic: lookups/insertions per bucket.
        self.bucket_traffic = bucket_traffic
        # Routed queries recorded; inserts - entry_count were evicted, or were
        # repeats of a pair already cached (an LRU bucket keeps one copy).
        self.inserts = 0

    @property
    def capacity(self) -> int:
        """Most routed queries this memory can hold: every bucket full."""
        return (2**self._num_hash) * self._bucket_capacity

    @property
    def entry_count(self) -> int:
        return len(self._starter.entries())

    def bucket_sizes(self) -> list[int]:
        """Routed queries currently cached in each bucket."""
        return [
            len(self._starter.catapults_in_bucket(signature))
            for signature in range(self._starter.num_buckets)
        ]

    @property
    def entries(self) -> list[RoutedQuery]:
        """Remembered routed queries, rebuilt from the bucket pairs."""
        return [
            RoutedQuery(
                query_index=query_index,
                original_peer_id=original_peer_id,
                forwarded_to_peer_id=None,
                clicked_doc_id="",
            )
            for query_index, original_peer_id in self._starter.entries()
        ]

    def _select(self, embedding: np.ndarray):
        return self._starter.select_starting_points(
            np.asarray(embedding, dtype=np.float32).tolist()
        )

    def referrals(
        self,
        query_embedding: np.ndarray,
        *,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]:
        referrals: list[Referral] = []
        if comparison_counts is not None:
            comparison_counts.routed_query_memory_hash_dot_products += self._num_hash
        selection = self._select(query_embedding)
        if self.bucket_traffic is not None:
            self.bucket_traffic.lookup(selection.signature)
        for query_index, original_peer_id in selection.catapults:
            if comparison_counts is not None:
                comparison_counts.routed_query_memory_comparisons += 1
            stored_embedding = resolve_query_embedding(query_index)
            similarity = float(np.dot(stored_embedding, query_embedding))
            if similarity < similarity_threshold:
                continue
            referrals.append(
                Referral(
                    peer_id=original_peer_id,
                    closest_doc_id="",
                    similarity=similarity,
                    source="routed_query",
                )
            )
        return referrals

    def record(self, routed_query: RoutedQuery) -> None:
        signature = self._select(
            self._resolve_query_embedding(routed_query.query_index)
        ).signature
        if self.bucket_traffic is not None:
            self.bucket_traffic.insert(signature)
        self.inserts += 1
        self._starter.new_catapult(
            signature, routed_query.query_index, routed_query.original_peer_id
        )
