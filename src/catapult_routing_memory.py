"""Routed-query memory backed by Catapult's LSH bucket system.

Drop-in alternative to :class:`src.peer.LinearRoutedQueryMemory`. Instead of
comparing a new query against every remembered routed query, the query is
hashed into one of ``2**num_hash`` buckets by Catapult's ``EngineStarter`` and
only the routed queries cached in that bucket are compared exactly. Buckets
store global query indices (the same handle ``RoutedQuery`` keeps), and each
bucket evicts its least recently used entry once ``bucket_capacity`` is full.

``max_entries`` bounds the set of remembered routed queries exactly like
``max_routed_queries`` does for the linear memory, so both memories retain the
same queries and differ only in how candidates are found. Bucket entries whose
routed query has already left that window are skipped without a comparison.

Requires the ``catapultpy`` bindings (``maturin develop`` in
``catapult/bindings``); the import is deferred so the default linear memory
does not need them.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import numpy as np

from src.peer import Referral, RoutedQuery, VectorComparisonCounts


class CatapultBucketRoutedQueryMemory:
    __slots__ = ("_starter", "_resolve_query_embedding", "_entries", "max_entries")

    def __init__(
        self,
        *,
        dim: int,
        resolve_query_embedding: Callable[[int], np.ndarray],
        num_hash: int = 8,
        bucket_capacity: int = 40,
        max_entries: int = 1000,
        seed: int = 42,
    ) -> None:
        from catapultpy import EngineStarter

        # starting_node is meaningless for routing memory; it is never read.
        self._starter = EngineStarter(num_hash, bucket_capacity, dim, 0, seed=seed)
        self._resolve_query_embedding = resolve_query_embedding
        self._entries: OrderedDict[int, RoutedQuery] = OrderedDict()
        self.max_entries = max_entries

    @property
    def entries(self) -> list[RoutedQuery]:
        """Remembered routed queries, oldest first."""
        return list(self._entries.values())

    def _signature(self, embedding: np.ndarray) -> tuple[int, list[int]]:
        points = self._starter.select_starting_points(
            np.asarray(embedding, dtype=np.float32).tolist()
        )
        return points.signature, points.catapults

    def referrals(
        self,
        query_embedding: np.ndarray,
        *,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]:
        _, candidate_indices = self._signature(query_embedding)
        referrals: list[Referral] = []
        for query_index in candidate_indices:
            routed_query = self._entries.get(query_index)
            if routed_query is None:
                continue
            if comparison_counts is not None:
                comparison_counts.routed_query_memory_comparisons += 1
            stored_embedding = resolve_query_embedding(query_index)
            similarity = float(np.dot(stored_embedding, query_embedding))
            if similarity < similarity_threshold:
                continue
            referrals.append(
                Referral(
                    peer_id=routed_query.original_peer_id,
                    closest_doc_id=routed_query.clicked_doc_id,
                    similarity=similarity,
                    source="routed_query",
                )
            )
        return referrals

    def record(self, routed_query: RoutedQuery) -> None:
        signature, _ = self._signature(
            self._resolve_query_embedding(routed_query.query_index)
        )
        self._starter.new_catapult(signature, routed_query.query_index)
        self._entries[routed_query.query_index] = routed_query
        self._entries.move_to_end(routed_query.query_index)
        if self.max_entries > 0 and len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
