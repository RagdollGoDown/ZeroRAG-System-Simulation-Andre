"""Start-key cache backed by Catapult's LSH bucket system.

Implements :class:`src.peer.StartKeyCache` for the peer that originates
queries. When a search is over, the query's final results (the closest
``record_k`` docs over every peer's local search) are stored in that query's
LSH bucket as ``(B, doc_index)`` pairs, B being the peer that returned the doc
and ``doc_index`` the doc's row in the shared doc embedding table. A later
query that hashes to the same bucket sends B the docs paired with B as
starting points for B's search. Only the final results are recorded, so one
query adds at most ``record_k`` pairs to its bucket instead of one response's
worth per peer queried, which would evict the bucket's older queries.

Buckets are keyed by the query, so no doc embeddings are stored. Each bucket
evicts its least recently recorded pair once ``bucket_capacity`` is full, and
recording a pair again refreshes it. Doc ids map to rows through the shared
lookup, so there is no per-peer id table to grow. The cache performs no vector
comparisons of its own; every start key it returns costs the queried peer one
distance computation, which that peer's search counts, so at most ``max_keys``
of the most recently recorded keys are sent. Hashing the query costs
``num_hash`` dot products, charged once per query to
``start_key_cache_hash_dot_products``: lookups and records of one query all
use the same signature.

Requires the ``catapultpy`` bindings (``maturin develop`` in
``catapult/bindings``); the import is deferred so runs without a start-key
cache do not need them.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from src.peer import VectorComparisonCounts


class CatapultStartKeyCache:
    __slots__ = (
        "_starter",
        "_doc_index_of",
        "_doc_id_at",
        "_record_k",
        "_max_keys",
        "_num_hash",
        "bucket_traffic",
    )

    def __init__(
        self,
        *,
        dim: int,
        doc_index_of: Callable[[str], int],
        doc_id_at: Callable[[int], str],
        record_k: int,
        max_keys: int | None = None,
        num_hash: int = 8,
        bucket_capacity: int = 100,
        seed: int = 42,
        bucket_traffic=None,
    ) -> None:
        """``max_keys=None`` sends up to ``record_k`` keys, one query's results."""
        if record_k < 1:
            raise ValueError("record_k must be >= 1")
        if max_keys is not None and max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        from catapultpy import PairEngineStarter

        self._starter = PairEngineStarter(num_hash, bucket_capacity, dim, seed=seed)
        self._doc_index_of = doc_index_of
        self._doc_id_at = doc_id_at
        self._record_k = record_k
        self._max_keys = record_k if max_keys is None else max_keys
        self._num_hash = num_hash
        # Optional src.bucket_usage.BucketTraffic: lookups/insertions per bucket.
        self.bucket_traffic = bucket_traffic

    def bucket_sizes(self) -> list[int]:
        """``(peer, doc)`` pairs currently cached in each bucket."""
        return [
            len(self._starter.catapults_in_bucket(signature))
            for signature in range(self._starter.num_buckets)
        ]

    @property
    def entries(self) -> list[tuple[int, str]]:
        """Cached ``(peer_id, doc_id)`` pairs, bucket by bucket, oldest first."""
        return [
            (peer_id, self._doc_id_at(doc_index))
            for peer_id, doc_index in self._starter.entries()
        ]

    def _select(self, query_embedding: np.ndarray):
        return self._starter.select_starting_points(
            np.asarray(query_embedding, dtype=np.float32).tolist()
        )

    def start_keys(
        self,
        query_embedding: np.ndarray,
        peer_id: int,
        *,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[str] | None:
        if comparison_counts is not None:
            comparison_counts.charge_query_hash(
                "start_key_cache_hash_dot_products", self._num_hash
            )
        # Newest first, so the cap keeps the latest response's closest docs.
        selection = self._select(query_embedding)
        if self.bucket_traffic is not None:
            self.bucket_traffic.lookup(selection.signature)
        keys: list[str] = []
        for key, doc_index in reversed(selection.catapults):
            if key != peer_id:
                continue
            keys.append(self._doc_id_at(doc_index))
            if len(keys) == self._max_keys:
                break
        return keys or None

    def record(
        self, query_embedding: np.ndarray, results: Sequence[tuple[int, str]]
    ) -> None:
        """Store the first ``record_k`` of ``results``, ``(peer_id, doc_id)`` closest first."""
        kept = results[: self._record_k]
        if not kept:
            return
        signature = self._select(query_embedding).signature
        if self.bucket_traffic is not None:
            self.bucket_traffic.insert(signature, count=len(kept))
        # Insert the closest doc last so it is the last of them to be evicted.
        for peer_id, doc_id in reversed(kept):
            self._starter.new_catapult(signature, peer_id, self._doc_index_of(doc_id))
