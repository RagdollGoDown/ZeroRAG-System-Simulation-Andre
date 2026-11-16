"""Start-key cache keyed only by the queried peer.

Implements :class:`src.peer.StartKeyCache` for the peer that originates
queries, like :class:`src.catapult_start_key_cache.CatapultStartKeyCache` but
without its LSH bucket step: the lookup goes straight from the queried peer to
its starting points. When a search is over, the query's final results (the
closest ``record_k`` docs over every peer's local search) are stored as
``(B, doc_id)`` pairs under B, the peer that returned the doc. A later query to
B, whatever the query, is sent the docs most recently recorded under B as
starting points for B's search. :class:`NearestPerPeerStartKeyCache` instead
sends the docs stored under B that are closest to the query.

Each peer's store evicts its least recently recorded doc once ``capacity`` is
full, and recording a doc again refreshes it. The cache performs no vector
comparisons and hashes nothing; every start key it returns costs the queried
peer one distance computation, which that peer's search counts, so at most
``max_keys`` of the most recently recorded keys are sent.
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import islice
from typing import Callable, Sequence

import numpy as np

from src.peer import VectorComparisonCounts


class PerPeerStartKeyCache:
    __slots__ = ("_docs_by_peer", "_record_k", "_max_keys", "_capacity")

    def __init__(
        self,
        *,
        record_k: int,
        max_keys: int | None = None,
        capacity: int = 100,
    ) -> None:
        """``max_keys=None`` sends up to ``record_k`` keys; ``capacity`` is per peer."""
        if record_k < 1:
            raise ValueError("record_k must be >= 1")
        if max_keys is not None and max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        # Per peer, doc ids oldest first; the values are unused.
        self._docs_by_peer: dict[int, OrderedDict[str, None]] = {}
        self._record_k = record_k
        self._max_keys = record_k if max_keys is None else max_keys
        self._capacity = capacity

    @property
    def entries(self) -> list[tuple[int, str]]:
        """Cached ``(peer_id, doc_id)`` pairs, peer by peer, oldest first."""
        return [
            (peer_id, doc_id)
            for peer_id, docs in self._docs_by_peer.items()
            for doc_id in docs
        ]

    def start_keys(
        self,
        query_embedding: np.ndarray,
        peer_id: int,
        *,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[str] | None:
        docs = self._docs_by_peer.get(peer_id)
        if not docs:
            return None
        # Newest first, so the cap keeps the latest query's closest docs.
        return list(islice(reversed(docs), self._max_keys))

    def record(
        self, query_embedding: np.ndarray, results: Sequence[tuple[int, str]]
    ) -> None:
        """Store the first ``record_k`` of ``results``, ``(peer_id, doc_id)`` closest first."""
        # Insert the closest doc last so it is the last of them to be evicted.
        for peer_id, doc_id in reversed(results[: self._record_k]):
            docs = self._docs_by_peer.setdefault(peer_id, OrderedDict())
            if doc_id in docs:
                docs.move_to_end(doc_id)
                continue
            docs[doc_id] = None
            if len(docs) > self._capacity:
                docs.popitem(last=False)


class NearestPerPeerStartKeyCache(PerPeerStartKeyCache):
    """:class:`PerPeerStartKeyCache` that sends the peer's stored docs closest to the query.

    Stores and evicts exactly like its parent, but instead of the most recent
    docs, a lookup scores every doc stored under the queried peer against the
    query (dot product) and sends the ``max_keys`` best. Each scored doc costs
    one comparison, charged to ``start_key_cache_comparisons``. When the peer
    holds no more than ``max_keys`` docs they are all sent unscored, at no cost.
    """

    __slots__ = ("_doc_index_of", "_doc_embeddings")

    def __init__(
        self,
        *,
        doc_index_of: Callable[[str], int],
        doc_embeddings: np.ndarray,
        record_k: int,
        max_keys: int | None = None,
        capacity: int = 100,
    ) -> None:
        """``doc_embeddings`` is the shared doc table; ``doc_index_of`` maps an id to its row."""
        super().__init__(record_k=record_k, max_keys=max_keys, capacity=capacity)
        self._doc_index_of = doc_index_of
        self._doc_embeddings = doc_embeddings

    def start_keys(
        self,
        query_embedding: np.ndarray,
        peer_id: int,
        *,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[str] | None:
        docs = self._docs_by_peer.get(peer_id)
        if not docs:
            return None
        # Newest first, so equal scores favour the more recent doc.
        doc_ids = list(reversed(docs))
        if len(doc_ids) <= self._max_keys:
            return doc_ids
        rows = [self._doc_index_of(doc_id) for doc_id in doc_ids]
        vectors = np.asarray(self._doc_embeddings[rows], dtype=np.float32)
        scores = vectors @ np.asarray(query_embedding, dtype=np.float32)
        if comparison_counts is not None:
            comparison_counts.start_key_cache_comparisons += len(doc_ids)
        best = np.argsort(-scores, kind="stable")[: self._max_keys]
        return [doc_ids[i] for i in best]
