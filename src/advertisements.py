"""Capped advertisements: the document embeddings a peer shows its neighbors.

In ZeroRAG (paper Sec. 3.2-3.3) a peer advertises a compact summary of its
documents, limited to ``a`` document embeddings, and neighbors score a query
against those advertisements to decide where to route. Without an
``AdvertisementSet`` the simulator scores a neighbor against every document it
owns, which equals the paper only while peers hold about ``a`` documents.

The ``a`` advertised documents are k-medoids of the peer's documents: spherical
k-means with ``a`` clusters (k-means++ seeding), then the owned document closest
to each centroid (each document used once). They cover every topic the peer holds, unlike a
random sample. A peer with at most ``a`` documents advertises all of them.

When they are computed:

* eagerly once the network has seeded every peer's documents
  (``ZeroRAGNetwork.seed_peer_docs``);
* lazily, the next time a neighbor scores this peer, if the peer's documents
  changed (stored search results, churn replacements, ownership injections)
  more than ``refresh_fraction`` of its document count since the last build.

Computing them is peer-local, like building a graph, so its cost is kept in
``build_comparisons`` (seeding + k-means iterations x documents x ``a`` + the
medoid pick) and reported per run, not per query. Scoring a neighbor costs one
comparison per advertised document, counted in
``neighbor_doc_vector_comparisons``.

In ``epoch_parallel`` runs a lazy rebuild inside a forked worker is lost with
the worker, so it is recomputed (and counted) again later; the advertised set
itself is deterministic, so routing is unaffected.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src.peer import Referral, VectorComparisonCounts


class AdvertisementSet:
    __slots__ = (
        "size",
        "refresh_fraction",
        "kmeans_iters",
        "_rng",
        "doc_ids",
        "vectors",
        "_changes",
        "builds",
        "build_comparisons",
    )

    def __init__(
        self,
        *,
        size: int,
        refresh_fraction: float = 0.1,
        kmeans_iters: int = 20,
        seed: int = 42,
        peer_id: int = 0,
    ) -> None:
        if size < 1:
            raise ValueError("advertisement size must be >= 1")
        if refresh_fraction < 0:
            raise ValueError("refresh_fraction must be >= 0")
        if kmeans_iters < 1:
            raise ValueError("kmeans_iters must be >= 1")
        self.size = size
        self.refresh_fraction = refresh_fraction
        self.kmeans_iters = kmeans_iters
        self._rng = np.random.default_rng([seed, peer_id])
        self.doc_ids: list[str] = []
        self.vectors: np.ndarray | None = None  # None until the first build
        self._changes = 0
        self.builds = 0
        self.build_comparisons = 0

    @property
    def is_built(self) -> bool:
        return self.vectors is not None

    def note_change(self, count: int = 1) -> None:
        """Record that the peer's documents changed (added, replaced or removed)."""
        self._changes += count

    def invalidate(self) -> None:
        """Force a rebuild at the next lookup (e.g. all documents were cleared)."""
        self.doc_ids = []
        self.vectors = None
        self._changes = 0

    def needs_refresh(self, owned_doc_count: int) -> bool:
        if self.vectors is None:
            return True
        if self._changes == 0:
            return False
        return self._changes > self.refresh_fraction * owned_doc_count

    def refresh_if_stale(self, owned_docs: Mapping[str, np.ndarray]) -> None:
        if self.needs_refresh(len(owned_docs)):
            self.rebuild(owned_docs)

    def rebuild(self, owned_docs: Mapping[str, np.ndarray]) -> None:
        doc_ids = [doc_id for doc_id, vector in owned_docs.items() if vector.size]
        self._changes = 0
        self.builds += 1
        if not doc_ids:
            self.doc_ids = []
            self.vectors = np.zeros((0, 0), dtype=np.float32)
            return
        matrix = np.stack([owned_docs[doc_id] for doc_id in doc_ids]).astype(np.float32, copy=False)
        if len(doc_ids) <= self.size:
            self.doc_ids = doc_ids
            self.vectors = np.ascontiguousarray(matrix)
            return
        rows = self._k_medoids(matrix)
        self.doc_ids = [doc_ids[row] for row in rows]
        self.vectors = np.ascontiguousarray(matrix[rows])

    def _kmeans_plus_plus(self, matrix: np.ndarray) -> np.ndarray:
        """k-means++ seeding on cosine distance, so starting centroids spread over topics.

        Random seeding can put two centroids in one topic, after which k-means
        merges topics and leaves one unadvertised.
        """
        n, k = matrix.shape[0], self.size
        chosen = [int(self._rng.integers(n))]
        best_similarity = matrix @ matrix[chosen[0]]
        self.build_comparisons += n
        for _ in range(1, k):
            weights = np.square(np.clip(1.0 - best_similarity, 0.0, None))
            weights[chosen] = 0.0
            total = weights.sum()
            if total <= 0:  # every doc duplicates a chosen one; pick any unused doc
                unused = np.setdiff1d(np.arange(n), chosen)
                pick = int(self._rng.choice(unused))
            else:
                pick = int(self._rng.choice(n, p=weights / total))
            chosen.append(pick)
            best_similarity = np.maximum(best_similarity, matrix @ matrix[pick])
            self.build_comparisons += n
        return matrix[chosen].copy()

    def _k_medoids(self, matrix: np.ndarray) -> list[int]:
        n, k = matrix.shape[0], self.size
        centroids = self._kmeans_plus_plus(matrix)
        for _ in range(self.kmeans_iters):
            assignment = np.argmax(matrix @ centroids.T, axis=1)
            self.build_comparisons += n * k
            sums = np.zeros_like(centroids)
            np.add.at(sums, assignment, matrix)
            counts = np.bincount(assignment, minlength=k)
            filled = counts > 0
            updated = centroids.copy()  # an empty cluster keeps its centroid
            norms = np.linalg.norm(sums[filled], axis=1, keepdims=True)
            updated[filled] = sums[filled] / np.maximum(norms, 1e-12)
            converged = np.allclose(updated, centroids)
            centroids = updated
            if converged:
                break
        similarities = centroids @ matrix.T
        self.build_comparisons += n * k
        used = np.zeros(n, dtype=bool)
        rows: list[int] = []
        for row_scores in similarities:
            scores = np.where(used, -np.inf, row_scores)
            best = int(np.argmax(scores))
            used[best] = True
            rows.append(best)
        return rows

    def best_referral(
        self,
        *,
        owned_docs: Mapping[str, np.ndarray],
        peer_id: int,
        query_embedding: np.ndarray,
        source: str,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> Referral | None:
        self.refresh_if_stale(owned_docs)
        if not self.doc_ids:
            return None
        if comparison_counts is not None:
            comparison_counts.neighbor_doc_vector_comparisons += len(self.doc_ids)
        similarities = self.vectors @ query_embedding
        best = int(np.argmax(similarities))
        return Referral(
            peer_id=peer_id,
            closest_doc_id=self.doc_ids[best],
            similarity=float(similarities[best]),
            source=source,
        )
