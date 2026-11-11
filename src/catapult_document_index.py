"""Owned-document index backed by Catapult's Vamana graph.

Drop-in alternative to :class:`src.peer.DocumentCatalog`. A peer's owned
documents live in a ``catapultpy.VamanaIndex`` (DiskANN's Vamana graph) and a
lookup is a beam search that compares the query against only the documents it
visits, instead of against every owned document.

Peers holding fewer than ``graph_min_size`` documents use an exact scan
(``DocumentCatalog``), since a graph search would not save comparisons there.
When a peer reaches ``graph_min_size`` documents they are shuffled and loaded
into the graph in one ``build``; the peer keeps the graph from then on, even
if it shrinks again. Removals are lazy, as in FreshDiskANN: the graph is
consolidated once pending deletions exceed ``consolidate_fraction`` of the
documents it holds.

With ``catapults_enabled`` every search also caches its best result as a
catapult starting point in an LSH bucket, so later similar queries start their
search near it. That changes the index during searches, which is lost in
``epoch_parallel`` workers; ``SimulationConfig`` rejects that combination.

``best_referral`` and ``top_k`` take optional ``start_keys``: doc ids a caller
suggests as extra starting points, used like catapults. Ids the peer does not
hold are skipped, and the exact scan ignores them.

With catapults, each graph search also hashes the query once into its LSH
bucket (``num_hash`` dot products), counted in
``document_index_hash_dot_products``. Without catapults Catapult still
computes that hash but never uses it, so nothing is counted.

Lookups add their comparisons to the caller's ``VectorComparisonCounts``.
Comparisons spent changing the graph (``graph.update_stats``) are kept on the
index instead: ``build_comparisons`` for building it from the exact-scan
catalog, ``update_comparisons`` for later upserts and consolidations (removals
are mostly lazy and cost little until consolidated). ``maintenance_comparisons`` is
their sum; the network reads its change around a doc store to charge the query
that caused it, and sums it over peers for the run.

The graph uses squared L2 distance; similarities are reported as ``1 - d / 2``,
which equals the dot product used by ``DocumentCatalog`` for unit vectors.

Requires the ``catapultpy`` bindings (``maturin develop`` in
``catapult/bindings``); the import is deferred so the default catalog does not
need them.
"""

from __future__ import annotations

import numpy as np

from src.peer import DocumentCatalog, Referral, VectorComparisonCounts


class CatapultGraphDocumentIndex:
    __slots__ = (
        "_catalog",
        "_graph",
        "_rng",
        "build_comparisons",
        "update_comparisons",
        "consolidations",
        "bucket_traffic",
        "catapults_enabled",
        "graph_min_size",
        "consolidate_fraction",
        "num_hash",
        "search_beam_width",
        "seed",
    )

    def __init__(
        self,
        *,
        catapults_enabled: bool = False,
        graph_min_size: int = 64,
        consolidate_fraction: float = 0.2,
        search_beam_width: int = 32,
        num_hash: int = 8,
        seed: int = 42,
        bucket_traffic=None,
    ) -> None:
        self._catalog = DocumentCatalog()
        self._graph = None
        self._rng = np.random.default_rng(seed)
        self.build_comparisons = 0
        self.update_comparisons = 0
        self.consolidations = 0
        # Optional src.bucket_usage.BucketTraffic for this peer's catapult buckets.
        self.bucket_traffic = bucket_traffic
        self.catapults_enabled = catapults_enabled
        self.graph_min_size = graph_min_size
        self.consolidate_fraction = consolidate_fraction
        self.search_beam_width = search_beam_width
        self.num_hash = num_hash
        self.seed = seed

    @property
    def size(self) -> int:
        if self._graph is None:
            return self._catalog.size
        return len(self._graph)

    @property
    def maintenance_comparisons(self) -> int:
        """Comparisons spent building and updating the graph so far (not lookups)."""
        return self.build_comparisons + self.update_comparisons

    def _update_dists(self) -> int:
        return self._graph.update_stats.dists_computed

    @property
    def graph(self):
        """The ``catapultpy.VamanaIndex``, or ``None`` while the peer is small."""
        return self._graph

    def upsert(self, doc_id: str, embedding: np.ndarray) -> None:
        vector = np.asarray(embedding, dtype=np.float32)
        if self._graph is not None:
            before = self._update_dists()
            self._graph.upsert(doc_id, vector)
            self._maybe_consolidate()
            self.update_comparisons += self._update_dists() - before
            return
        self._catalog.upsert(doc_id, vector)
        if self._catalog.size >= self.graph_min_size:
            self._build_graph()

    def remove(self, doc_id: str) -> None:
        if self._graph is None:
            self._catalog.remove(doc_id)
            return
        before = self._update_dists()
        if self._graph.remove(doc_id):
            self._maybe_consolidate()
        # Measured around the whole call: most removals are lazy and free, but
        # not all of them (e.g. when the removed node must be replaced).
        self.update_comparisons += self._update_dists() - before

    def clear(self) -> None:
        self._catalog.clear()
        self._graph = None

    def best_referral(
        self,
        *,
        peer_id: int,
        query_embedding: np.ndarray,
        source: str,
        comparison_counts: VectorComparisonCounts | None = None,
        start_keys: list[str] | None = None,
    ) -> Referral | None:
        if self._graph is None:
            return self._catalog.best_referral(
                peer_id=peer_id,
                query_embedding=query_embedding,
                source=source,
                comparison_counts=comparison_counts,
            )

        result = self._graph.search(
            np.asarray(query_embedding, dtype=np.float32),
            k=1,
            beam_width=self.search_beam_width,
            start_keys=start_keys,
        )
        self._count_bucket_traffic(query_embedding)
        if comparison_counts is not None:
            comparison_counts.neighbor_doc_vector_comparisons += result.dists_computed
            self._count_search_hash(comparison_counts)
        if not result.keys:
            return None
        return Referral(
            peer_id=peer_id,
            closest_doc_id=result.keys[0],
            similarity=1.0 - float(result.distances[0]) / 2.0,
            source=source,
        )

    def top_k(
        self,
        query_embedding: np.ndarray,
        *,
        k: int,
        start_keys: list[str] | None = None,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[tuple[str, float]]:
        if self._graph is None:
            return self._catalog.top_k(
                query_embedding, k=k, comparison_counts=comparison_counts
            )

        result = self._graph.search(
            np.asarray(query_embedding, dtype=np.float32),
            k=k,
            beam_width=max(self.search_beam_width, k),
            start_keys=start_keys,
        )
        self._count_bucket_traffic(query_embedding)
        if comparison_counts is not None:
            comparison_counts.local_doc_vector_comparisons += result.dists_computed
            comparison_counts.local_graph_searches += 1
            if result.used_catapults:
                comparison_counts.local_graph_searches_used_catapults += 1
            self._count_search_hash(comparison_counts)
        return [
            (doc_id, 1.0 - float(distance) / 2.0)
            for doc_id, distance in zip(result.keys, result.distances)
        ]

    def _count_bucket_traffic(self, query: np.ndarray) -> None:
        """A catapult search reads its bucket and caches its best result there."""
        if self.bucket_traffic is None or not self.catapults_enabled:
            return
        # Measurement only: hashes the query again, not counted as cost.
        signature = self._graph.bucket_of(np.asarray(query, dtype=np.float32))
        self.bucket_traffic.lookup(signature)
        self.bucket_traffic.insert(signature)

    def bucket_sizes(self) -> list[int]:
        """Catapults cached in each bucket; empty without a graph or catapults."""
        if self._graph is None:
            return []
        return list(self._graph.catapult_bucket_sizes())

    def _count_search_hash(self, comparison_counts: VectorComparisonCounts) -> None:
        if self.catapults_enabled:
            comparison_counts.document_index_hash_dot_products += self.num_hash

    def _build_graph(self) -> None:
        from catapultpy import VamanaIndex

        catalog = self._catalog
        order = self._rng.permutation(catalog.size)
        graph = VamanaIndex(
            int(catalog.vectors.shape[1]),
            catapults_enabled=self.catapults_enabled,
            num_hash=self.num_hash,
            seed=self.seed,
        )
        graph.build(
            [catalog.doc_ids[row] for row in order],
            catalog.vectors[order],
        )
        self.build_comparisons += graph.update_stats.dists_computed
        self._graph = graph
        catalog.clear()

    def _maybe_consolidate(self) -> None:
        graph = self._graph
        if graph.pending_deletes > self.consolidate_fraction * len(graph):
            graph.consolidate()
            self.consolidations += 1
