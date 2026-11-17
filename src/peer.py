from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Collection, Protocol, Sequence

import numpy as np

from src.referral_concentration import note_response_referrals

if TYPE_CHECKING:
    from src.advertisements import AdvertisementSet


class DocumentIndex(Protocol):
    """Per-peer store of owned document vectors that answers nearest-document lookups.

    Implementations (exact scan, proximity graph, ...) must add every vector
    comparison a lookup performs to
    ``comparison_counts.neighbor_doc_vector_comparisons`` for ``best_referral``
    (a neighbor's docs) and ``comparison_counts.local_doc_vector_comparisons``
    for ``top_k`` (the peer searching its own docs).

    ``start_keys`` are doc ids a caller suggests as search starting points.
    Implementations may ignore them, and must skip ids they do not hold.
    """

    size: int
    # Comparisons spent inserting/removing docs so far (0 for an exact scan).
    maintenance_comparisons: int

    def upsert(self, doc_id: str, embedding: np.ndarray) -> None: ...

    def remove(self, doc_id: str) -> None: ...

    def clear(self) -> None: ...

    def best_referral(
        self,
        *,
        peer_id: int,
        query_embedding: np.ndarray,
        source: str,
        comparison_counts: VectorComparisonCounts | None = None,
        start_keys: list[str] | None = None,
    ) -> Referral | None: ...

    def top_k(
        self,
        query_embedding: np.ndarray,
        *,
        k: int,
        start_keys: list[str] | None = None,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[tuple[str, float]]:
        """The ``k`` docs most similar to the query, closest first, as ``(doc_id, similarity)``."""
        ...


@dataclass(slots=True)
class DocumentCatalog:
    """Exact-scan ``DocumentIndex`` over a dense, growable vector matrix."""

    # Inserting into an exact scan compares nothing (see the graph index).
    maintenance_comparisons = 0

    doc_ids: list[str] = field(default_factory=list)
    row_by_doc_id: dict[str, int] = field(default_factory=dict)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    size: int = 0

    def upsert(self, doc_id: str, embedding: np.ndarray) -> None:
        vector = np.asarray(embedding, dtype=np.float32)
        existing_idx = self.row_by_doc_id.get(doc_id)
        if existing_idx is not None:
            self.vectors[existing_idx] = vector
            return

        self._ensure_capacity(vector.shape[0])
        row_idx = self.size
        self.doc_ids.append(doc_id)
        self.row_by_doc_id[doc_id] = row_idx
        self.vectors[row_idx] = vector
        self.size += 1

    def best_referral(
        self,
        *,
        peer_id: int,
        query_embedding: np.ndarray,
        source: str,
        comparison_counts: VectorComparisonCounts | None = None,
        start_keys: list[str] | None = None,
    ) -> Referral | None:
        # An exact scan compares every document, so start_keys are not needed.
        if comparison_counts is not None:
            comparison_counts.neighbor_doc_vector_comparisons += self.size
        if self.size == 0:
            return None
        similarities = self.vectors[: self.size] @ query_embedding
        best_idx = int(np.argmax(similarities))
        return Referral(
            peer_id=peer_id,
            closest_doc_id=self.doc_ids[best_idx],
            similarity=float(similarities[best_idx]),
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
        # An exact scan compares every document, so start_keys are not needed.
        if k <= 0:
            raise ValueError("k must be positive")
        if comparison_counts is not None:
            comparison_counts.local_doc_vector_comparisons += self.size
        if self.size == 0:
            return []
        similarities = self.vectors[: self.size] @ query_embedding
        k = min(k, self.size)
        top_rows = np.argpartition(-similarities, k - 1)[:k]
        top_rows = top_rows[np.argsort(-similarities[top_rows], kind="stable")]
        return [(self.doc_ids[row], float(similarities[row])) for row in top_rows]

    def remove(self, doc_id: str) -> None:
        row_idx = self.row_by_doc_id.pop(doc_id, None)
        if row_idx is None:
            return

        last_idx = self.size - 1
        last_doc_id = self.doc_ids[last_idx]
        if row_idx != last_idx:
            self.doc_ids[row_idx] = last_doc_id
            self.vectors[row_idx] = self.vectors[last_idx]
            self.row_by_doc_id[last_doc_id] = row_idx
        self.doc_ids.pop()
        self.size -= 1

    def clear(self) -> None:
        self.doc_ids.clear()
        self.row_by_doc_id.clear()
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.size = 0

    def _ensure_capacity(self, embedding_dim: int) -> None:
        if self.vectors.size == 0:
            initial_capacity = max(4, self.size + 1)
            self.vectors = np.empty((initial_capacity, embedding_dim), dtype=np.float32)
            return
        if self.size < self.vectors.shape[0]:
            return
        new_capacity = max(self.vectors.shape[0] * 2, self.size + 1)
        expanded = np.empty((new_capacity, self.vectors.shape[1]), dtype=np.float32)
        if self.size:
            expanded[: self.size] = self.vectors[: self.size]
        self.vectors = expanded


@dataclass(slots=True)
class VectorComparisonCounts:
    """Vector work done for one query.

    The ``*_hash_dot_products`` counters hold LSH hashing cost, kept apart from
    the comparisons: one hash is ``num_hash`` hyperplane dot products of the
    embedding dimension. Peers are not assumed to share hyperplanes, so each
    peer hashes with its own: the routed-query memory is charged one hash per
    peer that looks the query up, and a graph with catapults one per search.
    The start-key cache lives on the querier alone, so it is charged one hash
    per query.

    The usage counters below are not vector work and enter no total. A graph
    search "used catapults" when a result descends from a catapult or from a
    start key the querier sent (Catapult's ``used_catapults`` does not tell the
    two apart), so read it per variant: catapults only, or start keys only.
    """

    local_doc_vector_comparisons: int = 0
    neighbor_doc_vector_comparisons: int = 0
    routed_query_memory_comparisons: int = 0
    routed_query_memory_hash_dot_products: int = 0
    start_key_cache_comparisons: int = 0
    start_key_cache_hash_dot_products: int = 0
    document_index_hash_dot_products: int = 0
    # Graph searches of a queried peer's own docs, and how many used a catapult/start key.
    local_graph_searches: int = 0
    local_graph_searches_used_catapults: int = 0
    # Start-key cache: lookups for a queried peer, lookups that had keys, keys sent,
    # and sent keys that ended up in that peer's top-k.
    start_key_lookups: int = 0
    start_key_hits: int = 0
    start_keys_sent: int = 0
    start_keys_in_results: int = 0
    # Referral concentration (see src/referral_concentration.py), not vector work.
    # Per response: responses that ranked referrals, referrals returned, those
    # from the routed-query memory, responses whose top referral came from it,
    # raw memory matches and repeats of a peer among them, replica referrals
    # pushed out of the top r, and the best-memory minus best-replica similarity.
    referral_responses: int = 0
    referrals_returned: int = 0
    routed_query_referrals: int = 0
    responses_top_referral_routed_query: int = 0
    routed_query_candidates: int = 0
    routed_query_candidate_repeats: int = 0
    replica_referrals_displaced: int = 0
    responses_with_both_sources: int = 0
    top_similarity_gap_sum: float = 0.0
    # Per walk: distinct peers referred, referrals to peers already queried, and
    # peers holding a relevant doc (active, not the querier) and how many were queried.
    distinct_peers_referred: int = 0
    referrals_to_queried_peers: int = 0
    relevant_holders: int = 0
    relevant_holders_reached: int = 0
    # Per relevant-doc rank (0 = most similar to the query): referrals received
    # naming a holder of that doc, its holders, and how many were queried.
    referrals_by_relevant_rank: list[int] = field(default_factory=list)
    holders_by_relevant_rank: list[int] = field(default_factory=list)
    holders_reached_by_relevant_rank: list[int] = field(default_factory=list)

    @property
    def doc_vector_comparisons(self) -> int:
        return self.local_doc_vector_comparisons + self.neighbor_doc_vector_comparisons

    @property
    def total_vector_comparisons(self) -> int:
        return (
            self.doc_vector_comparisons
            + self.routed_query_memory_comparisons
            + self.start_key_cache_comparisons
        )

    @property
    def total_hash_dot_products(self) -> int:
        return (
            self.routed_query_memory_hash_dot_products
            + self.start_key_cache_hash_dot_products
            + self.document_index_hash_dot_products
        )

    def charge_query_hash(self, field_name: str, num_hash: int) -> None:
        """Charge one hash of this query to ``field_name``, only the first time."""
        if getattr(self, field_name) == 0:
            setattr(self, field_name, num_hash)


@dataclass(slots=True)
class RoutedQuery:
    """Compact routed-query memory entry.

    Stores only an integer index into a global query embedding table rather than
    a copied embedding vector. With ``sentence-transformers/all-mpnet-base-v2``
    that is roughly ``28 bytes`` (CPython int) versus ``~3 KB`` (768-d float32
    + ndarray overhead) per entry, which dominates Peer memory at the
    ``hundreds of thousands of peers x max_routed_queries`` scale we hit on the
    Amazon ``all`` dataset. The actual embedding is fetched on demand via the
    resolver passed to :meth:`Peer._best_routed_query_referrals`.
    """

    query_index: int
    original_peer_id: int
    forwarded_to_peer_id: int | None
    clicked_doc_id: str


@dataclass(slots=True)
class Referral:
    peer_id: int
    closest_doc_id: str
    similarity: float
    source: str


@dataclass(slots=True)
class PeerResponse:
    queried_peer_id: int
    found: bool
    found_doc_id: str | None
    referrals: list[Referral]
    found_relevant_doc_ids: tuple[str, ...] = ()
    # Top-k owned docs from a local search, closest first; empty when no search ran.
    searched_doc_ids: tuple[str, ...] = ()
    # Similarity of each searched doc to the query, aligned with searched_doc_ids.
    searched_doc_similarities: tuple[float, ...] = ()


@dataclass(slots=True)
class PeerQueryComputation:
    response: PeerResponse
    routed_query: RoutedQuery | None


class RoutedQueryMemory(Protocol):
    """Per-peer store of routed queries that turns a new query into referrals.

    Implementations decide how candidates are found (exact scan, LSH buckets,
    ...) and must count every vector comparison they perform in
    ``comparison_counts.routed_query_memory_comparisons``, and any LSH hashing
    in ``routed_query_memory_hash_dot_products`` (on every lookup).
    """

    def referrals(
        self,
        query_embedding: np.ndarray,
        *,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]: ...

    def record(self, routed_query: RoutedQuery) -> None: ...


class StartKeyCache(Protocol):
    """A querying peer's memory of what other peers' local searches returned.

    Used with local search on hops: before querying ``peer_id`` the originating
    peer asks for doc ids of ``peer_id`` to start that peer's search from. Once
    the whole search is over it records the query's final results
    (``SearchResult.ranked_results``: every peer's local search merged, closest
    first, as ``(peer_id, doc_id)`` pairs).
    """

    def start_keys(
        self,
        query_embedding: np.ndarray,
        peer_id: int,
        *,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[str] | None: ...

    def record(
        self, query_embedding: np.ndarray, results: Sequence[tuple[int, str]]
    ) -> None: ...


@dataclass(slots=True)
class LinearRoutedQueryMemory:
    """Exact scan over the most recent ``max_entries`` routed queries.

    ``max_entries <= 0`` keeps every routed query.
    """

    max_entries: int = 1000
    entries: list[RoutedQuery] = field(default_factory=list)
    # Fill counters for the run summary: queries recorded, and entries dropped
    # because the memory was full.
    inserts: int = 0
    evictions: int = 0

    @property
    def capacity(self) -> int | None:
        return self.max_entries if self.max_entries > 0 else None

    @property
    def entry_count(self) -> int:
        return len(self.entries)

    def referrals(
        self,
        query_embedding: np.ndarray,
        *,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]:
        referrals: list[Referral] = []
        for routed_query in self.entries:
            if comparison_counts is not None:
                comparison_counts.routed_query_memory_comparisons += 1
            stored_embedding = resolve_query_embedding(routed_query.query_index)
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
        self.entries.append(routed_query)
        self.inserts += 1
        if self.max_entries > 0 and len(self.entries) > self.max_entries:
            self.evictions += len(self.entries) - self.max_entries
            self.entries = self.entries[-self.max_entries :]


@dataclass(slots=True)
class Peer:
    peer_id: int
    max_neighbors: int = 60
    max_routed_queries: int = 1000
    max_owned_docs: int = 0
    owned_docs: dict[str, np.ndarray] = field(default_factory=dict)
    owned_doc_catalog: DocumentIndex = field(default_factory=DocumentCatalog)
    fifo_order: OrderedDict[str, None] = field(default_factory=OrderedDict)
    connections: deque[int] = field(default_factory=deque)
    routed_query_memory: RoutedQueryMemory | None = None
    start_key_cache: StartKeyCache | None = None
    # Capped advertisements neighbors score; None scores every owned document.
    advertisements: AdvertisementSet | None = None
    query_counter: int = 0

    def __post_init__(self) -> None:
        self.connections = deque(self.connections, maxlen=self.max_neighbors)
        if self.routed_query_memory is None:
            self.routed_query_memory = LinearRoutedQueryMemory(
                max_entries=self.max_routed_queries
            )

    @property
    def routed_queries(self) -> list[RoutedQuery]:
        """Stored routed queries; only available with ``LinearRoutedQueryMemory``."""
        return self.routed_query_memory.entries

    @routed_queries.setter
    def routed_queries(self, entries: list[RoutedQuery]) -> None:
        self.routed_query_memory.entries = entries

    def has_doc(self, doc_id: str) -> bool:
        return doc_id in self.owned_docs

    def add_owned_doc(self, doc_id: str, embedding: np.ndarray) -> str | None:
        vector = np.asarray(embedding, dtype=np.float32)
        if doc_id in self.owned_docs:
            self.owned_docs[doc_id] = vector
            self.owned_doc_catalog.upsert(doc_id, vector)
            self.fifo_order[doc_id] = None
            self.fifo_order.move_to_end(doc_id)
            self._note_advertisement_change()
            return None

        self.owned_docs[doc_id] = vector
        self.owned_doc_catalog.upsert(doc_id, vector)
        self.fifo_order[doc_id] = None
        self._note_advertisement_change()
        if self.max_owned_docs > 0 and len(self.owned_docs) > self.max_owned_docs:
            evicted_doc_id, _ = self.fifo_order.popitem(last=False)
            del self.owned_docs[evicted_doc_id]
            self.owned_doc_catalog.remove(evicted_doc_id)
            self._note_advertisement_change()
            return evicted_doc_id
        return None

    def _note_advertisement_change(self) -> None:
        if self.advertisements is not None:
            self.advertisements.note_change()

    def add_owned_doc_id(self, doc_id: str) -> None:
        """Record ownership without indexing a vector (id-only random-walk probes)."""
        self.owned_docs[doc_id] = np.empty(0, dtype=np.float32)
        self.fifo_order[doc_id] = None
        self.fifo_order.move_to_end(doc_id)

    def clear_owned_docs(self) -> None:
        self.owned_docs.clear()
        self.owned_doc_catalog.clear()
        self.fifo_order.clear()
        if self.advertisements is not None:
            self.advertisements.invalidate()

    def add_connection(self, neighbor_id: int) -> int | None:
        if neighbor_id == self.peer_id or neighbor_id in self.connections:
            return None
        evicted: int | None = None
        if len(self.connections) >= self.max_neighbors:
            evicted = self.connections.popleft()
        self.connections.append(neighbor_id)
        self.query_counter += 1
        return evicted

    def remove_connection(self, neighbor_id: int) -> None:
        if neighbor_id not in self.connections:
            return
        filtered = [peer_id for peer_id in self.connections if peer_id != neighbor_id]
        self.connections = deque(filtered, maxlen=self.max_neighbors)

    def best_owned_doc_referral(
        self,
        query_embedding: np.ndarray,
        *,
        source: str,
        comparison_counts: VectorComparisonCounts | None = None,
        start_keys: list[str] | None = None,
    ) -> Referral | None:
        """Score this peer for a neighbor: its advertisements if capped, else every doc."""
        if self.advertisements is not None:
            return self.advertisements.best_referral(
                owned_docs=self.owned_docs,
                peer_id=self.peer_id,
                query_embedding=query_embedding,
                source=source,
                comparison_counts=comparison_counts,
            )
        return self.owned_doc_catalog.best_referral(
            peer_id=self.peer_id,
            query_embedding=query_embedding,
            source=source,
            comparison_counts=comparison_counts,
            start_keys=start_keys,
        )

    def _best_routed_query_referrals(
        self,
        query_embedding: np.ndarray,
        *,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]:
        return self.routed_query_memory.referrals(
            query_embedding,
            similarity_threshold=similarity_threshold,
            resolve_query_embedding=resolve_query_embedding,
            comparison_counts=comparison_counts,
        )

    def _merge_referrals(
        self,
        referrals: list[Referral],
        *,
        limit: int,
        exclude_peer_id: int | None = None,
    ) -> list[Referral]:
        best_by_peer: dict[int, Referral] = {}
        for referral in referrals:
            if exclude_peer_id is not None and referral.peer_id == exclude_peer_id:
                continue
            previous = best_by_peer.get(referral.peer_id)
            if previous is None or referral.similarity > previous.similarity:
                best_by_peer[referral.peer_id] = referral
        ranked = sorted(best_by_peer.values(), key=lambda item: item.similarity, reverse=True)
        return ranked[:limit]

    def respond_to_query(
        self,
        *,
        query_embedding: np.ndarray,
        query_index: int,
        target_doc_id: str,
        original_peer_id: int,
        referral_limit: int,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        replica_referrals: list[Referral] | None = None,
        allow_local_hit: bool = True,
        use_routed_query_memory: bool = True,
        comparison_counts: VectorComparisonCounts | None = None,
        relevant_doc_ids: frozenset[str] | set[str] | None = None,
        local_search_k: int | None = None,
        start_keys: list[str] | None = None,
    ) -> PeerResponse:
        computation = self.compute_query_response(
            query_embedding=query_embedding,
            query_index=query_index,
            target_doc_id=target_doc_id,
            original_peer_id=original_peer_id,
            referral_limit=referral_limit,
            similarity_threshold=similarity_threshold,
            resolve_query_embedding=resolve_query_embedding,
            replica_referrals=replica_referrals,
            allow_local_hit=allow_local_hit,
            use_routed_query_memory=use_routed_query_memory,
            comparison_counts=comparison_counts,
            relevant_doc_ids=relevant_doc_ids,
            local_search_k=local_search_k,
            start_keys=start_keys,
        )
        if computation.routed_query is not None:
            self.record_routed_query(computation.routed_query)
        return computation.response

    def compute_query_response(
        self,
        *,
        query_embedding: np.ndarray,
        query_index: int,
        target_doc_id: str,
        original_peer_id: int,
        referral_limit: int,
        similarity_threshold: float,
        resolve_query_embedding: Callable[[int], np.ndarray],
        replica_referrals: list[Referral] | None = None,
        allow_local_hit: bool = True,
        use_routed_query_memory: bool = True,
        comparison_counts: VectorComparisonCounts | None = None,
        relevant_doc_ids: frozenset[str] | set[str] | None = None,
        local_search_k: int | None = None,
        start_keys: list[str] | None = None,
    ) -> PeerQueryComputation:
        """Answer a routed query.

        With ``local_search_k=None`` a local hit is an exact id check, counted
        as a scan of every owned doc. Otherwise the peer searches its owned docs
        for the ``local_search_k`` closest (seeded with ``start_keys``), only
        docs that search returns count as hits, and the search counts its own
        comparisons.
        """
        found = False
        found_relevant_doc_ids: tuple[str, ...] = ()
        searched_doc_ids: tuple[str, ...] = ()
        searched_doc_similarities: tuple[float, ...] = ()
        if allow_local_hit:
            if local_search_k is None:
                if comparison_counts is not None:
                    comparison_counts.local_doc_vector_comparisons += self.owned_doc_catalog.size
                found = self.has_doc(target_doc_id)
                hit_doc_ids: Collection[str] = self.owned_docs
            else:
                searched = self.owned_doc_catalog.top_k(
                    query_embedding,
                    k=local_search_k,
                    start_keys=start_keys,
                    comparison_counts=comparison_counts,
                )
                searched_doc_ids = tuple(doc_id for doc_id, _ in searched)
                searched_doc_similarities = tuple(similarity for _, similarity in searched)
                found = target_doc_id in searched_doc_ids
                hit_doc_ids = searched_doc_ids
            if relevant_doc_ids:
                found_relevant_doc_ids = tuple(
                    sorted(doc_id for doc_id in relevant_doc_ids if doc_id in hit_doc_ids)
                )
        replica_referrals = replica_referrals or []
        routed_referrals: list[Referral] = []
        if use_routed_query_memory:
            routed_referrals = self._best_routed_query_referrals(
                query_embedding,
                similarity_threshold=similarity_threshold,
                resolve_query_embedding=resolve_query_embedding,
                comparison_counts=comparison_counts,
            )
        referrals = self._merge_referrals(
            replica_referrals + routed_referrals,
            limit=referral_limit,
            exclude_peer_id=original_peer_id,
        )
        if comparison_counts is not None:
            replica_only_referrals = (
                self._merge_referrals(
                    replica_referrals, limit=referral_limit, exclude_peer_id=original_peer_id
                )
                if routed_referrals
                else referrals
            )
            note_response_referrals(
                comparison_counts,
                referrals=referrals,
                replica_only_referrals=replica_only_referrals,
                routed_referrals=routed_referrals,
                exclude_peer_id=original_peer_id,
            )
        suggested_peer_id = referrals[0].peer_id if referrals else None
        routed_query = None
        if use_routed_query_memory:
            routed_query = RoutedQuery(
                query_index=query_index,
                original_peer_id=original_peer_id,
                forwarded_to_peer_id=suggested_peer_id,
                clicked_doc_id=target_doc_id,
            )
        return PeerQueryComputation(
            response=PeerResponse(
                queried_peer_id=self.peer_id,
                found=found,
                found_doc_id=target_doc_id if found else None,
                referrals=referrals,
                found_relevant_doc_ids=found_relevant_doc_ids,
                searched_doc_ids=searched_doc_ids,
                searched_doc_similarities=searched_doc_similarities,
            ),
            routed_query=routed_query,
        )

    def record_routed_query(self, routed_query: RoutedQuery) -> None:
        self.routed_query_memory.record(routed_query)

