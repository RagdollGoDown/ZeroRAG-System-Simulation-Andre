from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from src.dataset import QueryEvent
from src.metrics import (
    CONCENTRATION_FIELDS,
    RANK_FIELDS,
    USAGE_FIELDS,
    MetricsTracker,
    QueryLog,
)
from src.peer import (
    DocumentCatalog,
    DocumentIndex,
    Peer,
    PeerResponse,
    Referral,
    RoutedQueryMemory,
    StartKeyCache,
    VectorComparisonCounts,
)
from src.referral_concentration import (
    RankedHolders,
    ReferralTraffic,
    ReferralWalk,
    memory_diversity,
    note_holder_coverage,
    rank_relevant_docs,
)
from src.routing import (
    SearchResult,
    run_best_first_multi_relevant_search,
    run_best_first_search,
    run_fanout_multi_relevant_search,
    run_fanout_search,
    record_retrieved_progress,
    requests_until_retrieved,
)


@dataclass(slots=True)
class SimulationConfig:
    scenario: str = "empty_start_chronological"
    routing_mode: str = "semantic_query_memory"
    topology_mode: str = "forming_new_connections"
    selection_mode: str = "similarity"
    search_mode: str = "best_first"
    fanout: int = 1
    execution_mode: str = "sequential"
    epoch_parallelism: int = 1
    epoch_chunk_size: int = 500
    epoch_count: int = 0
    max_neighbors: int = 60
    max_cycles: int = 50
    referrals_per_response: int = 10
    similarity_threshold: float = 0.5
    metrics_window: int = 1000
    random_seed: int = 42
    max_routed_queries: int = 1000
    routed_query_memory: str = "linear"
    catapult_num_hash: int = 8
    catapult_bucket_capacity: int = 40
    document_index: str = "linear"
    # Beam width of graph document-index searches; top-k searches use at least k.
    graph_beam_width: int = 8
    # "id": a hop hits if the peer owns the target; "search": only if a top-k
    # search of the peer's docs returns it.
    local_hit_mode: str = "id"
    local_search_k: int = 10
    # Per-peer cache of other peers' search results, sent back as start keys.
    start_key_cache: str = "none"
    start_key_num_hash: int = 8
    # Pairs kept per LSH bucket (catapult_buckets) or per peer (per_peer).
    start_key_bucket_capacity: int = 100
    # Final results recorded per query (closest over all peers); None = local_search_k.
    start_key_record_k: int | None = None
    # Start keys sent per query; None sends up to the record count.
    start_key_max_keys: int | None = None
    # Advertisements neighbors score per peer (k-medoids); 0 scores every owned doc.
    advertisement_size: int = 0
    # Rebuild once changed docs exceed this fraction of the peer's doc count.
    advertisement_refresh_fraction: float = 0.1
    advertisement_kmeans_iters: int = 20
    max_owned_docs: int = 0
    profile_search: bool = False
    churn_mode: str = "none"
    retrieval_mode: str = "single_target"
    # Single-target searches stop at the target ('until_found') or spend the
    # whole max_cycles budget ('full', as in the paper's Algorithm 1).
    search_budget: str = "until_found"
    external_acquisition_probability: float = 0.0
    relevant_doc_ids_by_qid: dict[int, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.search_mode not in {"best_first", "fanout"}:
            raise ValueError(f"Unsupported search_mode={self.search_mode!r}")
        if self.execution_mode not in {"sequential", "epoch_parallel"}:
            raise ValueError(f"Unsupported execution_mode={self.execution_mode!r}")
        if self.fanout < 1:
            raise ValueError("fanout must be >= 1")
        if self.epoch_parallelism < 1:
            raise ValueError("epoch_parallelism must be >= 1")
        if self.epoch_chunk_size < 1:
            raise ValueError("epoch_chunk_size must be >= 1")
        if self.epoch_count < 0:
            raise ValueError("epoch_count must be >= 0")
        if self.search_mode == "fanout" and self.selection_mode != "similarity":
            raise ValueError("fanout search currently requires selection_mode='similarity'")
        if self.churn_mode not in {"none", "drop", "replace"}:
            raise ValueError(f"Unsupported churn_mode={self.churn_mode!r}")
        if self.retrieval_mode not in {"single_target", "multi_relevant"}:
            raise ValueError(f"Unsupported retrieval_mode={self.retrieval_mode!r}")
        if self.search_budget not in {"until_found", "full"}:
            raise ValueError(f"Unsupported search_budget={self.search_budget!r}")
        if not 0.0 <= self.external_acquisition_probability <= 1.0:
            raise ValueError("external_acquisition_probability must be between 0 and 1")
        if self.routed_query_memory not in {"linear", "catapult_buckets"}:
            raise ValueError(f"Unsupported routed_query_memory={self.routed_query_memory!r}")
        if self.document_index not in {"linear", "vamana", "vamana_catapults"}:
            raise ValueError(f"Unsupported document_index={self.document_index!r}")
        if self.document_index == "vamana_catapults" and self.execution_mode == "epoch_parallel":
            # Searches cache catapults in the index; forked workers would drop them.
            raise ValueError("document_index='vamana_catapults' requires execution_mode='sequential'")
        if self.local_hit_mode not in {"id", "search"}:
            raise ValueError(f"Unsupported local_hit_mode={self.local_hit_mode!r}")
        if self.local_search_k < 1:
            raise ValueError("local_search_k must be >= 1")
        if self.local_hit_mode == "search":
            if self.execution_mode == "epoch_parallel":
                # Forked workers bypass _query_peer and would drop start-key cache updates.
                raise ValueError("local_hit_mode='search' requires execution_mode='sequential'")
            if self.selection_mode == "random_walk":
                # Random-walk probes check owned-doc ids and may hold no vectors.
                raise ValueError("local_hit_mode='search' does not support selection_mode='random_walk'")
        if self.advertisement_size < 0:
            raise ValueError("advertisement_size must be >= 0")
        if self.advertisement_refresh_fraction < 0:
            raise ValueError("advertisement_refresh_fraction must be >= 0")
        if self.advertisement_kmeans_iters < 1:
            raise ValueError("advertisement_kmeans_iters must be >= 1")
        if self.start_key_cache not in {"none", "catapult_buckets", "per_peer", "per_peer_nearest"}:
            raise ValueError(f"Unsupported start_key_cache={self.start_key_cache!r}")
        if self.start_key_cache != "none" and self.local_hit_mode != "search":
            raise ValueError("start_key_cache requires local_hit_mode='search'")
        if self.start_key_record_k is not None and self.start_key_record_k < 1:
            raise ValueError("start_key_record_k must be >= 1")
        if self.start_key_max_keys is not None and self.start_key_max_keys < 1:
            raise ValueError("start_key_max_keys must be >= 1")
        if self.graph_beam_width < 1:
            raise ValueError("graph_beam_width must be >= 1")


@dataclass(frozen=True, slots=True)
class OwnershipInjection:
    event_index: int
    peer_id: int
    doc_id: str


RUNTIME_SEARCHABLE_SCENARIOS = {
    "fifo_chronological",
    "fifo_randomized_timeline",
    "empty_start_randomized_timeline",
}


class EmbeddingLookup:
    def __init__(
        self,
        *,
        keys_path: str | Path,
        embeddings_path: str | Path,
        load_into_memory: bool = False,
    ) -> None:
        mmap_mode = None if load_into_memory else "r"
        self.keys = np.load(Path(keys_path), mmap_mode=mmap_mode)
        self.embeddings = np.load(Path(embeddings_path), mmap_mode=mmap_mode)
        self.index = {str(key): idx for idx, key in enumerate(self.keys.tolist())}

    def get(self, key: str) -> np.ndarray:
        idx = self.index[key]
        return np.asarray(self.embeddings[idx], dtype=np.float32)

    def index_of(self, key: str) -> int:
        """Return the row index of ``key`` in the underlying embeddings array.

        Used by the routed-query memory path so peers can store an ``int``
        reference instead of copying the full embedding vector. The return
        value is stable for the lifetime of this lookup and can be passed to
        :meth:`get_by_index` to resolve the embedding lazily.
        """

        return self.index[key]

    def get_by_index(self, idx: int) -> np.ndarray:
        return np.asarray(self.embeddings[idx], dtype=np.float32)

    def key_at(self, idx: int) -> str:
        """Inverse of :meth:`index_of`."""

        return str(self.keys[idx])

    def __contains__(self, key: str) -> bool:
        return key in self.index


class ZeroRAGNetwork:
    PROGRESS_LOG_INTERVAL = 5_000
    _ROUTED_QUERY_MEMORY_LSH_STREAM = 0
    _START_KEY_CACHE_LSH_STREAM = 1

    def __init__(
        self,
        *,
        peer_ids: Iterable[int],
        query_lookup: EmbeddingLookup,
        doc_lookup: EmbeddingLookup,
        config: SimulationConfig,
    ) -> None:
        self.query_lookup = query_lookup
        self.doc_lookup = doc_lookup
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        # Graph build/update comparisons spent by seed_peer_docs (see graph_maintenance_stats).
        self.seeding_graph_comparisons = 0
        # LSH bucket traffic per bucketed structure (see src/bucket_usage.py):
        # network-wide lookups per bucket, and their spread every metrics_window events.
        self._bucket_lookups: dict[str, np.ndarray] = {}
        self._bucket_lookups_at_last_window: dict[str, np.ndarray] = {}
        self._bucket_windows: dict[str, list[dict[str, object]]] = {}
        self._events_seen = 0
        self._events_at_last_window = 0
        # Referrals each peer received, per metrics window (src/referral_concentration.py).
        self.referral_traffic = ReferralTraffic()
        self.search_profile = {
            "enabled": config.profile_search,
            "executed_queries": 0,
            "total_search_seconds": 0.0,
            "max_search_seconds": 0.0,
        }
        unique_peer_ids = sorted(set(peer_ids))
        self.peers: dict[int, Peer] = {}
        for created, peer_id in enumerate(unique_peer_ids, start=1):
            self.peers[peer_id] = Peer(
                peer_id=peer_id,
                max_neighbors=config.max_neighbors,
                max_routed_queries=config.max_routed_queries,
                max_owned_docs=config.max_owned_docs,
                routed_query_memory=self._new_routed_query_memory(peer_id),
                owned_doc_catalog=self._new_document_index(),
                start_key_cache=self._new_start_key_cache(peer_id),
                advertisements=self._new_advertisements(peer_id),
            )
            if (
                self.PROGRESS_LOG_INTERVAL > 0
                and created % self.PROGRESS_LOG_INTERVAL == 0
            ):
                print(
                    f"[network.init] created {created:,}/{len(unique_peer_ids):,} peers",
                    flush=True,
                )
        if self.PROGRESS_LOG_INTERVAL > 0:
            print(
                f"[network.init] done: {len(self.peers):,} peers initialized",
                flush=True,
            )
        self.active_peer_ids: set[int] = set(unique_peer_ids)
        self.incoming_connections: dict[int, set[int]] = defaultdict(set)
        self.doc_owners: dict[str, set[int]] = defaultdict(set)
        self._active_peer_ids_array_cache: np.ndarray | None = None
        self._active_peer_index_cache: dict[int, int] | None = None
        self._available_relevant_doc_ids_cache: dict[int, frozenset[str]] = {}
        self._ownership_injections: list[OwnershipInjection] = []
        self._next_ownership_injection = 0

    def _invalidate_active_peer_cache(self) -> None:
        self._active_peer_ids_array_cache = None
        self._active_peer_index_cache = None

    def _invalidate_availability_cache(self) -> None:
        self._available_relevant_doc_ids_cache.clear()

    def _active_peer_ids_array(self) -> tuple[np.ndarray, dict[int, int]]:
        if self._active_peer_ids_array_cache is None or self._active_peer_index_cache is None:
            peer_ids = np.asarray(sorted(self.active_peer_ids), dtype=np.int64)
            self._active_peer_ids_array_cache = peer_ids
            self._active_peer_index_cache = {
                int(peer_id): idx for idx, peer_id in enumerate(peer_ids.tolist())
            }
        return self._active_peer_ids_array_cache, self._active_peer_index_cache

    @classmethod
    def from_embedding_manifest(
        cls,
        *,
        peer_ids: Iterable[int],
        manifest_path: str | Path,
        config: SimulationConfig,
        load_query_embeddings_into_memory: bool = False,
        load_doc_embeddings_into_memory: bool = False,
    ) -> "ZeroRAGNetwork":
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        query_lookup = EmbeddingLookup(
            keys_path=manifest["query_keys_path"],
            embeddings_path=manifest["query_embeddings_path"],
            load_into_memory=load_query_embeddings_into_memory,
        )
        doc_lookup = EmbeddingLookup(
            keys_path=manifest["doc_keys_path"],
            embeddings_path=manifest["doc_embeddings_path"],
            load_into_memory=load_doc_embeddings_into_memory,
        )
        return cls(
            peer_ids=peer_ids,
            query_lookup=query_lookup,
            doc_lookup=doc_lookup,
            config=config,
        )

    def bootstrap_random_connections(self) -> None:
        peer_ids = sorted(self.active_peer_ids)
        total_peers = len(peer_ids)
        for processed, peer_id in enumerate(peer_ids, start=1):
            candidates = [candidate for candidate in peer_ids if candidate != peer_id]
            if not candidates:
                continue
            sample_size = min(self.config.max_neighbors, len(candidates))
            sampled = self.rng.choice(candidates, size=sample_size, replace=False)
            for neighbor_id in sampled.tolist():
                self.add_connection(peer_id, int(neighbor_id))
            if (
                self.PROGRESS_LOG_INTERVAL > 0
                and processed % self.PROGRESS_LOG_INTERVAL == 0
            ):
                print(
                    f"[network.bootstrap] connected {processed:,}/{total_peers:,} peers",
                    flush=True,
                )
        if self.PROGRESS_LOG_INTERVAL > 0:
            print(
                f"[network.bootstrap] done: {total_peers:,} peers bootstrapped",
                flush=True,
            )

    def add_connection(self, source_peer_id: int, target_peer_id: int) -> None:
        if source_peer_id == target_peer_id:
            return
        if source_peer_id not in self.active_peer_ids or target_peer_id not in self.active_peer_ids:
            return
        source_peer = self.peers[source_peer_id]
        evicted = source_peer.add_connection(target_peer_id)
        if evicted is not None:
            self.incoming_connections[evicted].discard(source_peer_id)
        if target_peer_id not in source_peer.connections:
            return
        self.incoming_connections[target_peer_id].add(source_peer_id)

    def _lsh_seed(self, peer_id: int, stream_id: int) -> int:
        seed_sequence = np.random.SeedSequence(
            self.config.random_seed,
            spawn_key=(stream_id, peer_id),
        )
        return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])

    def _new_routed_query_memory(self, peer_id: int) -> RoutedQueryMemory | None:
        """Build a peer's routed-query memory; ``None`` selects Peer's linear default."""

        if self.config.routed_query_memory != "catapult_buckets":
            return None
        from src.catapult_routing_memory import CatapultBucketRoutedQueryMemory

        return CatapultBucketRoutedQueryMemory(
            dim=int(self.query_lookup.embeddings.shape[1]),
            resolve_query_embedding=self.query_lookup.get_by_index,
            num_hash=self.config.catapult_num_hash,
            bucket_capacity=self.config.catapult_bucket_capacity,
            seed=self._lsh_seed(peer_id, self._ROUTED_QUERY_MEMORY_LSH_STREAM),
            bucket_traffic=self._new_bucket_traffic(
                "routed_query_memory", 2**self.config.catapult_num_hash
            ),
        )

    def _new_document_index(self) -> DocumentIndex:
        """Build a peer's owned-document index."""

        if self.config.document_index == "linear":
            return DocumentCatalog()
        from src.catapult_document_index import CatapultGraphDocumentIndex

        index = CatapultGraphDocumentIndex(
            catapults_enabled=self.config.document_index == "vamana_catapults",
            search_beam_width=self.config.graph_beam_width,
        )
        if index.catapults_enabled:
            index.bucket_traffic = self._new_bucket_traffic("local_catapults", 2**index.num_hash)
        return index

    def _new_start_key_cache(self, peer_id: int) -> StartKeyCache | None:
        """Build a peer's start-key cache; ``None`` sends no start keys."""

        if self.config.start_key_cache == "none":
            return None
        record_k = self.config.start_key_record_k or self.config.local_search_k
        if self.config.start_key_cache == "per_peer":
            from src.per_peer_start_key_cache import PerPeerStartKeyCache

            return PerPeerStartKeyCache(
                record_k=record_k,
                max_keys=self.config.start_key_max_keys,
                capacity=self.config.start_key_bucket_capacity,
            )
        if self.config.start_key_cache == "per_peer_nearest":
            from src.per_peer_start_key_cache import NearestPerPeerStartKeyCache

            return NearestPerPeerStartKeyCache(
                doc_index_of=self.doc_lookup.index_of,
                doc_embeddings=self.doc_lookup.embeddings,
                record_k=record_k,
                max_keys=self.config.start_key_max_keys,
                capacity=self.config.start_key_bucket_capacity,
            )
        from src.catapult_start_key_cache import CatapultStartKeyCache

        return CatapultStartKeyCache(
            dim=int(self.query_lookup.embeddings.shape[1]),
            doc_index_of=self.doc_lookup.index_of,
            doc_id_at=self.doc_lookup.key_at,
            record_k=record_k,
            max_keys=self.config.start_key_max_keys,
            num_hash=self.config.start_key_num_hash,
            bucket_capacity=self.config.start_key_bucket_capacity,
            seed=self._lsh_seed(peer_id, self._START_KEY_CACHE_LSH_STREAM),
            bucket_traffic=self._new_bucket_traffic(
                "start_key_cache", 2**self.config.start_key_num_hash
            ),
        )

    def _new_bucket_traffic(self, kind: str, num_buckets: int):
        from src.bucket_usage import BucketTraffic

        shared = self._bucket_lookups.get(kind)
        if shared is None:
            shared = np.zeros(num_buckets, dtype=np.int64)
            self._bucket_lookups[kind] = shared
            self._bucket_lookups_at_last_window[kind] = shared.copy()
            self._bucket_windows[kind] = []
        return BucketTraffic(num_buckets, shared_lookups=shared)

    def _snapshot_bucket_windows(self) -> None:
        """Record how this window's bucket lookups spread, per bucketed structure."""
        from src.bucket_usage import distribution_summary

        for kind, lookups in self._bucket_lookups.items():
            previous = self._bucket_lookups_at_last_window[kind]
            summary = distribution_summary(lookups - previous)
            self._bucket_windows[kind].append({"events_seen": self._events_seen, **summary})
            self._bucket_lookups_at_last_window[kind] = lookups.copy()
        self._events_at_last_window = self._events_seen

    def routed_query_memory_fill_stats(self) -> dict[str, object] | None:
        """How full the peers' routed-query memories got, read once at the end of a run.

        ``removed`` is ``inserts - entries``: evictions for the linear memory; for
        the bucket memory also repeats of a pair already cached (kept once).
        """
        memories = [
            peer.routed_query_memory
            for peer in self.peers.values()
            if hasattr(peer.routed_query_memory, "inserts")
        ]
        if not memories:
            return None

        def block(values: list[int]) -> dict[str, float | int]:
            array = np.asarray(values, dtype=np.int64)
            return {
                "total": int(array.sum()),
                "mean": float(array.mean()),
                "median": float(np.median(array)),
                "min": int(array.min()),
                "max": int(array.max()),
            }

        entries = [memory.entry_count for memory in memories]
        inserts = [memory.inserts for memory in memories]
        capacity = memories[0].capacity
        return {
            "kind": self.config.routed_query_memory,
            "capacity_per_peer": capacity,
            "peers": len(memories),
            "entries": block(entries),
            "full_peer_share": (
                float(np.mean([count >= capacity for count in entries])) if capacity else None
            ),
            "inserts": block(inserts),
            "removed": block([insert - entry for insert, entry in zip(inserts, entries)]),
            # How many distinct peers the remembered queries point at.
            "diversity": memory_diversity(memories),
        }

    def _relevant_holder_peer_ids(
        self, querier_peer_id: int, relevant_doc_ids: Iterable[str]
    ) -> set[int]:
        """Active peers other than the querier that hold one of ``relevant_doc_ids``."""
        return {
            owner
            for doc_id in relevant_doc_ids
            for owner in self.doc_owners.get(doc_id, ())
            if owner != querier_peer_id and owner in self.active_peer_ids
        }

    def _ranked_relevant_holders(
        self,
        event: QueryEvent,
        query_embedding: np.ndarray,
        *,
        relevant_doc_ids: Iterable[str],
        searchable_doc_ids: Iterable[str],
    ) -> RankedHolders:
        """Holders of each relevant doc, most similar doc first.

        Every relevant doc gets a rank so ranks mean the same across queries; only
        the docs this walk looks for (``searchable_doc_ids``) get holders, the
        rest count as held by nobody.
        """
        ranked = rank_relevant_docs(
            query_embedding,
            [doc_id for doc_id in relevant_doc_ids if doc_id in self.doc_lookup],
            self.doc_lookup.get,
        )
        searchable = set(searchable_doc_ids)
        return RankedHolders(
            [
                self._relevant_holder_peer_ids(event.user_id, (doc_id,))
                if doc_id in searchable
                else ()
                for doc_id in ranked
            ]
        )

    def referral_concentration_stats(self) -> dict[str, object]:
        """How unevenly referrals spread over peers, overall and per metrics window."""
        population = len(self.active_peer_ids)
        if self.referral_traffic.pending:
            # The last window, full or partial; MetricsTracker.finalize flushes it too.
            self.referral_traffic.snapshot(
                window_index=len(self.referral_traffic.windows), population=population
            )
        return self.referral_traffic.summary(population=population)

    def bucket_usage_stats(self) -> dict[str, object] | None:
        """Bucket traffic spread per bucketed structure; None when none is in use."""
        from src.bucket_usage import structure_summary

        if not self._bucket_lookups:
            return None
        if self._events_seen > self._events_at_last_window:
            self._snapshot_bucket_windows()  # the last window, full or partial
        structures = {
            "routed_query_memory": lambda peer: peer.routed_query_memory,
            "start_key_cache": lambda peer: peer.start_key_cache,
            "local_catapults": lambda peer: peer.owned_doc_catalog,
        }
        stats: dict[str, object] = {}
        for kind, shared in self._bucket_lookups.items():
            owners = [structures[kind](peer) for peer in self.peers.values()]
            owners = [owner for owner in owners if getattr(owner, "bucket_traffic", None) is not None]
            stats[kind] = structure_summary(
                [owner.bucket_traffic for owner in owners],
                [owner.bucket_sizes() for owner in owners],
                num_buckets=len(shared),
                windows=self._bucket_windows[kind],
            )
        return stats

    def _new_advertisements(self, peer_id: int):
        if self.config.advertisement_size <= 0:
            return None
        from src.advertisements import AdvertisementSet

        return AdvertisementSet(
            size=self.config.advertisement_size,
            refresh_fraction=self.config.advertisement_refresh_fraction,
            kmeans_iters=self.config.advertisement_kmeans_iters,
            seed=self.config.random_seed,
            peer_id=peer_id,
        )

    def build_advertisements(self) -> None:
        """Compute every peer's advertisements now (after seeding), not at first lookup."""
        for peer in self.peers.values():
            if peer.advertisements is not None and peer.owned_docs:
                peer.advertisements.rebuild(peer.owned_docs)

    def advertisement_stats(self) -> dict[str, float | int] | None:
        """Per-run advertisement cost and size; None when advertisements are uncapped."""
        sets = [peer.advertisements for peer in self.peers.values() if peer.advertisements is not None]
        if not sets:
            return None
        advertised = np.asarray([len(ads.doc_ids) for ads in sets], dtype=np.int64)
        return {
            "advertisement_size": self.config.advertisement_size,
            "peers": len(sets),
            "builds": int(sum(ads.builds for ads in sets)),
            "build_comparisons": int(sum(ads.build_comparisons for ads in sets)),
            "advertised_docs_mean": float(advertised.mean()),
            "advertised_docs_min": int(advertised.min()),
            "advertised_docs_max": int(advertised.max()),
        }

    def _graph_indexes(self) -> list:
        return [
            peer.owned_doc_catalog
            for peer in self.peers.values()
            if hasattr(peer.owned_doc_catalog, "build_comparisons")
        ]

    def _total_graph_maintenance(self) -> int:
        return int(sum(index.maintenance_comparisons for index in self._graph_indexes()))

    def graph_maintenance_stats(self) -> dict[str, int] | None:
        """Graph build/update comparisons summed over peers; None without graph indexes.

        ``seeding_comparisons`` is the startup cost of loading the seeded docs;
        ``run_comparisons`` is everything after (stored search results, churn
        replacements, ownership injections). Per-query charges are in the query log.
        """
        indexes = self._graph_indexes()
        if not indexes:
            return None
        total = self._total_graph_maintenance()
        seeding = min(self.seeding_graph_comparisons, total)
        return {
            "peers_with_graph": sum(1 for index in indexes if index.graph is not None),
            "seeding_comparisons": seeding,
            "run_comparisons": total - seeding,
            "build_comparisons": int(sum(index.build_comparisons for index in indexes)),
            "update_comparisons": int(sum(index.update_comparisons for index in indexes)),
            "consolidations": int(sum(index.consolidations for index in indexes)),
        }

    def add_peer(self, peer_id: int) -> Peer:
        peer = self.peers.get(peer_id)
        if peer is None:
            peer = Peer(
                peer_id=peer_id,
                max_neighbors=self.config.max_neighbors,
                max_routed_queries=self.config.max_routed_queries,
                max_owned_docs=self.config.max_owned_docs,
                routed_query_memory=self._new_routed_query_memory(peer_id),
                owned_doc_catalog=self._new_document_index(),
                start_key_cache=self._new_start_key_cache(peer_id),
                advertisements=self._new_advertisements(peer_id),
            )
            self.peers[peer_id] = peer
        self.active_peer_ids.add(peer_id)
        self._invalidate_active_peer_cache()
        return peer

    def _connect_new_active_peer(self, peer_id: int) -> None:
        candidates = [candidate for candidate in self.active_peer_ids if candidate != peer_id]
        if not candidates:
            return
        sample_size = min(self.config.max_neighbors, len(candidates))
        sampled = self.rng.choice(candidates, size=sample_size, replace=False)
        for neighbor_id in sampled.tolist():
            self.add_connection(peer_id, int(neighbor_id))

    def active_single_owner_doc_count(self) -> int:
        return sum(1 for owners in self.doc_owners.values() if len(owners & self.active_peer_ids) == 1)

    def _random_active_peer(self, *, exclude: set[int] | None = None) -> int | None:
        excluded = exclude or set()
        candidates = [peer_id for peer_id in self.active_peer_ids if peer_id not in excluded]
        if not candidates:
            return None
        return int(self.rng.choice(candidates))

    def _rewire_connection_away_from(self, source_peer_id: int, dropped_peer_id: int) -> None:
        source_peer = self.peers.get(source_peer_id)
        if source_peer is None:
            return
        source_peer.remove_connection(dropped_peer_id)
        replacement = self._random_active_peer(exclude={source_peer_id, dropped_peer_id})
        if replacement is not None:
            self.add_connection(source_peer_id, replacement)

    def deactivate_peer(self, peer_id: int) -> None:
        if peer_id not in self.active_peer_ids:
            return
        peer = self.peers[peer_id]
        self.active_peer_ids.discard(peer_id)
        self._invalidate_active_peer_cache()
        self._invalidate_availability_cache()

        for doc_id in list(peer.owned_docs):
            owners = self.doc_owners.get(doc_id)
            if owners is None:
                continue
            owners.discard(peer_id)
            if not owners:
                del self.doc_owners[doc_id]

        for neighbor_id in list(peer.connections):
            self.incoming_connections[neighbor_id].discard(peer_id)
        peer.connections.clear()

        incoming_sources = list(self.incoming_connections.pop(peer_id, set()))
        for source_peer_id in incoming_sources:
            if source_peer_id in self.active_peer_ids:
                self._rewire_connection_away_from(source_peer_id, peer_id)

    def activate_peer_with_docs(self, peer_id: int, doc_ids: list[str] | tuple[str, ...] | set[str] | None = None) -> None:
        peer = self.add_peer(peer_id)
        self._invalidate_availability_cache()
        ids_to_activate = list(doc_ids) if doc_ids is not None else list(peer.owned_docs)
        for doc_id in ids_to_activate:
            if doc_id not in self.doc_lookup:
                continue
            if doc_id not in peer.owned_docs:
                peer.add_owned_doc(doc_id, self.doc_lookup.get(doc_id))
            self.doc_owners[doc_id].add(peer_id)
        self._connect_new_active_peer(peer_id)

    def replace_peer(self, dropped_peer_id: int, replacement_peer_id: int) -> None:
        if dropped_peer_id not in self.active_peer_ids:
            return
        dropped_peer = self.peers[dropped_peer_id]
        replacement_peer = self.add_peer(replacement_peer_id)
        self._invalidate_availability_cache()
        replacement_peer.connections.clear()
        replacement_peer.clear_owned_docs()

        for doc_id, embedding in list(dropped_peer.owned_docs.items()):
            replacement_peer.add_owned_doc(doc_id, embedding)
            owners = self.doc_owners.get(doc_id)
            if owners is None:
                self.doc_owners[doc_id].add(replacement_peer_id)
                continue
            owners.discard(dropped_peer_id)
            owners.add(replacement_peer_id)

        self.deactivate_peer(dropped_peer_id)
        self._connect_new_active_peer(replacement_peer_id)

    def _best_replica_referrals(
        self,
        peer_id: int,
        query_embedding: np.ndarray,
        *,
        comparison_counts: VectorComparisonCounts | None = None,
    ) -> list[Referral]:
        if self.config.selection_mode == "random_walk":
            return []

        referrals: list[Referral] = []
        for neighbor_id in self.peers[peer_id].connections:
            if neighbor_id not in self.active_peer_ids:
                continue
            referral = self.peers[neighbor_id].best_owned_doc_referral(
                query_embedding,
                source="replica",
                comparison_counts=comparison_counts,
            )
            if referral is not None:
                referrals.append(referral)
        return referrals

    def seed_peer_docs(self, mapping: dict[int, list[str] | tuple[str, ...] | set[str]]) -> dict[str, int]:
        seeded_peer_count = 0
        seeded_doc_assignments = 0
        missing_doc_ids: set[str] = set()
        id_only_seed = self.config.selection_mode == "random_walk"

        for peer_id, doc_ids in mapping.items():
            peer = self.peers.get(peer_id)
            if peer is None:
                continue
            seeded_any = False
            for doc_id in doc_ids:
                if doc_id not in self.doc_lookup:
                    missing_doc_ids.add(doc_id)
                    continue
                if id_only_seed and peer.max_owned_docs <= 0:
                    # Random-walk probes only inspect owned-doc ids, never doc vectors.
                    # Avoid millions of memmap vector reads for sampled Amazon inventory.
                    peer.add_owned_doc_id(doc_id)
                else:
                    peer.add_owned_doc(doc_id, self.doc_lookup.get(doc_id))
                self.doc_owners[doc_id].add(peer_id)
                seeded_doc_assignments += 1
                seeded_any = True
            if seeded_any:
                seeded_peer_count += 1

        self._invalidate_availability_cache()
        self.build_advertisements()
        # Graph work spent loading the seeded docs (a build at graph_min_size docs,
        # then one upsert per further doc): startup cost, charged to no query.
        self.seeding_graph_comparisons = self._total_graph_maintenance()
        return {
            "seeded_peer_count": seeded_peer_count,
            "seeded_doc_assignments": seeded_doc_assignments,
            "seeded_missing_doc_count": len(missing_doc_ids),
        }

    def set_ownership_injection_schedule(
        self,
        injections: Iterable[OwnershipInjection | dict[str, object]],
    ) -> None:
        parsed: list[OwnershipInjection] = []
        for injection in injections:
            if isinstance(injection, OwnershipInjection):
                parsed.append(injection)
                continue
            parsed.append(
                OwnershipInjection(
                    event_index=int(injection["event_index"]),
                    peer_id=int(injection["peer_id"]),
                    doc_id=str(injection["doc_id"]),
                )
            )
        self._ownership_injections = sorted(
            parsed,
            key=lambda item: (item.event_index, item.peer_id, item.doc_id),
        )
        self._next_ownership_injection = 0

    def _apply_pending_ownership_injections(self, event_index: int) -> None:
        applied = False
        while self._next_ownership_injection < len(self._ownership_injections):
            injection = self._ownership_injections[self._next_ownership_injection]
            if injection.event_index > event_index:
                break
            self._next_ownership_injection += 1
            if injection.peer_id not in self.peers or injection.doc_id not in self.doc_lookup:
                continue
            peer = self.peers[injection.peer_id]
            evicted_doc_id = peer.add_owned_doc(injection.doc_id, self.doc_lookup.get(injection.doc_id))
            self.doc_owners[injection.doc_id].add(injection.peer_id)
            if evicted_doc_id is not None:
                remaining_owners = self.doc_owners.get(evicted_doc_id)
                if remaining_owners is not None:
                    remaining_owners.discard(injection.peer_id)
                    if not remaining_owners:
                        del self.doc_owners[evicted_doc_id]
            applied = True
        if applied:
            self._invalidate_availability_cache()

    def _store_clicked_doc(self, peer_id: int, doc_id: str) -> None:
        if doc_id not in self.doc_lookup:
            return
        embedding = self.doc_lookup.get(doc_id)
        owner_peer = self.peers[peer_id]
        evicted_doc_id = owner_peer.add_owned_doc(doc_id, embedding)
        self.doc_owners[doc_id].add(peer_id)
        self._invalidate_availability_cache()
        if evicted_doc_id is None:
            return
        remaining_owners = self.doc_owners.get(evicted_doc_id)
        if remaining_owners is None:
            return
        remaining_owners.discard(peer_id)
        if not remaining_owners:
            del self.doc_owners[evicted_doc_id]

    def _is_runtime_searchable(self, querier_id: int, doc_id: str) -> bool:
        owners = self.doc_owners.get(doc_id)
        return bool(
            owners
            and any(
                owner_id != querier_id and owner_id in self.active_peer_ids
                for owner_id in owners
            )
        )

    def _relevant_doc_ids_for_event(self, event: QueryEvent) -> frozenset[str]:
        if self.config.retrieval_mode != "multi_relevant":
            return frozenset({event.clicked_doc_id})
        return self.config.relevant_doc_ids_by_qid.get(event.qid, frozenset())

    def _available_relevant_doc_ids(self, relevant_doc_ids: frozenset[str]) -> frozenset[str]:
        return frozenset(
            doc_id
            for doc_id in relevant_doc_ids
            if any(owner in self.active_peer_ids for owner in self.doc_owners.get(doc_id, set()))
        )

    def _available_relevant_doc_ids_for_event(
        self,
        event: QueryEvent,
        relevant_doc_ids: frozenset[str],
    ) -> frozenset[str]:
        if self.config.retrieval_mode != "multi_relevant":
            return self._available_relevant_doc_ids(relevant_doc_ids)
        cached = self._available_relevant_doc_ids_cache.get(event.qid)
        if cached is not None:
            return cached
        available = self._available_relevant_doc_ids(relevant_doc_ids)
        self._available_relevant_doc_ids_cache[event.qid] = available
        return available

    def _query_peer(
        self,
        peer_id: int,
        *,
        query_embedding: np.ndarray,
        query_index: int,
        target_doc_id: str,
        original_peer_id: int,
        comparison_counts: VectorComparisonCounts,
        relevant_doc_ids: frozenset[str] | None = None,
    ) -> PeerResponse:
        if peer_id not in self.active_peer_ids:
            return PeerResponse(
                queried_peer_id=peer_id,
                found=False,
                found_doc_id=None,
                referrals=[],
            )
        replica_referrals = self._best_replica_referrals(
            peer_id,
            query_embedding,
            comparison_counts=comparison_counts,
        )
        allow_local_hit = peer_id != original_peer_id
        searches = allow_local_hit and self.config.local_hit_mode == "search"
        # The originating peer seeds the search from what this peer returned before.
        cache = self.peers[original_peer_id].start_key_cache if searches else None
        start_keys = (
            cache.start_keys(query_embedding, peer_id, comparison_counts=comparison_counts)
            if cache is not None
            else None
        )
        if cache is not None and comparison_counts is not None:
            comparison_counts.start_key_lookups += 1
            if start_keys:
                comparison_counts.start_key_hits += 1
                comparison_counts.start_keys_sent += len(start_keys)
        response = self.peers[peer_id].respond_to_query(
            query_embedding=query_embedding,
            query_index=query_index,
            target_doc_id=target_doc_id,
            original_peer_id=original_peer_id,
            referral_limit=self.config.referrals_per_response,
            similarity_threshold=self.config.similarity_threshold,
            resolve_query_embedding=self.query_lookup.get_by_index,
            replica_referrals=replica_referrals,
            allow_local_hit=allow_local_hit,
            use_routed_query_memory=self.config.routing_mode == "semantic_query_memory",
            comparison_counts=comparison_counts,
            relevant_doc_ids=relevant_doc_ids,
            local_search_k=self.config.local_search_k if searches else None,
            start_keys=start_keys,
        )
        if start_keys and comparison_counts is not None:
            comparison_counts.start_keys_in_results += len(
                set(start_keys).intersection(response.searched_doc_ids)
            )
        return response

    def _run_random_user_probe(
        self,
        *,
        querier_peer_id: int,
        target_doc_id: str,
        relevant_doc_ids: frozenset[str] | None = None,
    ) -> SearchResult:
        active_peer_ids, peer_index = self._active_peer_ids_array()
        total_active = int(active_peer_ids.size)
        if total_active <= 1 or self.config.max_cycles <= 0:
            return SearchResult(
                cycles_used=0,
                result_symbol="-",
                termination_reason="exhausted",
                queried_peer_ids=[],
                successful_peer_id=None,
                best_known_peer_id=None,
            )

        querier_idx = peer_index.get(querier_peer_id)
        if querier_idx is None:
            return SearchResult(
                cycles_used=0,
                result_symbol="-",
                termination_reason="exhausted",
                queried_peer_ids=[],
                successful_peer_id=None,
                best_known_peer_id=None,
            )

        sample_size = min(self.config.max_cycles, total_active - 1)
        sampled_indices = self.rng.choice(total_active - 1, size=sample_size, replace=False)
        sampled_indices = np.where(sampled_indices >= querier_idx, sampled_indices + 1, sampled_indices)
        sampled = active_peer_ids[sampled_indices]
        queried_peer_ids: list[int] = []
        retrieved: set[str] = set()
        contributing: set[int] = set()
        requests_until_first: int | None = None
        requests_by_retrieved_count: list[int] = []
        successful_peer_id: int | None = None
        for peer_id in (int(value) for value in sampled.tolist()):
            queried_peer_ids.append(peer_id)
            if relevant_doc_ids is not None:
                found_docs = relevant_doc_ids.intersection(self.peers[peer_id].owned_docs)
                if found_docs:
                    if requests_until_first is None:
                        requests_until_first = len(queried_peer_ids)
                    retrieved.update(found_docs)
                    record_retrieved_progress(
                        requests_by_retrieved_count, len(retrieved), len(queried_peer_ids)
                    )
                    contributing.add(peer_id)
                continue
            if successful_peer_id is None and self.peers[peer_id].has_doc(target_doc_id):
                successful_peer_id = peer_id
                requests_until_first = len(queried_peer_ids)
                if self.config.search_budget == "until_found":
                    return SearchResult(
                        cycles_used=len(queried_peer_ids),
                        result_symbol="+",
                        termination_reason="found",
                        queried_peer_ids=queried_peer_ids,
                        successful_peer_id=peer_id,
                        best_known_peer_id=peer_id,
                        requests_until_first_relevant=requests_until_first,
                    )

        termination_reason = "cap" if total_active - 1 > sample_size else "exhausted"
        if relevant_doc_ids is not None:
            return SearchResult(
                cycles_used=len(queried_peer_ids),
                result_symbol="+" if retrieved else "-",
                termination_reason=termination_reason,
                queried_peer_ids=queried_peer_ids,
                successful_peer_id=None,
                best_known_peer_id=None,
                retrieved_relevant_doc_ids=tuple(sorted(retrieved)),
                contributing_peer_ids=tuple(sorted(contributing)),
                requests_until_first_relevant=requests_until_first,
                requests_by_retrieved_count=tuple(requests_by_retrieved_count),
            )
        return SearchResult(
            cycles_used=len(queried_peer_ids),
            result_symbol="+" if successful_peer_id is not None else "-",
            termination_reason=termination_reason,
            queried_peer_ids=queried_peer_ids,
            successful_peer_id=successful_peer_id,
            best_known_peer_id=successful_peer_id,
            requests_until_first_relevant=requests_until_first,
        )

    def process_event(self, event: QueryEvent, metrics: MetricsTracker) -> None:
        if self._bucket_lookups:
            if self._events_seen and self._events_seen % max(1, self.config.metrics_window) == 0:
                self._snapshot_bucket_windows()
            self._events_seen += 1
        self._apply_pending_ownership_injections(event.event_index)
        if event.user_id not in self.active_peer_ids:
            metrics.note_skipped_query("inactive_peer")
            return

        requires_query_embedding = self.config.selection_mode != "random_walk"
        is_multi_relevant = self.config.retrieval_mode == "multi_relevant"
        relevant_doc_ids = self._relevant_doc_ids_for_event(event)
        available_relevant_doc_ids = self._available_relevant_doc_ids_for_event(
            event, relevant_doc_ids
        )
        if is_multi_relevant and not available_relevant_doc_ids:
            metrics.note_skipped_query("non_searchable")
            return
        use_runtime_searchability = (
            self.config.scenario in RUNTIME_SEARCHABLE_SCENARIOS
            or self.config.churn_mode != "none"
            or is_multi_relevant
        )
        if use_runtime_searchability:
            if (
                not is_multi_relevant
                and self.config.scenario in RUNTIME_SEARCHABLE_SCENARIOS
                and self.peers[event.user_id].has_doc(event.clicked_doc_id)
            ):
                metrics.note_skipped_query("local_held")
                self._store_clicked_doc(event.user_id, event.clicked_doc_id)
                return

            if requires_query_embedding and event.query_text not in self.query_lookup:
                metrics.note_skipped_query("missing_query_embedding")
                return

            if not is_multi_relevant and not self._is_runtime_searchable(
                event.user_id, event.clicked_doc_id
            ):
                metrics.note_skipped_query("non_searchable")
                return
        elif not event.searchable:
            metrics.note_skipped_query("non_searchable")
            return

        if requires_query_embedding and event.query_text not in self.query_lookup:
            metrics.note_skipped_query("missing_query_embedding")
            return

        if (
            self.config.scenario == "empty_start_chronological"
            and self.peers[event.user_id].has_doc(event.clicked_doc_id)
        ):
            metrics.note_skipped_query("local_held")
            self._store_clicked_doc(event.user_id, event.clicked_doc_id)
            return

        comparison_counts = VectorComparisonCounts()
        search_started_at = time.perf_counter() if self.config.profile_search else 0.0
        ranked_holders = None
        if self.config.selection_mode == "random_walk":
            search_result = self._run_random_user_probe(
                querier_peer_id=event.user_id,
                target_doc_id=event.clicked_doc_id,
                relevant_doc_ids=available_relevant_doc_ids if is_multi_relevant else None,
            )
        else:
            query_index = self.query_lookup.index_of(event.query_text)
            query_embedding = self.query_lookup.get_by_index(query_index)
            ranked_holders = self._ranked_relevant_holders(
                event,
                query_embedding,
                relevant_doc_ids=relevant_doc_ids if is_multi_relevant else (event.clicked_doc_id,),
                searchable_doc_ids=(
                    available_relevant_doc_ids if is_multi_relevant else (event.clicked_doc_id,)
                ),
            )
            walk = ReferralWalk(comparison_counts, self.referral_traffic, ranked_holders)

            def query_peer(peer_id: int) -> PeerResponse:
                response = self._query_peer(
                    peer_id,
                    query_embedding=query_embedding,
                    query_index=query_index,
                    target_doc_id=event.clicked_doc_id,
                    original_peer_id=event.user_id,
                    comparison_counts=comparison_counts,
                    relevant_doc_ids=available_relevant_doc_ids if is_multi_relevant else None,
                )
                walk.observe(peer_id, response.referrals)
                return response

            if is_multi_relevant and self.config.search_mode == "fanout":
                search_result = run_fanout_multi_relevant_search(
                    querier_peer_id=event.user_id,
                    max_cycles=self.config.max_cycles,
                    fanout=self.config.fanout,
                    query_peer=query_peer,
                )
            elif is_multi_relevant:
                search_result = run_best_first_multi_relevant_search(
                    querier_peer_id=event.user_id,
                    max_cycles=self.config.max_cycles,
                    query_peer=query_peer,
                )
            elif self.config.search_mode == "fanout":
                search_result = run_fanout_search(
                    querier_peer_id=event.user_id,
                    target_doc_id=event.clicked_doc_id,
                    max_cycles=self.config.max_cycles,
                    fanout=self.config.fanout,
                    query_peer=query_peer,
                    stop_on_found=self.config.search_budget == "until_found",
                )
            else:
                search_result = run_best_first_search(
                    querier_peer_id=event.user_id,
                    target_doc_id=event.clicked_doc_id,
                    max_cycles=self.config.max_cycles,
                    query_peer=query_peer,
                    stop_on_found=self.config.search_budget == "until_found",
                )
            start_key_cache = self.peers[event.user_id].start_key_cache
            if self.config.local_hit_mode == "search" and start_key_cache is not None:
                # Only the query's final results, not every peer's response.
                start_key_cache.record(query_embedding, search_result.ranked_results)
        if self.config.profile_search:
            elapsed = time.perf_counter() - search_started_at
            self.search_profile["executed_queries"] += 1
            self.search_profile["total_search_seconds"] += elapsed
            self.search_profile["max_search_seconds"] = max(
                self.search_profile["max_search_seconds"],
                elapsed,
            )
        # Before the found doc is stored below, which would make the querier a holder.
        note_holder_coverage(
            comparison_counts,
            holder_peer_ids=self._relevant_holder_peer_ids(
                event.user_id,
                available_relevant_doc_ids if is_multi_relevant else (event.clicked_doc_id,),
            ),
            queried_peer_ids=search_result.queried_peer_ids,
            ranked_holders=ranked_holders,
        )
        graph_update_comparisons = 0
        if not is_multi_relevant and search_result.result_symbol == "+":
            # Successful retrieval is the only path by which a queried doc spreads.
            # Stored before logging so the graph work it causes is charged to this
            # query; it does not depend on the overlay update below.
            querier_index = self.peers[event.user_id].owned_doc_catalog
            before = querier_index.maintenance_comparisons
            self._store_clicked_doc(event.user_id, event.clicked_doc_id)
            graph_update_comparisons = querier_index.maintenance_comparisons - before

        metrics.log_query(
            QueryLog(
                event_index=event.event_index,
                query_id=event.qid,
                querier_peer_id=event.user_id,
                clicked_doc_id=event.clicked_doc_id,
                cycles_used=search_result.cycles_used,
                result=search_result.result_symbol,
                termination_reason=search_result.termination_reason,
                doc_vector_comparisons=comparison_counts.doc_vector_comparisons,
                local_doc_vector_comparisons=comparison_counts.local_doc_vector_comparisons,
                neighbor_doc_vector_comparisons=(
                    comparison_counts.neighbor_doc_vector_comparisons
                ),
                routed_query_memory_comparisons=(
                    comparison_counts.routed_query_memory_comparisons
                ),
                start_key_cache_comparisons=comparison_counts.start_key_cache_comparisons,
                total_vector_comparisons=comparison_counts.total_vector_comparisons,
                routed_query_memory_hash_dot_products=(
                    comparison_counts.routed_query_memory_hash_dot_products
                ),
                start_key_cache_hash_dot_products=(
                    comparison_counts.start_key_cache_hash_dot_products
                ),
                document_index_hash_dot_products=(
                    comparison_counts.document_index_hash_dot_products
                ),
                total_hash_dot_products=comparison_counts.total_hash_dot_products,
                graph_update_comparisons=graph_update_comparisons,
                **{name: getattr(comparison_counts, name) for name in USAGE_FIELDS},
                **{name: getattr(comparison_counts, name) for name in CONCENTRATION_FIELDS},
                **{name: list(getattr(comparison_counts, name)) for name in RANK_FIELDS},
                relevant_doc_count=len(relevant_doc_ids) if is_multi_relevant else 0,
                available_relevant_doc_count=(
                    len(available_relevant_doc_ids) if is_multi_relevant else 0
                ),
                retrieved_relevant_doc_count=(
                    len(search_result.retrieved_relevant_doc_ids) if is_multi_relevant else 0
                ),
                query_retrieval_recall=(
                    len(search_result.retrieved_relevant_doc_ids) / len(available_relevant_doc_ids)
                    if is_multi_relevant and available_relevant_doc_ids
                    else 0.0
                ),
                # Single target: peers queried until the target was found.
                requests_until_first_relevant=search_result.requests_until_first_relevant,
                requests_until_half_relevant=(
                    requests_until_retrieved(
                        search_result, max(1, len(available_relevant_doc_ids) // 2)
                    )
                    if is_multi_relevant
                    else None
                ),
                requests_until_all_relevant=(
                    requests_until_retrieved(search_result, len(available_relevant_doc_ids))
                    if is_multi_relevant
                    else None
                ),
            )
        )
        if metrics.window_executed == 0:
            # log_query just closed a metrics window: close the referral window with it.
            self.referral_traffic.snapshot(
                window_index=len(metrics.windows) - 1, population=len(self.active_peer_ids)
            )
        connect_peer_id = None
        if self.config.selection_mode != "random_walk":
            connect_peer_id = (
                search_result.best_contributing_peer_id
                if is_multi_relevant
                else search_result.successful_peer_id
            )
            if not is_multi_relevant:
                connect_peer_id = connect_peer_id or search_result.best_known_peer_id
        if (
            self.config.topology_mode == "forming_new_connections"
            and connect_peer_id is not None
            and connect_peer_id != event.user_id
        ):
            self.add_connection(event.user_id, connect_peer_id)


# Backward-compatible import name for existing Slurm scripts, tests, and notebooks.
LowCoordSemanticDHTNetwork = ZeroRAGNetwork
