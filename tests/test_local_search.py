from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import QueryEvent
from src.metrics import MetricsTracker
from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import DocumentCatalog, Peer, VectorComparisonCounts

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16
GRAPH_MIN_SIZE = 64


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _fill(index, vectors: np.ndarray) -> None:
    for row, vector in enumerate(vectors):
        index.upsert(f"doc_{row}", vector)


def _brute_force_ids(vectors: np.ndarray, query: np.ndarray, k: int) -> list[str]:
    order = np.argsort(-(vectors @ query), kind="stable")[:k]
    return [f"doc_{row}" for row in order]


def _top_k(index, query: np.ndarray, k: int, **kwargs):
    counts = VectorComparisonCounts()
    results = index.top_k(query, k=k, comparison_counts=counts, **kwargs)
    return results, counts


class DocumentCatalogTopKTests(unittest.TestCase):
    def test_matches_brute_force_ranking(self) -> None:
        rng = np.random.default_rng(0)
        vectors = _unit_rows(rng, 50)
        catalog = DocumentCatalog()
        _fill(catalog, vectors)

        for query in _unit_rows(rng, 5):
            results, counts = _top_k(catalog, query, 10)
            self.assertEqual([doc_id for doc_id, _ in results], _brute_force_ids(vectors, query, 10))
            row = int(results[0][0].removeprefix("doc_"))
            self.assertAlmostEqual(results[0][1], float(vectors[row] @ query), places=5)
            self.assertEqual(counts.local_doc_vector_comparisons, 50)
            self.assertEqual(counts.neighbor_doc_vector_comparisons, 0)

    def test_k_larger_than_size_returns_every_doc(self) -> None:
        rng = np.random.default_rng(1)
        catalog = DocumentCatalog()
        _fill(catalog, _unit_rows(rng, 3))

        results, _ = _top_k(catalog, _unit_rows(rng, 1)[0], 10)
        self.assertEqual(len(results), 3)

    def test_empty_catalog_returns_nothing(self) -> None:
        results, counts = _top_k(DocumentCatalog(), np.ones(DIM, dtype=np.float32), 5)
        self.assertEqual(results, [])
        self.assertEqual(counts.local_doc_vector_comparisons, 0)

    def test_rejects_non_positive_k(self) -> None:
        with self.assertRaises(ValueError):
            DocumentCatalog().top_k(np.ones(DIM, dtype=np.float32), k=0)


@unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
class CatapultGraphTopKTests(unittest.TestCase):
    def make_index(self, **kwargs):
        from src.catapult_document_index import CatapultGraphDocumentIndex

        return CatapultGraphDocumentIndex(graph_min_size=GRAPH_MIN_SIZE, **kwargs)

    def test_small_index_matches_exact_scan(self) -> None:
        rng = np.random.default_rng(2)
        vectors = _unit_rows(rng, GRAPH_MIN_SIZE - 1)
        index = self.make_index()
        catalog = DocumentCatalog()
        _fill(index, vectors)
        _fill(catalog, vectors)
        self.assertIsNone(index.graph)

        query = _unit_rows(rng, 1)[0]
        self.assertEqual(
            _top_k(index, query, 5, start_keys=["doc_0"]),
            _top_k(catalog, query, 5),
        )

    def test_graph_finds_brute_force_top_k(self) -> None:
        rng = np.random.default_rng(3)
        vectors = _unit_rows(rng, 300)
        index = self.make_index()
        _fill(index, vectors)
        self.assertIsNotNone(index.graph)

        for query in _unit_rows(rng, 5):
            results, counts = _top_k(index, query, 5)
            self.assertEqual([doc_id for doc_id, _ in results], _brute_force_ids(vectors, query, 5))
            row = int(results[0][0].removeprefix("doc_"))
            self.assertAlmostEqual(results[0][1], float(vectors[row] @ query), places=4)
            self.assertGreater(counts.local_doc_vector_comparisons, 0)
            self.assertEqual(counts.neighbor_doc_vector_comparisons, 0)

    def test_k_above_beam_width_widens_the_beam(self) -> None:
        rng = np.random.default_rng(4)
        index = self.make_index(search_beam_width=4)
        _fill(index, _unit_rows(rng, 100))

        results, _ = _top_k(index, _unit_rows(rng, 1)[0], 20)
        self.assertEqual(len(results), 20)

    def test_start_key_leads_search_to_its_doc(self) -> None:
        rng = np.random.default_rng(5)
        vectors = _unit_rows(rng, 200)
        index = self.make_index(search_beam_width=1)
        _fill(index, vectors)

        for row in range(0, len(vectors), 20):
            results, _ = _top_k(index, vectors[row], 1, start_keys=[f"doc_{row}"])
            self.assertEqual(results[0][0], f"doc_{row}")


def _make_peer(vectors: np.ndarray, **kwargs) -> Peer:
    peer = Peer(peer_id=1, **kwargs)
    for row, vector in enumerate(vectors):
        peer.add_owned_doc(f"doc_{row}", vector)
    return peer


def _respond(peer: Peer, query: np.ndarray, target_doc_id: str, **kwargs):
    counts = VectorComparisonCounts()
    response = peer.compute_query_response(
        query_embedding=query,
        query_index=0,
        target_doc_id=target_doc_id,
        original_peer_id=0,
        referral_limit=3,
        similarity_threshold=0.0,
        resolve_query_embedding=lambda _: query,
        use_routed_query_memory=False,
        comparison_counts=counts,
        **kwargs,
    ).response
    return response, counts


class PeerLocalSearchResponseTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(6)
        self.vectors = _unit_rows(rng, 30)
        self.query = _unit_rows(rng, 1)[0]
        self.ranking = _brute_force_ids(self.vectors, self.query, 30)
        self.peer = _make_peer(self.vectors)

    def test_id_check_is_unchanged_without_local_search_k(self) -> None:
        response, counts = _respond(self.peer, self.query, self.ranking[-1])
        self.assertTrue(response.found)
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual(counts.local_doc_vector_comparisons, 30)

    def test_search_returns_top_k_and_counts_once(self) -> None:
        response, counts = _respond(self.peer, self.query, self.ranking[0], local_search_k=5)
        self.assertEqual(list(response.searched_doc_ids), self.ranking[:5])
        self.assertTrue(response.found)
        self.assertEqual(response.found_doc_id, self.ranking[0])
        self.assertEqual(counts.local_doc_vector_comparisons, 30)

    def test_owned_doc_outside_top_k_is_not_a_hit(self) -> None:
        response, _ = _respond(self.peer, self.query, self.ranking[-1], local_search_k=5)
        self.assertFalse(response.found)
        self.assertIsNone(response.found_doc_id)

    def test_relevant_docs_are_limited_to_searched_docs(self) -> None:
        relevant = frozenset({self.ranking[1], self.ranking[-1]})
        response, _ = _respond(
            self.peer, self.query, self.ranking[1], local_search_k=5, relevant_doc_ids=relevant
        )
        self.assertEqual(response.found_relevant_doc_ids, (self.ranking[1],))

    def test_originating_peer_does_not_search(self) -> None:
        response, counts = _respond(
            self.peer, self.query, self.ranking[0], local_search_k=5, allow_local_hit=False
        )
        self.assertFalse(response.found)
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual(counts.local_doc_vector_comparisons, 0)

    @unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
    def test_start_keys_reach_the_document_index(self) -> None:
        from src.catapult_document_index import CatapultGraphDocumentIndex

        vectors = _unit_rows(np.random.default_rng(7), 200)
        peer = _make_peer(
            vectors,
            owned_doc_catalog=CatapultGraphDocumentIndex(
                graph_min_size=GRAPH_MIN_SIZE, search_beam_width=1
            ),
        )
        for row in range(0, len(vectors), 20):
            response, _ = _respond(
                peer, vectors[row], f"doc_{row}", local_search_k=1, start_keys=[f"doc_{row}"]
            )
            self.assertEqual(response.searched_doc_ids, (f"doc_{row}",))
            self.assertTrue(response.found)


class _StartKeyRecordingCatalog(DocumentCatalog):
    def __init__(self) -> None:
        super().__init__()
        self.start_keys_seen: list[list[str] | None] = []

    def top_k(self, query_embedding, *, k, start_keys=None, comparison_counts=None):
        self.start_keys_seen.append(start_keys)
        return super().top_k(
            query_embedding, k=k, start_keys=start_keys, comparison_counts=comparison_counts
        )


class _RecordingStartKeyCache:
    def __init__(self, start_keys: list[str] | None) -> None:
        self._start_keys = start_keys
        self.lookups: list[tuple[np.ndarray, int]] = []
        self.records: list[tuple[np.ndarray, list[tuple[int, str]]]] = []

    def start_keys(
        self, query_embedding: np.ndarray, peer_id: int, *, comparison_counts=None
    ) -> list[str] | None:
        self.lookups.append((query_embedding, peer_id))
        return self._start_keys

    def record(self, query_embedding: np.ndarray, results: list[tuple[int, str]]) -> None:
        self.records.append((query_embedding, list(results)))


class NetworkLocalSearchTests(unittest.TestCase):
    ORIGIN = 1
    HOLDER = 2

    def setUp(self) -> None:
        rng = np.random.default_rng(8)
        self.doc_vectors = _unit_rows(rng, 20)
        self.query = _unit_rows(rng, 1)[0]
        self.ranking = _brute_force_ids(self.doc_vectors, self.query, 20)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        temp_path = Path(temp_dir.name)
        np.save(temp_path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(temp_path / "query_embeddings.npy", self.query[None, :])
        np.save(temp_path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(20)], dtype=str))
        np.save(temp_path / "doc_embeddings.npy", self.doc_vectors)
        self.query_lookup = EmbeddingLookup(
            keys_path=temp_path / "query_keys.npy",
            embeddings_path=temp_path / "query_embeddings.npy",
        )
        self.doc_lookup = EmbeddingLookup(
            keys_path=temp_path / "doc_keys.npy",
            embeddings_path=temp_path / "doc_embeddings.npy",
        )

    def make_network(self, **config_kwargs) -> ZeroRAGNetwork:
        network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(**config_kwargs),
        )
        network.peers[self.HOLDER].owned_doc_catalog = _StartKeyRecordingCatalog()
        network.seed_peer_docs({self.HOLDER: [f"doc_{row}" for row in range(20)]})
        return network

    def query_peer(self, network: ZeroRAGNetwork, peer_id: int, target_doc_id: str):
        counts = VectorComparisonCounts()
        response = network._query_peer(
            peer_id,
            query_embedding=self.query,
            query_index=0,
            target_doc_id=target_doc_id,
            original_peer_id=self.ORIGIN,
            comparison_counts=counts,
        )
        return response, counts

    def run_query(self, network: ZeroRAGNetwork, event_index: int = 0) -> None:
        """Run one full search from ORIGIN, which reaches HOLDER through its link.

        Each event targets a different doc: a found target is stored at ORIGIN,
        so the same target again would be skipped as ``local_held``.
        """
        network.add_connection(self.ORIGIN, self.HOLDER)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        metrics = MetricsTracker(output_dir=temp_dir.name, window_size=10)
        network.process_event(
            QueryEvent(
                event_index=event_index,
                qid=0,
                user_id=self.ORIGIN,
                timestamp=None,
                day=None,
                query_text="q_0",
                clicked_doc_id=self.ranking[event_index],
                candidate_doc_ids=(),
                searchable=True,
            ),
            metrics,
        )
        metrics.finalize()

    def give_origin_cache(self, network: ZeroRAGNetwork, start_keys: list[str] | None):
        cache = _RecordingStartKeyCache(start_keys)
        network.peers[self.ORIGIN].start_key_cache = cache
        return cache

    def test_config_rejects_unsupported_search_settings(self) -> None:
        for kwargs in (
            {"local_hit_mode": "nearest"},
            {"local_search_k": 0},
            {"local_hit_mode": "search", "execution_mode": "epoch_parallel"},
            {"local_hit_mode": "search", "selection_mode": "random_walk"},
            {"local_hit_mode": "search", "start_key_cache": "linear"},
            {"start_key_cache": "catapult_buckets"},
            {"local_hit_mode": "search", "start_key_record_k": 0},
            {"local_hit_mode": "search", "start_key_max_keys": 0},
            {"graph_beam_width": 0},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                SimulationConfig(**kwargs)

    def test_id_mode_never_searches_or_uses_the_cache(self) -> None:
        network = self.make_network()
        cache = self.give_origin_cache(network, ["doc_0"])

        response, counts = self.query_peer(network, self.HOLDER, self.ranking[-1])
        self.assertTrue(response.found)
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual(counts.local_doc_vector_comparisons, 20)
        self.assertEqual(network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen, [])
        self.assertEqual((cache.lookups, cache.records), ([], []))

    def test_search_mode_uses_local_search_k(self) -> None:
        network = self.make_network(local_hit_mode="search", local_search_k=3)

        response, _ = self.query_peer(network, self.HOLDER, self.ranking[0])
        self.assertEqual(list(response.searched_doc_ids), self.ranking[:3])
        self.assertTrue(response.found)
        missed, _ = self.query_peer(network, self.HOLDER, self.ranking[-1])
        self.assertFalse(missed.found)

    def test_origin_cache_supplies_start_keys_and_hop_returns_similarities(self) -> None:
        network = self.make_network(local_hit_mode="search", local_search_k=3)
        cache = self.give_origin_cache(network, ["doc_5"])

        response, _ = self.query_peer(network, self.HOLDER, self.ranking[0])
        self.assertEqual(network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen, [["doc_5"]])
        [(query, peer_id)] = cache.lookups
        self.assertEqual(peer_id, self.HOLDER)
        np.testing.assert_array_equal(query, self.query)
        self.assertEqual(list(response.searched_doc_ids), self.ranking[:3])
        expected = [
            float(np.dot(self.query, self.doc_vectors[int(doc_id.split("_")[1])]))
            for doc_id in self.ranking[:3]
        ]
        np.testing.assert_allclose(
            response.searched_doc_similarities, expected, rtol=1e-5
        )
        # A single hop records nothing; the search records once at the end.
        self.assertEqual(cache.records, [])

    def test_search_records_its_final_results_once(self) -> None:
        network = self.make_network(
            local_hit_mode="search", local_search_k=3, similarity_threshold=-1.0
        )
        cache = self.give_origin_cache(network, None)

        self.run_query(network)
        [(query, results)] = cache.records
        np.testing.assert_array_equal(query, self.query)
        self.assertEqual(results, [(self.HOLDER, doc_id) for doc_id in self.ranking[:3]])

    def test_queried_peer_cache_is_not_used(self) -> None:
        network = self.make_network(local_hit_mode="search")
        holder_cache = _RecordingStartKeyCache(["doc_5"])
        network.peers[self.HOLDER].start_key_cache = holder_cache

        self.query_peer(network, self.HOLDER, self.ranking[0])
        self.assertEqual(network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen, [None])
        self.assertEqual((holder_cache.lookups, holder_cache.records), ([], []))

    def test_origin_querying_itself_skips_its_cache(self) -> None:
        network = self.make_network(local_hit_mode="search")
        cache = self.give_origin_cache(network, ["doc_5"])

        response, _ = self.query_peer(network, self.ORIGIN, self.ranking[0])
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual((cache.lookups, cache.records), ([], []))

    def test_search_without_cache_starts_from_nothing(self) -> None:
        network = self.make_network(local_hit_mode="search")

        self.query_peer(network, self.HOLDER, self.ranking[0])
        self.assertEqual(network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen, [None])

    @unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
    def test_graph_beam_width_reaches_every_graph_index(self) -> None:
        network = self.make_network(document_index="vamana", graph_beam_width=4)

        self.assertEqual(network.peers[self.ORIGIN].owned_doc_catalog.search_beam_width, 4)
        self.assertEqual(network._new_document_index().search_beam_width, 4)

    @unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
    def test_catapult_cache_sends_previous_results_as_start_keys(self) -> None:
        from src.catapult_start_key_cache import CatapultStartKeyCache

        network = self.make_network(
            local_hit_mode="search",
            local_search_k=3,
            start_key_cache="catapult_buckets",
            start_key_record_k=2,
            similarity_threshold=-1.0,
        )
        self.assertTrue(
            all(isinstance(peer.start_key_cache, CatapultStartKeyCache) for peer in network.peers.values())
        )

        self.run_query(network, event_index=0)
        self.run_query(network, event_index=1)
        first, second = network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen
        self.assertIsNone(first)
        self.assertEqual(sorted(second), sorted(self.ranking[:2]))
        self.assertEqual(network.peers[self.HOLDER].start_key_cache.entries, [])

    def test_per_peer_cache_sends_previous_results_as_start_keys(self) -> None:
        from src.per_peer_start_key_cache import PerPeerStartKeyCache

        network = self.make_network(
            local_hit_mode="search",
            local_search_k=3,
            start_key_cache="per_peer",
            start_key_record_k=2,
            similarity_threshold=-1.0,
        )
        self.assertTrue(
            all(isinstance(peer.start_key_cache, PerPeerStartKeyCache) for peer in network.peers.values())
        )

        self.run_query(network, event_index=0)
        self.run_query(network, event_index=1)
        first, second = network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen
        self.assertIsNone(first)
        self.assertEqual(second, self.ranking[:2])
        self.assertEqual(network.peers[self.HOLDER].start_key_cache.entries, [])

    def test_per_peer_nearest_cache_scores_stored_docs_against_the_query(self) -> None:
        from src.per_peer_start_key_cache import NearestPerPeerStartKeyCache

        network = self.make_network(
            local_hit_mode="search",
            local_search_k=3,
            start_key_cache="per_peer_nearest",
            start_key_record_k=3,
            start_key_max_keys=1,
            similarity_threshold=-1.0,
        )
        cache = network.peers[self.ORIGIN].start_key_cache
        self.assertIsInstance(cache, NearestPerPeerStartKeyCache)

        self.run_query(network, event_index=0)
        _, counts = self.query_peer(network, self.HOLDER, self.ranking[0])
        # Recorded closest first, so the newest doc is ranking[0], also the closest.
        self.assertEqual(network.peers[self.HOLDER].owned_doc_catalog.start_keys_seen[-1], self.ranking[:1])
        self.assertEqual(counts.start_key_cache_comparisons, 3)


if __name__ == "__main__":
    unittest.main()
