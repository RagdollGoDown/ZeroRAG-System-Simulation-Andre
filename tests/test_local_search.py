from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import DocumentCatalog, Peer, VectorComparisonCounts

DIM = 16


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

    def test_config_rejects_unsupported_search_settings(self) -> None:
        for kwargs in (
            {"local_hit_mode": "nearest"},
            {"local_search_k": 0},
            {"local_hit_mode": "search", "execution_mode": "epoch_parallel"},
            {"local_hit_mode": "search", "selection_mode": "random_walk"},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                SimulationConfig(**kwargs)

    def test_id_mode_never_searches(self) -> None:
        network = self.make_network()

        response, counts = self.query_peer(network, self.HOLDER, self.ranking[-1])
        self.assertTrue(response.found)
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual(counts.local_doc_vector_comparisons, 20)

    def test_search_mode_uses_local_search_k(self) -> None:
        network = self.make_network(local_hit_mode="search", local_search_k=3)

        response, _ = self.query_peer(network, self.HOLDER, self.ranking[0])
        self.assertEqual(list(response.searched_doc_ids), self.ranking[:3])
        self.assertTrue(response.found)
        missed, _ = self.query_peer(network, self.HOLDER, self.ranking[-1])
        self.assertFalse(missed.found)

    def test_origin_querying_itself_does_not_search(self) -> None:
        network = self.make_network(local_hit_mode="search")

        response, counts = self.query_peer(network, self.ORIGIN, self.ranking[0])
        self.assertEqual(response.searched_doc_ids, ())
        self.assertEqual(counts.local_doc_vector_comparisons, 0)


if __name__ == "__main__":
    unittest.main()
