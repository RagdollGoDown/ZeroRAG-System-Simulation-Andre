from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


if __name__ == "__main__":
    unittest.main()
