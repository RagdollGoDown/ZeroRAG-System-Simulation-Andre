from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.network import SimulationConfig
from src.peer import DocumentCatalog, VectorComparisonCounts

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16
GRAPH_MIN_SIZE = 64


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


@unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
class CatapultGraphDocumentIndexTests(unittest.TestCase):
    def make_index(self, **kwargs):
        from src.catapult_document_index import CatapultGraphDocumentIndex

        return CatapultGraphDocumentIndex(graph_min_size=GRAPH_MIN_SIZE, **kwargs)

    def fill(self, index, vectors: np.ndarray) -> None:
        for row, vector in enumerate(vectors):
            index.upsert(f"doc_{row}", vector)

    def lookup(self, index, query: np.ndarray, **kwargs):
        counts = VectorComparisonCounts()
        referral = index.best_referral(
            peer_id=7,
            query_embedding=query,
            source="neighbor_doc",
            comparison_counts=counts,
            **kwargs,
        )
        return referral, counts.neighbor_doc_vector_comparisons

    def test_small_index_matches_exact_scan(self) -> None:
        rng = np.random.default_rng(0)
        vectors = _unit_rows(rng, GRAPH_MIN_SIZE - 1)
        index = self.make_index()
        catalog = DocumentCatalog()
        self.fill(index, vectors)
        self.fill(catalog, vectors)
        self.assertIsNone(index.graph)

        for query in _unit_rows(rng, 10):
            referral, comparisons = self.lookup(index, query)
            expected, expected_comparisons = self.lookup(catalog, query)
            self.assertEqual(referral, expected)
            self.assertEqual(comparisons, expected_comparisons)

    def test_empty_index_has_no_referral(self) -> None:
        referral, comparisons = self.lookup(self.make_index(), np.ones(DIM, dtype=np.float32))
        self.assertIsNone(referral)
        self.assertEqual(comparisons, 0)

    def test_graph_is_built_at_min_size_and_finds_stored_docs(self) -> None:
        rng = np.random.default_rng(1)
        vectors = _unit_rows(rng, 300)
        index = self.make_index()
        self.fill(index, vectors[: GRAPH_MIN_SIZE - 1])
        self.assertIsNone(index.graph)
        index.upsert(f"doc_{GRAPH_MIN_SIZE - 1}", vectors[GRAPH_MIN_SIZE - 1])
        self.assertIsNotNone(index.graph)
        self.assertEqual(index.size, GRAPH_MIN_SIZE)

        for row in range(GRAPH_MIN_SIZE, len(vectors)):
            index.upsert(f"doc_{row}", vectors[row])
        self.assertEqual(index.size, len(vectors))

        for row in range(0, len(vectors), 10):
            referral, comparisons = self.lookup(index, vectors[row])
            self.assertEqual(referral.closest_doc_id, f"doc_{row}")
            self.assertEqual(referral.peer_id, 7)
            self.assertEqual(referral.source, "neighbor_doc")
            self.assertAlmostEqual(referral.similarity, 1.0, places=4)
            self.assertGreater(comparisons, 0)

    def test_similarity_is_dot_product_for_unit_vectors(self) -> None:
        rng = np.random.default_rng(2)
        vectors = _unit_rows(rng, 100)
        index = self.make_index()
        self.fill(index, vectors)
        query = _unit_rows(rng, 1)[0]

        referral, _ = self.lookup(index, query)
        row = int(referral.closest_doc_id.removeprefix("doc_"))
        self.assertAlmostEqual(referral.similarity, float(vectors[row] @ query), places=4)

    def test_removed_docs_are_not_returned_and_deletes_consolidate(self) -> None:
        rng = np.random.default_rng(3)
        vectors = _unit_rows(rng, 100)
        index = self.make_index()
        self.fill(index, vectors)

        index.remove("doc_5")
        self.assertEqual(index.size, 99)
        self.assertEqual(index.graph.pending_deletes, 1)
        referral, _ = self.lookup(index, vectors[5])
        self.assertNotEqual(referral.closest_doc_id, "doc_5")

        # 20% of the live documents: consolidation runs on the first delete past it.
        for row in range(6, 21):
            index.remove(f"doc_{row}")
        self.assertEqual(index.graph.pending_deletes, 16)
        index.remove("doc_21")
        self.assertEqual(index.graph.pending_deletes, 0)
        self.assertEqual(index.size, 83)
        referral, _ = self.lookup(index, vectors[50])
        self.assertEqual(referral.closest_doc_id, "doc_50")

    def test_upsert_replaces_vector(self) -> None:
        rng = np.random.default_rng(4)
        vectors = _unit_rows(rng, 100)
        index = self.make_index()
        self.fill(index, vectors)

        index.upsert("doc_0", vectors[1])
        self.assertEqual(index.size, 100)
        referral, _ = self.lookup(index, vectors[0])
        self.assertNotEqual(referral.closest_doc_id, "doc_0")

    def test_clear_returns_to_exact_scan(self) -> None:
        rng = np.random.default_rng(5)
        index = self.make_index()
        self.fill(index, _unit_rows(rng, 100))
        index.clear()
        self.assertIsNone(index.graph)
        self.assertEqual(index.size, 0)

    def test_catapults_are_used_by_repeated_queries(self) -> None:
        rng = np.random.default_rng(6)
        vectors = _unit_rows(rng, 200)
        index = self.make_index(catapults_enabled=True)
        self.fill(index, vectors)

        self.lookup(index, vectors[3])
        self.lookup(index, vectors[3])
        self.assertEqual(index.graph.search_stats.searches_with_catapults, 1)

    def test_catapult_graph_charges_one_hash_per_search(self) -> None:
        rng = np.random.default_rng(8)
        vectors = _unit_rows(rng, 200)
        queries = _unit_rows(rng, 3)
        for catapults_enabled, expected in ((True, 2 * 4), (False, 0)):
            index = self.make_index(catapults_enabled=catapults_enabled, num_hash=4)
            self.fill(index, vectors)
            counts = VectorComparisonCounts()
            index.best_referral(
                peer_id=7,
                query_embedding=queries[0],
                source="neighbor_doc",
                comparison_counts=counts,
            )
            index.top_k(queries[1], k=5, comparison_counts=counts)
            self.assertEqual(counts.document_index_hash_dot_products, expected)

    def test_exact_scan_charges_no_hash(self) -> None:
        rng = np.random.default_rng(9)
        index = self.make_index(catapults_enabled=True)
        self.fill(index, _unit_rows(rng, GRAPH_MIN_SIZE - 1))
        counts = VectorComparisonCounts()
        index.top_k(_unit_rows(rng, 1)[0], k=5, comparison_counts=counts)
        self.assertEqual(counts.document_index_hash_dot_products, 0)

    def test_exact_scan_ignores_start_keys(self) -> None:
        rng = np.random.default_rng(7)
        vectors = _unit_rows(rng, GRAPH_MIN_SIZE - 1)
        index = self.make_index()
        self.fill(index, vectors)

        query = _unit_rows(rng, 1)[0]
        self.assertEqual(
            self.lookup(index, query, start_keys=["doc_0", "missing"]),
            self.lookup(index, query),
        )

    def test_no_start_keys_matches_plain_search(self) -> None:
        rng = np.random.default_rng(8)
        vectors = _unit_rows(rng, 200)
        index = self.make_index()
        self.fill(index, vectors)

        for query in _unit_rows(rng, 5):
            plain = self.lookup(index, query)
            self.assertEqual(self.lookup(index, query, start_keys=None), plain)
            self.assertEqual(self.lookup(index, query, start_keys=[]), plain)

    def test_start_key_leads_search_to_its_doc(self) -> None:
        rng = np.random.default_rng(9)
        vectors = _unit_rows(rng, 200)
        index = self.make_index(search_beam_width=1)
        self.fill(index, vectors)

        for row in range(0, len(vectors), 20):
            referral, _ = self.lookup(index, vectors[row], start_keys=[f"doc_{row}"])
            self.assertEqual(referral.closest_doc_id, f"doc_{row}")

    def test_unknown_and_removed_start_keys_are_skipped(self) -> None:
        rng = np.random.default_rng(10)
        vectors = _unit_rows(rng, 200)
        index = self.make_index()
        self.fill(index, vectors)
        index.remove("doc_5")

        referral, _ = self.lookup(index, vectors[5], start_keys=["doc_5", "missing"])
        self.assertNotEqual(referral.closest_doc_id, "doc_5")


class DocumentIndexConfigTests(unittest.TestCase):
    def test_rejects_unknown_document_index(self) -> None:
        with self.assertRaises(ValueError):
            SimulationConfig(document_index="hnsw")

    def test_rejects_catapults_with_epoch_parallel(self) -> None:
        with self.assertRaises(ValueError):
            SimulationConfig(document_index="vamana_catapults", execution_mode="epoch_parallel")
        SimulationConfig(document_index="vamana", execution_mode="epoch_parallel")


if __name__ == "__main__":
    unittest.main()
