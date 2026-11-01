from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


if __name__ == "__main__":
    unittest.main()
