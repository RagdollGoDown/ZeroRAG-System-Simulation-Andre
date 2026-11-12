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
from src.peer import LinearRoutedQueryMemory, RoutedQuery

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16


def _routed(query_index: int, peer_id: int = 0) -> RoutedQuery:
    return RoutedQuery(
        query_index=query_index, original_peer_id=peer_id, forwarded_to_peer_id=None,
        clicked_doc_id="",
    )


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class LinearMemoryFillTests(unittest.TestCase):
    def test_counts_inserts_and_evictions(self) -> None:
        memory = LinearRoutedQueryMemory(max_entries=3)
        for index in range(5):
            memory.record(_routed(index))
        self.assertEqual(memory.inserts, 5)
        self.assertEqual(memory.evictions, 2)
        self.assertEqual(memory.entry_count, 3)
        self.assertEqual(memory.capacity, 3)

    def test_unbounded_memory_never_evicts(self) -> None:
        memory = LinearRoutedQueryMemory(max_entries=0)
        for index in range(5):
            memory.record(_routed(index))
        self.assertEqual(memory.evictions, 0)
        self.assertIsNone(memory.capacity)


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class BucketMemoryFillTests(unittest.TestCase):
    def test_capacity_and_repeated_pairs(self) -> None:
        from src.catapult_routing_memory import CatapultBucketRoutedQueryMemory

        queries = _unit_rows(np.random.default_rng(0), 4)
        memory = CatapultBucketRoutedQueryMemory(
            dim=DIM, resolve_query_embedding=lambda index: queries[index], num_hash=2,
            bucket_capacity=2,
        )
        self.assertEqual(memory.capacity, 8)
        memory.record(_routed(0, peer_id=5))
        memory.record(_routed(0, peer_id=5))  # the same pair again: cached once
        memory.record(_routed(1, peer_id=6))
        self.assertEqual(memory.inserts, 3)
        self.assertEqual(memory.entry_count, 2)


class NetworkMemoryFillTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name)
        vectors = _unit_rows(np.random.default_rng(1), 2)
        np.save(path / "query_keys.npy", np.asarray(["q_0", "q_1"], dtype=str))
        np.save(path / "query_embeddings.npy", vectors)
        np.save(path / "doc_keys.npy", np.asarray(["doc_0", "doc_1"], dtype=str))
        np.save(path / "doc_embeddings.npy", vectors)
        self.query_lookup = EmbeddingLookup(
            keys_path=path / "query_keys.npy", embeddings_path=path / "query_embeddings.npy"
        )
        self.doc_lookup = EmbeddingLookup(
            keys_path=path / "doc_keys.npy", embeddings_path=path / "doc_embeddings.npy"
        )

    def test_linear_fill_summary(self) -> None:
        network = ZeroRAGNetwork(
            peer_ids=[1, 2, 3],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(max_routed_queries=2),
        )
        for index in range(5):  # peer 1: full, 3 evicted
            network.peers[1].record_routed_query(_routed(index))
        network.peers[2].record_routed_query(_routed(0))  # peer 2: half full
        stats = network.routed_query_memory_fill_stats()
        self.assertEqual(stats["kind"], "linear")
        self.assertEqual(stats["capacity_per_peer"], 2)
        self.assertEqual(stats["peers"], 3)
        self.assertEqual(stats["entries"]["total"], 3)
        self.assertEqual(stats["entries"]["max"], 2)
        self.assertEqual(stats["entries"]["min"], 0)
        self.assertAlmostEqual(stats["full_peer_share"], 1 / 3)
        self.assertEqual(stats["inserts"]["total"], 6)
        self.assertEqual(stats["removed"]["total"], 3)


if __name__ == "__main__":
    unittest.main()
