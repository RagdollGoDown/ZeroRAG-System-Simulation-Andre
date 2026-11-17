from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.network import SimulationConfig
from src.peer import Peer, RoutedQuery, VectorComparisonCounts

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


@unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
class CatapultBucketRoutedQueryMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        from src.catapult_routing_memory import CatapultBucketRoutedQueryMemory

        rng = np.random.default_rng(0)
        base = _unit(rng.standard_normal(DIM))
        self.embeddings = {
            0: base,
            1: base.copy(),
            2: -base,
        }
        self.resolve = self.embeddings.__getitem__
        self.make_memory = lambda bucket_capacity=4: CatapultBucketRoutedQueryMemory(
            dim=DIM,
            resolve_query_embedding=self.resolve,
            num_hash=8,
            bucket_capacity=bucket_capacity,
        )

    def _routed(self, query_index: int, original_peer_id: int) -> RoutedQuery:
        return RoutedQuery(
            query_index=query_index,
            original_peer_id=original_peer_id,
            forwarded_to_peer_id=None,
            clicked_doc_id=f"doc_{query_index}",
        )

    def _referrals(self, memory, query_embedding, counts=None):
        return memory.referrals(
            query_embedding,
            similarity_threshold=0.5,
            resolve_query_embedding=self.resolve,
            comparison_counts=counts,
        )

    def test_same_bucket_query_is_referred_and_counted(self) -> None:
        memory = self.make_memory()
        memory.record(self._routed(0, original_peer_id=7))

        counts = VectorComparisonCounts()
        referrals = self._referrals(memory, self.embeddings[1], counts)

        self.assertEqual([r.peer_id for r in referrals], [7])
        self.assertAlmostEqual(referrals[0].similarity, 1.0, places=5)
        self.assertEqual(counts.routed_query_memory_comparisons, 1)

    def test_query_in_other_bucket_costs_no_comparisons(self) -> None:
        memory = self.make_memory()
        memory.record(self._routed(0, original_peer_id=7))

        # -x falls on the opposite side of every hyperplane, so its bucket differs.
        counts = VectorComparisonCounts()
        self.assertEqual(self._referrals(memory, self.embeddings[2], counts), [])
        self.assertEqual(counts.routed_query_memory_comparisons, 0)

    def test_query_hash_is_charged_once_per_peer_lookup(self) -> None:
        first_peer_memory = self.make_memory()
        second_peer_memory = self.make_memory()
        first_peer_memory.record(self._routed(0, original_peer_id=7))

        counts = VectorComparisonCounts()
        self._referrals(first_peer_memory, self.embeddings[1], counts)
        self._referrals(second_peer_memory, self.embeddings[1], counts)
        second_peer_memory.record(self._routed(1, original_peer_id=7))

        # Each peer hashes with its own hyperplanes: num_hash = 8 dot products
        # per lookup; recording reuses the lookup's hash and costs nothing.
        self.assertEqual(counts.routed_query_memory_hash_dot_products, 16)
        self.assertEqual(counts.total_hash_dot_products, 16)
        self.assertEqual(counts.total_vector_comparisons, 1)

    def test_full_bucket_evicts_least_recently_recorded_query(self) -> None:
        memory = self.make_memory(bucket_capacity=1)
        memory.record(self._routed(0, original_peer_id=7))
        memory.record(self._routed(1, original_peer_id=8))  # Same bucket as query 0

        self.assertEqual(
            [(r.query_index, r.original_peer_id) for r in memory.entries], [(1, 8)]
        )
        counts = VectorComparisonCounts()
        referrals = self._referrals(memory, self.embeddings[0], counts)
        self.assertEqual([r.peer_id for r in referrals], [8])
        self.assertEqual(counts.routed_query_memory_comparisons, 1)

    def test_rerecording_a_query_does_not_duplicate_it(self) -> None:
        memory = self.make_memory()
        memory.record(self._routed(0, original_peer_id=7))
        memory.record(self._routed(0, original_peer_id=7))

        self.assertEqual(len(memory.entries), 1)

    def test_peer_records_into_bucket_memory(self) -> None:
        peer = Peer(peer_id=3, routed_query_memory=self.make_memory())
        peer.respond_to_query(
            query_embedding=self.embeddings[0],
            query_index=0,
            target_doc_id="doc_0",
            original_peer_id=7,
            referral_limit=5,
            similarity_threshold=0.5,
            resolve_query_embedding=self.resolve,
            allow_local_hit=False,
            use_routed_query_memory=True,
        )

        self.assertEqual([r.query_index for r in peer.routed_queries], [0])


class RoutedQueryMemoryConfigTests(unittest.TestCase):
    def test_rejects_unknown_routed_query_memory(self) -> None:
        with self.assertRaises(ValueError):
            SimulationConfig(routed_query_memory="hnsw")


if __name__ == "__main__":
    unittest.main()
