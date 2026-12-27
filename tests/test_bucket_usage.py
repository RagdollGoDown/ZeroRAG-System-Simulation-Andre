from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bucket_usage import BucketTraffic, distribution_summary, structure_summary
from src.dataset import QueryEvent
from src.metrics import MetricsTracker
from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import RoutedQuery

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class DistributionSummaryTests(unittest.TestCase):
    def test_even_spread_uses_every_bucket(self) -> None:
        summary = distribution_summary(np.full(8, 5))
        self.assertEqual(summary["total"], 40)
        self.assertEqual(summary["buckets_used"], 8)
        self.assertAlmostEqual(summary["top_share"], 1 / 8)
        self.assertAlmostEqual(summary["effective_buckets"], 8.0)

    def test_one_hot_bucket(self) -> None:
        counts = np.zeros(8)
        counts[3] = 10
        summary = distribution_summary(counts)
        self.assertEqual(summary["top_bucket"], 3)
        self.assertAlmostEqual(summary["top_share"], 1.0)
        self.assertAlmostEqual(summary["effective_buckets"], 1.0)

    def test_skew_sits_between(self) -> None:
        summary = distribution_summary(np.array([90, 5, 5, 0]))
        self.assertAlmostEqual(summary["top_share"], 0.9)
        self.assertGreater(summary["effective_buckets"], 1.0)
        self.assertLess(summary["effective_buckets"], 3.0)

    def test_no_traffic(self) -> None:
        summary = distribution_summary(np.zeros(4))
        self.assertEqual(summary["total"], 0)
        self.assertIsNone(summary["top_share"])
        self.assertIsNone(summary["effective_buckets"])


class BucketTrafficTests(unittest.TestCase):
    def test_counts_and_shared_lookups(self) -> None:
        shared = np.zeros(4, dtype=np.int64)
        traffic = BucketTraffic(4, shared_lookups=shared)
        self.assertIsNone(traffic.lookups)  # allocated on first use
        traffic.lookup(1)
        traffic.lookup(1)
        traffic.insert(2, count=3)
        self.assertEqual(traffic.lookups.tolist(), [0, 2, 0, 0])
        self.assertEqual(traffic.inserts.tolist(), [0, 0, 3, 0])
        self.assertEqual(shared.tolist(), [0, 2, 0, 0])

    def test_structure_summary_adds_up_peers(self) -> None:
        first, second, idle = BucketTraffic(4), BucketTraffic(4), BucketTraffic(4)
        for signature in (0, 0, 0, 1):
            first.lookup(signature)
        second.lookup(3)
        second.insert(3)
        summary = structure_summary(
            [first, second, idle], [[1, 0, 0, 0], [0, 0, 0, 2], []], num_buckets=4
        )
        self.assertEqual(summary["lookups"]["per_bucket"], [3, 1, 0, 1])
        self.assertEqual(summary["inserts"]["per_bucket"], [0, 0, 0, 1])
        self.assertEqual(summary["final_sizes"]["per_bucket"], [1, 0, 0, 2])
        self.assertEqual(summary["per_peer_lookups"]["peers"], 2)  # idle peer skipped
        self.assertAlmostEqual(summary["per_peer_lookups"]["top_share"]["max"], 1.0)
        self.assertAlmostEqual(summary["per_peer_lookups"]["top_share"]["median"], (0.75 + 1.0) / 2)


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class StructureTrafficTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        self.queries = _unit_rows(self.rng, 30)

    def test_routed_query_memory_counts_lookups_and_inserts(self) -> None:
        from src.catapult_routing_memory import CatapultBucketRoutedQueryMemory

        traffic = BucketTraffic(16)
        memory = CatapultBucketRoutedQueryMemory(
            dim=DIM, resolve_query_embedding=lambda index: self.queries[index], num_hash=4,
            bucket_traffic=traffic,
        )
        for index in range(10):
            memory.record(RoutedQuery(query_index=index, original_peer_id=index,
                                      forwarded_to_peer_id=None, clicked_doc_id=""))
        for index in range(10, 30):
            memory.referrals(self.queries[index], similarity_threshold=-1.0,
                             resolve_query_embedding=lambda i: self.queries[i])
        self.assertEqual(int(traffic.inserts.sum()), 10)
        self.assertEqual(int(traffic.lookups.sum()), 20)
        self.assertEqual(sum(memory.bucket_sizes()), 10)
        self.assertEqual(memory.bucket_sizes(), traffic.inserts.tolist())  # no eviction yet

    def test_start_key_cache_counts_recorded_pairs(self) -> None:
        from src.catapult_start_key_cache import CatapultStartKeyCache

        doc_ids = [f"doc_{row}" for row in range(5)]
        traffic = BucketTraffic(16)
        cache = CatapultStartKeyCache(
            dim=DIM, doc_index_of=doc_ids.index, doc_id_at=doc_ids.__getitem__, record_k=3,
            num_hash=4, bucket_traffic=traffic,
        )
        cache.record(self.queries[0], [(7, "doc_0"), (7, "doc_1"), (8, "doc_2"), (9, "doc_3")])
        cache.start_keys(self.queries[0], 7)
        cache.start_keys(self.queries[1], 7)
        self.assertEqual(int(traffic.inserts.sum()), 3)  # record_k pairs kept
        self.assertEqual(int(traffic.lookups.sum()), 2)
        self.assertEqual(sum(cache.bucket_sizes()), 3)

    def test_graph_catapults_count_one_lookup_and_insert_per_search(self) -> None:
        from src.catapult_document_index import CatapultGraphDocumentIndex

        traffic = BucketTraffic(2**8)
        index = CatapultGraphDocumentIndex(catapults_enabled=True, bucket_traffic=traffic)
        for row, vector in enumerate(_unit_rows(self.rng, 80)):
            index.upsert(f"doc_{row}", vector)
        for query in self.queries[:5]:
            index.top_k(query, k=3)
        index.best_referral(peer_id=0, query_embedding=self.queries[5], source="replica")
        self.assertEqual(int(traffic.lookups.sum()), 6)
        self.assertEqual(int(traffic.inserts.sum()), 6)
        signature = index.graph.bucket_of(self.queries[0])
        self.assertGreaterEqual(traffic.lookups[signature], 1)
        self.assertEqual(sum(index.bucket_sizes()), 6)  # 6 distinct queries, distinct bests

    def test_graph_without_catapults_counts_nothing(self) -> None:
        from src.catapult_document_index import CatapultGraphDocumentIndex

        traffic = BucketTraffic(2**8)
        index = CatapultGraphDocumentIndex(catapults_enabled=False, bucket_traffic=traffic)
        for row, vector in enumerate(_unit_rows(self.rng, 80)):
            index.upsert(f"doc_{row}", vector)
        index.top_k(self.queries[0], k=3)
        self.assertIsNone(traffic.lookups)
        self.assertEqual(index.bucket_sizes(), [])


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class NetworkBucketUsageTests(unittest.TestCase):
    ORIGIN = 1
    HOLDER = 2

    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        docs = _unit_rows(rng, 5)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.path = Path(temp_dir.name)
        np.save(self.path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(self.path / "query_embeddings.npy", docs[:1])
        np.save(self.path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(5)], dtype=str))
        np.save(self.path / "doc_embeddings.npy", docs)
        self.query_lookup = EmbeddingLookup(
            keys_path=self.path / "query_keys.npy", embeddings_path=self.path / "query_embeddings.npy"
        )
        self.doc_lookup = EmbeddingLookup(
            keys_path=self.path / "doc_keys.npy", embeddings_path=self.path / "doc_embeddings.npy"
        )

    def network(self, **config_kwargs) -> ZeroRAGNetwork:
        network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(**config_kwargs),
        )
        network.seed_peer_docs({self.HOLDER: [f"doc_{row}" for row in range(5)]})
        network.add_connection(self.ORIGIN, self.HOLDER)
        return network

    def test_lsh_seeds_are_stable_per_peer_and_structure_without_advancing_rng(self) -> None:
        network = self.network(
            random_seed=7,
            routed_query_memory="catapult_buckets",
            start_key_cache="catapult_buckets",
            local_hit_mode="search",
        )
        baseline = self.network(random_seed=7)
        self.assertEqual(
            network.rng.bit_generator.state,
            baseline.rng.bit_generator.state,
        )

        rng_state = network.rng.bit_generator.state

        memory_seed = network._lsh_seed(
            self.ORIGIN, network._ROUTED_QUERY_MEMORY_LSH_STREAM
        )

        self.assertEqual(
            memory_seed,
            network._lsh_seed(self.ORIGIN, network._ROUTED_QUERY_MEMORY_LSH_STREAM),
        )
        self.assertNotEqual(
            memory_seed,
            network._lsh_seed(self.HOLDER, network._ROUTED_QUERY_MEMORY_LSH_STREAM),
        )
        self.assertNotEqual(
            memory_seed,
            network._lsh_seed(self.ORIGIN, network._START_KEY_CACHE_LSH_STREAM),
        )
        self.assertEqual(rng_state, network.rng.bit_generator.state)

        network.add_peer(max(self.ORIGIN, self.HOLDER) + 1)
        self.assertEqual(rng_state, network.rng.bit_generator.state)

    def run_events(self, network: ZeroRAGNetwork, count: int) -> None:
        metrics = MetricsTracker(output_dir=self.path / "metrics", window_size=10, query_log_mode="none")
        for event_index in range(count):
            network.process_event(
                QueryEvent(
                    event_index=event_index, qid=0, user_id=self.ORIGIN, timestamp=None, day=None,
                    query_text="q_0", clicked_doc_id=f"doc_{event_index % 5}",
                    candidate_doc_ids=(), searchable=True,
                ),
                metrics,
            )

    def test_without_bucketed_structures_nothing_is_reported(self) -> None:
        network = self.network()
        self.run_events(network, 2)
        self.assertIsNone(network.bucket_usage_stats())

    def test_windows_cover_every_event_once(self) -> None:
        network = self.network(routed_query_memory="catapult_buckets", metrics_window=2)
        self.run_events(network, 5)
        stats = network.bucket_usage_stats()["routed_query_memory"]
        windows = stats["windows"]
        self.assertEqual([window["events_seen"] for window in windows], [2, 4, 5])
        self.assertEqual(sum(window["total"] for window in windows), stats["lookups"]["total"])
        self.assertGreater(stats["lookups"]["total"], 0)
        # Asking again adds no empty window.
        self.assertEqual(len(network.bucket_usage_stats()["routed_query_memory"]["windows"]), 3)


if __name__ == "__main__":
    unittest.main()
