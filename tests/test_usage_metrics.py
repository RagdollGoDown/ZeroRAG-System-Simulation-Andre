from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import MetricsTracker, QueryLog
from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import VectorComparisonCounts

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16
DOCS = 80  # above graph_min_size (64), so the holder searches a graph


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class _FixedStartKeyCache:
    def __init__(self, start_keys: list[str] | None) -> None:
        self._start_keys = start_keys

    def start_keys(self, query_embedding, peer_id, *, comparison_counts=None):
        return self._start_keys

    def record(self, query_embedding, results) -> None:
        pass


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class GraphCatapultUsageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vectors = _unit_rows(np.random.default_rng(0), DOCS)

    def index(self, *, catapults: bool):
        from src.catapult_document_index import CatapultGraphDocumentIndex

        index = CatapultGraphDocumentIndex(catapults_enabled=catapults)
        for row, vector in enumerate(self.vectors):
            index.upsert(f"doc_{row}", vector)
        return index

    def search(self, index, query, **kwargs) -> VectorComparisonCounts:
        counts = VectorComparisonCounts()
        index.top_k(query, k=5, comparison_counts=counts, **kwargs)
        return counts

    def test_repeated_query_uses_the_catapult_it_left(self) -> None:
        index = self.index(catapults=True)
        query = self.vectors[3]
        first = self.search(index, query)
        self.assertEqual(first.local_graph_searches, 1)
        self.assertEqual(first.local_graph_searches_used_catapults, 0)  # bucket was empty
        second = self.search(index, query)
        self.assertEqual(second.local_graph_searches, 1)
        self.assertEqual(second.local_graph_searches_used_catapults, 1)

    def test_no_catapults_and_no_start_keys_never_counts_usage(self) -> None:
        index = self.index(catapults=False)
        for _ in range(3):
            counts = self.search(index, self.vectors[3])
            self.assertEqual(counts.local_graph_searches_used_catapults, 0)

    def test_a_useful_start_key_counts_as_used(self) -> None:
        index = self.index(catapults=False)
        counts = self.search(index, self.vectors[3], start_keys=["doc_3"])
        self.assertEqual(counts.local_graph_searches_used_catapults, 1)

    def test_exact_scan_below_graph_size_is_not_a_graph_search(self) -> None:
        from src.catapult_document_index import CatapultGraphDocumentIndex

        index = CatapultGraphDocumentIndex(catapults_enabled=True)
        index.upsert("doc_0", self.vectors[0])
        counts = self.search(index, self.vectors[0])
        self.assertEqual(counts.local_graph_searches, 0)


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class NetworkStartKeyUsageTests(unittest.TestCase):
    ORIGIN = 1
    HOLDER = 2

    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        self.vectors = _unit_rows(rng, DOCS)
        self.query = self.vectors[7]
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name)
        np.save(path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(path / "query_embeddings.npy", self.query[None, :])
        np.save(path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(DOCS)], dtype=str))
        np.save(path / "doc_embeddings.npy", self.vectors)
        self.network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER],
            query_lookup=EmbeddingLookup(
                keys_path=path / "query_keys.npy", embeddings_path=path / "query_embeddings.npy"
            ),
            doc_lookup=EmbeddingLookup(
                keys_path=path / "doc_keys.npy", embeddings_path=path / "doc_embeddings.npy"
            ),
            config=SimulationConfig(document_index="vamana", local_hit_mode="search"),
        )
        self.network.seed_peer_docs({self.HOLDER: [f"doc_{row}" for row in range(DOCS)]})

    def query_holder(self, start_keys: list[str] | None, *, from_peer: int | None = None):
        self.network.peers[self.ORIGIN].start_key_cache = _FixedStartKeyCache(start_keys)
        counts = VectorComparisonCounts()
        self.network._query_peer(
            self.HOLDER,
            query_embedding=self.query,
            query_index=0,
            target_doc_id="doc_7",
            original_peer_id=self.ORIGIN if from_peer is None else from_peer,
            comparison_counts=counts,
        )
        return counts

    def test_hit_counts_keys_and_keys_that_reach_the_results(self) -> None:
        # doc_7 is the query itself, so it is in the holder's top-k; doc_unknown is not held.
        counts = self.query_holder(["doc_7", "doc_unknown"])
        self.assertEqual(counts.start_key_lookups, 1)
        self.assertEqual(counts.start_key_hits, 1)
        self.assertEqual(counts.start_keys_sent, 2)
        self.assertEqual(counts.start_keys_in_results, 1)
        self.assertEqual(counts.local_graph_searches, 1)

    def test_miss_counts_a_lookup_only(self) -> None:
        counts = self.query_holder(None)
        self.assertEqual(counts.start_key_lookups, 1)
        self.assertEqual(counts.start_key_hits, 0)
        self.assertEqual(counts.start_keys_sent, 0)
        self.assertEqual(counts.start_keys_in_results, 0)

    def test_no_cache_counts_nothing(self) -> None:
        self.network.peers[self.ORIGIN].start_key_cache = None
        counts = VectorComparisonCounts()
        self.network._query_peer(
            self.HOLDER,
            query_embedding=self.query,
            query_index=0,
            target_doc_id="doc_7",
            original_peer_id=self.ORIGIN,
            comparison_counts=counts,
        )
        self.assertEqual(counts.start_key_lookups, 0)
        self.assertEqual(counts.local_graph_searches, 1)


class UsageRateMetricsTests(unittest.TestCase):
    def tracker(self) -> MetricsTracker:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        return MetricsTracker(output_dir=temp_dir.name, window_size=2, query_log_mode="none")

    def log(self, tracker: MetricsTracker, index: int, **usage) -> None:
        tracker.log_query(
            QueryLog(
                event_index=index,
                query_id=index,
                querier_peer_id=0,
                clicked_doc_id="d",
                cycles_used=1,
                result="+",
                termination_reason="found",
                **usage,
            )
        )

    def test_rates_are_ratios_of_summed_counters(self) -> None:
        tracker = self.tracker()
        self.log(tracker, 0, local_graph_searches=4, local_graph_searches_used_catapults=1,
                 start_key_lookups=2, start_key_hits=1, start_keys_sent=3, start_keys_in_results=3)
        self.log(tracker, 1, local_graph_searches=4, local_graph_searches_used_catapults=3,
                 start_key_lookups=2, start_key_hits=2, start_keys_sent=5, start_keys_in_results=1)
        payload = tracker.finalize()
        self.assertAlmostEqual(payload["overall_local_catapult_usage_rate"], 4 / 8)
        self.assertAlmostEqual(payload["overall_start_key_hit_rate"], 3 / 4)
        self.assertAlmostEqual(payload["overall_start_key_result_rate"], 4 / 8)
        self.assertAlmostEqual(payload["overall_avg_local_graph_searches"], 4.0)
        window = payload["windows"][0]
        self.assertAlmostEqual(window["local_catapult_usage_rate"], 4 / 8)

    def test_rates_are_none_without_anything_to_rate(self) -> None:
        tracker = self.tracker()
        self.log(tracker, 0)
        payload = tracker.finalize()
        self.assertIsNone(payload["overall_local_catapult_usage_rate"])
        self.assertIsNone(payload["overall_start_key_hit_rate"])
        self.assertIsNone(payload["overall_start_key_result_rate"])


if __name__ == "__main__":
    unittest.main()
