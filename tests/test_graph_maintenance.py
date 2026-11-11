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
from src.peer import DocumentCatalog

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16
GRAPH_MIN_SIZE = 64


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


class DocumentCatalogMaintenanceTests(unittest.TestCase):
    def test_exact_scan_costs_nothing_to_update(self) -> None:
        catalog = DocumentCatalog()
        for row, vector in enumerate(_unit_rows(np.random.default_rng(0), 10)):
            catalog.upsert(f"doc_{row}", vector)
        self.assertEqual(catalog.maintenance_comparisons, 0)


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class GraphIndexMaintenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        from src.catapult_document_index import CatapultGraphDocumentIndex

        self.vectors = _unit_rows(np.random.default_rng(1), 120)
        self.index = CatapultGraphDocumentIndex(graph_min_size=GRAPH_MIN_SIZE)

    def fill(self, count: int) -> None:
        for row in range(count):
            self.index.upsert(f"doc_{row}", self.vectors[row])

    def test_no_cost_before_the_graph_exists(self) -> None:
        self.fill(GRAPH_MIN_SIZE - 1)
        self.assertIsNone(self.index.graph)
        self.assertEqual(self.index.maintenance_comparisons, 0)

    def test_build_cost_matches_graph_update_stats(self) -> None:
        self.fill(GRAPH_MIN_SIZE)
        graph = self.index.graph
        self.assertIsNotNone(graph)
        self.assertGreater(self.index.build_comparisons, 0)
        self.assertEqual(self.index.build_comparisons, graph.update_stats.dists_computed)
        self.assertEqual(self.index.update_comparisons, 0)

    def test_upserts_after_build_count_as_updates(self) -> None:
        self.fill(GRAPH_MIN_SIZE)
        build = self.index.build_comparisons
        for row in range(GRAPH_MIN_SIZE, 100):
            self.index.upsert(f"doc_{row}", self.vectors[row])
        self.assertEqual(self.index.build_comparisons, build)
        self.assertGreater(self.index.update_comparisons, 0)
        self.assertEqual(
            self.index.maintenance_comparisons, self.index.graph.update_stats.dists_computed
        )

    def test_searches_are_not_maintenance(self) -> None:
        self.fill(100)
        before = self.index.maintenance_comparisons
        self.index.top_k(self.vectors[5], k=5)
        self.index.best_referral(peer_id=0, query_embedding=self.vectors[6], source="replica")
        self.assertEqual(self.index.maintenance_comparisons, before)

    def test_removal_is_free_until_consolidation(self) -> None:
        self.fill(100)
        before = self.index.update_comparisons
        self.index.remove("doc_0")  # 1 pending of 100: below the 20% threshold
        self.assertEqual(self.index.update_comparisons, before)
        self.assertEqual(self.index.consolidations, 0)
        for row in range(1, 25):  # pending deletes pass 20% of the graph
            self.index.remove(f"doc_{row}")
        self.assertEqual(self.index.consolidations, 1)
        self.assertGreater(self.index.update_comparisons, before)
        self.assertEqual(
            self.index.maintenance_comparisons, self.index.graph.update_stats.dists_computed
        )


@unittest.skipIf(catapultpy is None, "catapultpy bindings not built")
class NetworkGraphMaintenanceTests(unittest.TestCase):
    """ORIGIN holds a built graph; a found doc stored there is charged to the query."""

    ORIGIN = 1
    HOLDER = 2
    TARGET = "doc_70"

    def setUp(self) -> None:
        vectors = _unit_rows(np.random.default_rng(2), 71)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name)
        self.path = path
        np.save(path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(path / "query_embeddings.npy", vectors[70][None, :])
        np.save(path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(71)], dtype=str))
        np.save(path / "doc_embeddings.npy", vectors)
        self.query_lookup = EmbeddingLookup(
            keys_path=path / "query_keys.npy", embeddings_path=path / "query_embeddings.npy"
        )
        self.doc_lookup = EmbeddingLookup(
            keys_path=path / "doc_keys.npy", embeddings_path=path / "doc_embeddings.npy"
        )

    def network(self, **config_kwargs) -> ZeroRAGNetwork:
        network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(document_index="vamana", **config_kwargs),
        )
        network.seed_peer_docs(
            {self.ORIGIN: [f"doc_{row}" for row in range(70)], self.HOLDER: [self.TARGET]}
        )
        network.add_connection(self.ORIGIN, self.HOLDER)
        return network

    def run_event(self, network: ZeroRAGNetwork) -> MetricsTracker:
        metrics = MetricsTracker(output_dir=self.path / "metrics", window_size=10)
        network.process_event(
            QueryEvent(
                event_index=0,
                qid=0,
                user_id=self.ORIGIN,
                timestamp=None,
                day=None,
                query_text="q_0",
                clicked_doc_id=self.TARGET,
                candidate_doc_ids=(),
                searchable=True,
            ),
            metrics,
        )
        return metrics

    def test_found_doc_store_is_charged_to_the_query(self) -> None:
        network = self.network()
        origin_index = network.peers[self.ORIGIN].owned_doc_catalog
        # Seeding built ORIGIN's graph at 64 docs and upserted the other 6: no query pays.
        seeding = origin_index.maintenance_comparisons
        self.assertGreater(origin_index.build_comparisons, 0)
        self.assertGreater(origin_index.update_comparisons, 0)
        self.assertEqual(network.seeding_graph_comparisons, seeding)

        metrics = self.run_event(network)
        log = metrics.last_query_log
        self.assertEqual(log.result, "+")
        self.assertTrue(network.peers[self.ORIGIN].has_doc(self.TARGET))
        self.assertGreater(log.graph_update_comparisons, 0)
        self.assertEqual(log.graph_update_comparisons, origin_index.maintenance_comparisons - seeding)

        stats = network.graph_maintenance_stats()
        self.assertEqual(stats["peers_with_graph"], 1)
        self.assertEqual(stats["seeding_comparisons"], seeding)
        self.assertEqual(stats["run_comparisons"], log.graph_update_comparisons)

        payload = metrics.finalize()
        self.assertEqual(
            payload["overall_avg_graph_update_comparisons"], log.graph_update_comparisons
        )

    def test_linear_index_reports_no_graph_stats(self) -> None:
        network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(),
        )
        self.assertIsNone(network.graph_maintenance_stats())


if __name__ == "__main__":
    unittest.main()
