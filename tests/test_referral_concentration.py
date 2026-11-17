from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import QueryEvent
from src.metrics import CONCENTRATION_FIELDS, MetricsTracker, QueryLog
from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import LinearRoutedQueryMemory, Peer, Referral, RoutedQuery, VectorComparisonCounts
from src.referral_concentration import (
    RankedHolders,
    ReferralTraffic,
    ReferralWalk,
    concentration_summary,
    memory_diversity,
    note_holder_coverage,
    note_response_referrals,
    rank_relevant_docs,
)

DIM = 16


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _ref(peer_id: int, similarity: float, source: str) -> Referral:
    return Referral(peer_id=peer_id, closest_doc_id="", similarity=similarity, source=source)


def _routed(query_index: int, peer_id: int) -> RoutedQuery:
    return RoutedQuery(
        query_index=query_index, original_peer_id=peer_id, forwarded_to_peer_id=None,
        clicked_doc_id="",
    )


class ResponseReferralTests(unittest.TestCase):
    def test_counts_sources_repeats_displacement_and_gap(self) -> None:
        counts = VectorComparisonCounts()
        replica_only = [_ref(10, 0.6, "replica"), _ref(11, 0.5, "replica")]
        routed = [
            _ref(20, 0.9, "routed_query"),
            _ref(20, 0.8, "routed_query"),  # same peer again
            _ref(21, 0.7, "routed_query"),
            _ref(99, 0.95, "routed_query"),  # the querier: excluded
        ]
        returned = [_ref(20, 0.9, "routed_query"), _ref(21, 0.7, "routed_query")]
        note_response_referrals(
            counts, referrals=returned, replica_only_referrals=replica_only,
            routed_referrals=routed, exclude_peer_id=99,
        )
        self.assertEqual(counts.referral_responses, 1)
        self.assertEqual(counts.referrals_returned, 2)
        self.assertEqual(counts.routed_query_referrals, 2)
        self.assertEqual(counts.responses_top_referral_routed_query, 1)
        self.assertEqual(counts.routed_query_candidates, 3)
        self.assertEqual(counts.routed_query_candidate_repeats, 1)
        self.assertEqual(counts.replica_referrals_displaced, 2)
        self.assertEqual(counts.responses_with_both_sources, 1)
        self.assertAlmostEqual(counts.top_similarity_gap_sum, 0.9 - 0.6)

    def test_without_memory_matches_nothing_is_displaced(self) -> None:
        counts = VectorComparisonCounts()
        replica = [_ref(10, 0.6, "replica")]
        note_response_referrals(
            counts, referrals=replica, replica_only_referrals=replica, routed_referrals=[],
            exclude_peer_id=None,
        )
        self.assertEqual(counts.replica_referrals_displaced, 0)
        self.assertEqual(counts.routed_query_referrals, 0)
        self.assertEqual(counts.responses_with_both_sources, 0)

    def test_peer_counts_displacement_when_memory_wins_the_slot(self) -> None:
        queries = _unit_rows(np.random.default_rng(0), 1)
        memory = LinearRoutedQueryMemory(max_entries=10)
        memory.record(_routed(0, peer_id=7))
        peer = Peer(peer_id=1, routed_query_memory=memory)
        counts = VectorComparisonCounts()
        response = peer.compute_query_response(
            query_embedding=queries[0], query_index=0, target_doc_id="doc_x",
            original_peer_id=99, referral_limit=1, similarity_threshold=0.0,
            resolve_query_embedding=lambda index: queries[index],
            replica_referrals=[_ref(5, 0.3, "replica")], allow_local_hit=False,
            comparison_counts=counts,
        ).response
        self.assertEqual([referral.peer_id for referral in response.referrals], [7])
        self.assertEqual(counts.replica_referrals_displaced, 1)
        self.assertEqual(counts.routed_query_referrals, 1)


class WalkTests(unittest.TestCase):
    def test_distinct_and_wasted_referrals(self) -> None:
        counts = VectorComparisonCounts()
        traffic = ReferralTraffic()
        walk = ReferralWalk(counts, traffic)
        walk.observe(1, [_ref(2, 0.5, "replica"), _ref(3, 0.4, "replica")])
        walk.observe(2, [_ref(1, 0.5, "replica"), _ref(3, 0.4, "routed_query")])
        self.assertEqual(counts.distinct_peers_referred, 3)
        self.assertEqual(counts.referrals_to_queried_peers, 1)  # peer 1, queried first
        traffic.snapshot(window_index=0, population=4)
        self.assertEqual(traffic.windows[0]["total"], 4)
        self.assertEqual(traffic.windows[0]["peers_referred"], 3)


class RelevantRankTests(unittest.TestCase):
    def test_docs_ranked_by_similarity_to_the_query(self) -> None:
        query = np.array([1.0, 0.0])
        embeddings = {
            "far": np.array([0.0, 1.0]),
            "near": np.array([2.0, 0.1]),  # unnormalised: ranked by cosine, not dot
            "mid": np.array([1.0, 1.0]),
        }
        self.assertEqual(
            rank_relevant_docs(query, embeddings, embeddings.__getitem__), ["near", "mid", "far"]
        )

    def test_referrals_and_coverage_counted_per_rank(self) -> None:
        # Peer 5 holds the rank-0 and rank-2 docs, peer 6 the rank-1 doc, nobody rank 3.
        holders = RankedHolders([{5}, {6}, {5}, ()])
        counts = VectorComparisonCounts()
        walk = ReferralWalk(counts, ranked_holders=holders)
        walk.observe(1, [_ref(5, 0.9, "replica"), _ref(7, 0.5, "replica")])
        walk.observe(5, [_ref(5, 0.9, "routed_query"), _ref(6, 0.4, "replica")])
        self.assertEqual(counts.referrals_by_relevant_rank, [2, 1, 2, 0])
        note_holder_coverage(
            counts, holder_peer_ids={5, 6}, queried_peer_ids=[1, 5], ranked_holders=holders
        )
        self.assertEqual(counts.holders_by_relevant_rank, [1, 1, 1, 0])
        self.assertEqual(counts.holders_reached_by_relevant_rank, [1, 0, 1, 0])
        self.assertEqual((counts.relevant_holders, counts.relevant_holders_reached), (2, 1))


class ConcentrationSummaryTests(unittest.TestCase):
    def test_even_spread(self) -> None:
        summary = concentration_summary(np.full(10, 3), population=10)
        self.assertAlmostEqual(summary["gini"], 0.0)
        self.assertAlmostEqual(summary["effective_peers"], 10.0)
        self.assertAlmostEqual(summary["top_1pct_share"], 0.1)

    def test_one_peer_gets_everything_among_idle_peers(self) -> None:
        summary = concentration_summary(np.array([50]), population=100)
        self.assertAlmostEqual(summary["gini"], 1 - 1 / 100)
        self.assertAlmostEqual(summary["top_share"], 1.0)
        self.assertAlmostEqual(summary["effective_peers"], 1.0)
        self.assertEqual(summary["peers_referred"], 1)

    def test_no_referrals(self) -> None:
        summary = concentration_summary(np.array([], dtype=np.int64), population=5)
        self.assertIsNone(summary["gini"])
        self.assertEqual(summary["total"], 0)


class MemoryDiversityTests(unittest.TestCase):
    def test_distinct_peer_share(self) -> None:
        crowded, varied, empty = (LinearRoutedQueryMemory(max_entries=10) for _ in range(3))
        for index in range(4):
            crowded.record(_routed(index, peer_id=7))
            varied.record(_routed(index, peer_id=index))
        summary = memory_diversity([crowded, varied, empty])
        self.assertEqual(summary["peers_with_entries"], 2)
        self.assertEqual(summary["distinct_peers"]["max"], 4.0)
        self.assertAlmostEqual(summary["distinct_peer_share"]["min"], 0.25)
        self.assertAlmostEqual(summary["distinct_peer_share"]["max"], 1.0)


class MetricsRateTests(unittest.TestCase):
    def test_rates_and_exhausted_share_reach_windows_and_totals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metrics = MetricsTracker(output_dir=directory, window_size=2, query_log_mode="none")
            for index, reason in enumerate(("exhausted", "cap")):
                metrics.log_query(
                    QueryLog(
                        event_index=index, query_id=0, querier_peer_id=1, clicked_doc_id="d",
                        cycles_used=3, result="-", termination_reason=reason,
                        referral_responses=3, referrals_returned=10, routed_query_referrals=6,
                        replica_referrals_displaced=3, relevant_holders=2,
                        relevant_holders_reached=1,
                    )
                )
            payload = metrics.finalize()
        window = payload["windows"][0]
        self.assertAlmostEqual(window["routed_query_referral_share"], 0.6)
        self.assertAlmostEqual(window["replica_referrals_displaced_per_response"], 1.0)
        self.assertAlmostEqual(window["relevant_holder_coverage"], 0.5)
        self.assertAlmostEqual(window["exhausted_rate"], 0.5)
        self.assertIsNone(window["avg_top_similarity_gap"])  # no response had both
        self.assertEqual(payload["termination_by_reason"], {"cap": 1, "exhausted": 1})
        self.assertEqual(payload["overall_referrals_by_relevant_rank"], [])
        self.assertAlmostEqual(payload["overall_routed_query_referral_share"], 0.6)
        self.assertAlmostEqual(payload["overall_exhausted_rate"], 0.5)


class RankMetricsTests(unittest.TestCase):
    def test_rank_lists_of_different_lengths_sum_by_position(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metrics = MetricsTracker(output_dir=directory, window_size=2, query_log_mode="none")
            for index, (referrals, holders, reached) in enumerate(
                (([4, 1], [2, 1], [1, 0]), ([2, 1, 1], [2, 1, 0], [2, 1, 0]))
            ):
                metrics.log_query(
                    QueryLog(
                        event_index=index, query_id=0, querier_peer_id=1, clicked_doc_id="d",
                        cycles_used=1, result="-", termination_reason="cap",
                        referrals_by_relevant_rank=referrals,
                        holders_by_relevant_rank=holders, holders_reached_by_relevant_rank=reached,
                    )
                )
            payload = metrics.finalize()
        window = payload["windows"][0]
        self.assertEqual(window["referrals_by_relevant_rank"], [6, 2, 1])
        self.assertEqual(window["holders_by_relevant_rank"], [4, 2, 0])
        self.assertEqual(window["referral_share_by_relevant_rank"], [6 / 9, 2 / 9, 1 / 9])
        self.assertEqual(window["referrals_per_holder_by_relevant_rank"], [1.5, 1.0, None])
        self.assertEqual(window["holder_coverage_by_relevant_rank"], [0.75, 0.5, None])
        self.assertEqual(payload["overall_referrals_by_relevant_rank"], [6, 2, 1])


class NetworkConcentrationTests(unittest.TestCase):
    ORIGIN, HOLDER, RELAY = 1, 2, 3

    def setUp(self) -> None:
        docs = _unit_rows(np.random.default_rng(1), 5)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.path = Path(temp_dir.name)
        np.save(self.path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(self.path / "query_embeddings.npy", docs[:1])
        np.save(self.path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(5)], dtype=str))
        np.save(self.path / "doc_embeddings.npy", docs)
        self.network = ZeroRAGNetwork(
            peer_ids=[self.ORIGIN, self.HOLDER, self.RELAY],
            query_lookup=EmbeddingLookup(
                keys_path=self.path / "query_keys.npy",
                embeddings_path=self.path / "query_embeddings.npy",
            ),
            doc_lookup=EmbeddingLookup(
                keys_path=self.path / "doc_keys.npy", embeddings_path=self.path / "doc_embeddings.npy"
            ),
            config=SimulationConfig(metrics_window=2, similarity_threshold=-1.0),
        )
        self.network.seed_peer_docs(
            {self.HOLDER: ["doc_0", "doc_1", "doc_2"], self.RELAY: ["doc_3", "doc_4"]}
        )
        # Only the relay knows the holder: origin -> relay -> holder.
        self.network.add_connection(self.ORIGIN, self.RELAY)
        self.network.add_connection(self.RELAY, self.HOLDER)

    def test_walk_counters_reach_the_query_log_and_manifest_windows(self) -> None:
        metrics = MetricsTracker(output_dir=self.path / "metrics", window_size=2, query_log_mode="full")
        for event_index in range(3):
            self.network.process_event(
                QueryEvent(
                    event_index=event_index, qid=0, user_id=self.ORIGIN, timestamp=None, day=None,
                    query_text="q_0", clicked_doc_id="doc_0", candidate_doc_ids=(),
                    searchable=True,
                ),
                metrics,
            )
            if event_index == 0:
                # The first search stored doc_0 at the origin; later ones are local holds.
                first = metrics.last_query_log
        metrics.finalize()

        self.assertEqual(first.result, "+")
        self.assertEqual(first.relevant_holders, 1)
        self.assertEqual(first.relevant_holders_reached, 1)
        self.assertGreaterEqual(first.referral_responses, 2)
        self.assertGreaterEqual(first.distinct_peers_referred, 2)
        # Single target: one rank, held by the holder, who the relay referred.
        self.assertEqual(first.holders_by_relevant_rank, [1])
        self.assertEqual(first.holders_reached_by_relevant_rank, [1])
        self.assertGreaterEqual(first.referrals_by_relevant_rank[0], 1)
        logged = json.loads((self.path / "metrics" / "query_log.jsonl").read_text().splitlines()[0])
        for name in CONCENTRATION_FIELDS:
            self.assertIn(name, logged)

        stats = self.network.referral_concentration_stats()
        self.assertGreater(stats["overall"]["total"], 0)
        self.assertEqual(stats["overall"]["population"], 3)
        # Asking again adds no empty window.
        windows = len(stats["windows"])
        self.assertEqual(len(self.network.referral_concentration_stats()["windows"]), windows)
        self.assertIn("diversity", self.network.routed_query_memory_fill_stats())


if __name__ == "__main__":
    unittest.main()
