from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.peer import VectorComparisonCounts
from src.per_peer_start_key_cache import NearestPerPeerStartKeyCache, PerPeerStartKeyCache

DIM = 16


def _results(peer_id: int, doc_ids: tuple[str, ...]) -> list[tuple[int, str]]:
    return [(peer_id, doc_id) for doc_id in doc_ids]


class PerPeerStartKeyCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.query = rng.standard_normal(DIM).astype(np.float32)

    def make_cache(
        self, *, record_k: int = 10, max_keys: int | None = None, capacity: int = 100
    ) -> PerPeerStartKeyCache:
        return PerPeerStartKeyCache(record_k=record_k, max_keys=max_keys, capacity=capacity)

    def test_costs_no_comparisons_or_hashing(self) -> None:
        cache = self.make_cache()
        counts = VectorComparisonCounts()
        cache.record(self.query, _results(2, ("doc_0",)))
        cache.start_keys(self.query, 2, comparison_counts=counts)

        self.assertEqual(counts, VectorComparisonCounts())

    def test_empty_cache_has_no_start_keys(self) -> None:
        self.assertIsNone(self.make_cache().start_keys(self.query, 2))

    def test_recorded_docs_come_back_for_that_peer_only(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_0", "doc_1"])
        self.assertIsNone(cache.start_keys(self.query, 3))

    def test_any_query_gets_the_peer_docs(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0",)))

        self.assertEqual(cache.start_keys(-self.query, 2), ["doc_0"])

    def test_one_query_results_are_split_by_peer(self) -> None:
        cache = self.make_cache(record_k=3)
        cache.record(self.query, [(2, "doc_0"), (3, "doc_4"), (2, "doc_1"), (3, "doc_5")])

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_0", "doc_1"])
        # doc_5 is fourth, beyond record_k.
        self.assertEqual(cache.start_keys(self.query, 3), ["doc_4"])

    def test_record_k_keeps_the_closest_docs(self) -> None:
        cache = self.make_cache(record_k=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_1", "doc_2", "doc_3")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_0", "doc_1"])

    def test_capacity_is_per_peer(self) -> None:
        cache = self.make_cache(capacity=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))
        cache.record(self.query, _results(3, ("doc_5", "doc_6")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_0", "doc_1"])
        self.assertEqual(cache.start_keys(self.query, 3), ["doc_5", "doc_6"])

    def test_full_peer_evicts_the_furthest_doc_of_the_oldest_query(self) -> None:
        cache = self.make_cache(capacity=3)
        cache.record(self.query, _results(2, ("doc_0", "doc_1", "doc_2")))
        cache.record(self.query, _results(2, ("doc_5",)))

        self.assertEqual(cache.entries, [(2, "doc_1"), (2, "doc_0"), (2, "doc_5")])

    def test_recording_a_doc_again_refreshes_it_without_duplicating(self) -> None:
        cache = self.make_cache(capacity=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))
        cache.record(self.query, _results(2, ("doc_1",)))
        self.assertEqual(cache.entries, [(2, "doc_0"), (2, "doc_1")])

        # doc_1 is now the newest, so doc_0 is evicted.
        cache.record(self.query, _results(2, ("doc_2",)))
        self.assertEqual(cache.entries, [(2, "doc_1"), (2, "doc_2")])

    def test_empty_results_record_nothing(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ()))

        self.assertEqual(cache.entries, [])

    def test_default_cap_sends_one_query_worth_of_the_latest_keys(self) -> None:
        cache = self.make_cache(record_k=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))
        cache.record(self.query, _results(2, ("doc_2", "doc_3")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_2", "doc_3"])
        self.assertEqual(len(cache.entries), 4)

    def test_max_keys_keeps_the_closest_doc_of_the_latest_query(self) -> None:
        cache = self.make_cache(max_keys=1)
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))
        cache.record(self.query, _results(3, ("doc_5",)))
        cache.record(self.query, _results(2, ("doc_2", "doc_3")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_2"])

    def test_rejects_non_positive_settings(self) -> None:
        for kwargs in ({"record_k": 0}, {"max_keys": 0}, {"capacity": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.make_cache(**kwargs)


class NearestPerPeerStartKeyCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        # doc_i is the unit vector e_i; the query leans towards doc_3, then doc_1.
        self.doc_embeddings = np.eye(DIM, dtype=np.float32)
        self.query = np.zeros(DIM, dtype=np.float32)
        self.query[[3, 1, 0]] = [0.8, 0.5, 0.1]

    def make_cache(self, *, max_keys: int | None = 2, capacity: int = 100) -> NearestPerPeerStartKeyCache:
        return NearestPerPeerStartKeyCache(
            doc_index_of=lambda doc_id: int(doc_id.split("_")[1]),
            doc_embeddings=self.doc_embeddings,
            record_k=10,
            max_keys=max_keys,
            capacity=capacity,
        )

    def test_sends_the_peer_docs_closest_to_the_query_and_charges_each_scored_doc(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0", "doc_1", "doc_2", "doc_3")))
        cache.record(self.query, _results(3, ("doc_4",)))
        counts = VectorComparisonCounts()

        self.assertEqual(cache.start_keys(self.query, 2, comparison_counts=counts), ["doc_3", "doc_1"])
        self.assertEqual(counts.start_key_cache_comparisons, 4)
        self.assertEqual(counts.total_vector_comparisons, 4)

    def test_older_docs_compete_with_newer_ones(self) -> None:
        cache = self.make_cache(max_keys=1)
        cache.record(self.query, _results(2, ("doc_3",)))
        cache.record(self.query, _results(2, ("doc_5", "doc_6")))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_3"])

    def test_equal_scores_favour_the_newest_doc(self) -> None:
        cache = self.make_cache(max_keys=1)
        cache.record(self.query, _results(2, ("doc_5", "doc_6")))
        cache.record(self.query, _results(2, ("doc_7",)))

        self.assertEqual(cache.start_keys(self.query, 2), ["doc_7"])

    def test_few_enough_docs_are_all_sent_without_comparisons(self) -> None:
        cache = self.make_cache(max_keys=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_3")))
        counts = VectorComparisonCounts()

        self.assertEqual(sorted(cache.start_keys(self.query, 2, comparison_counts=counts)), ["doc_0", "doc_3"])
        self.assertEqual(counts.start_key_cache_comparisons, 0)

    def test_unknown_peer_has_no_start_keys(self) -> None:
        self.assertIsNone(self.make_cache().start_keys(self.query, 2))


if __name__ == "__main__":
    unittest.main()
