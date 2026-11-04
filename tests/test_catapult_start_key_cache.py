from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.peer import VectorComparisonCounts

try:
    import catapultpy  # noqa: F401
except ImportError:
    catapultpy = None

DIM = 16
DOC_IDS = [f"doc_{row}" for row in range(10)]


def _results(peer_id: int, doc_ids: tuple[str, ...]) -> list[tuple[int, str]]:
    return [(peer_id, doc_id) for doc_id in doc_ids]


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / np.linalg.norm(vector)).astype(np.float32)


@unittest.skipIf(catapultpy is None, "catapultpy bindings are not installed")
class CatapultStartKeyCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.query = _unit(rng.standard_normal(DIM))
        row_by_doc_id = {doc_id: row for row, doc_id in enumerate(DOC_IDS)}
        self.doc_index_of = row_by_doc_id.__getitem__

    def make_cache(
        self, *, record_k: int = 10, max_keys: int | None = None, bucket_capacity: int = 100
    ):
        from src.catapult_start_key_cache import CatapultStartKeyCache

        return CatapultStartKeyCache(
            dim=DIM,
            doc_index_of=self.doc_index_of,
            doc_id_at=DOC_IDS.__getitem__,
            record_k=record_k,
            max_keys=max_keys,
            num_hash=8,
            bucket_capacity=bucket_capacity,
        )

    def test_query_hash_is_charged_once_per_query(self) -> None:
        cache = self.make_cache()
        counts = VectorComparisonCounts()
        for peer_id in (2, 3, 4):
            cache.start_keys(self.query, peer_id, comparison_counts=counts)
            cache.record(self.query, _results(peer_id, ("doc_0",)))

        self.assertEqual(counts.start_key_cache_hash_dot_products, 8)
        self.assertEqual(counts.total_vector_comparisons, 0)

    def test_empty_cache_has_no_start_keys(self) -> None:
        self.assertIsNone(self.make_cache().start_keys(self.query, 2))

    def test_recorded_docs_come_back_for_that_peer_only(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))

        self.assertEqual(sorted(cache.start_keys(self.query, 2)), ["doc_0", "doc_1"])
        self.assertIsNone(cache.start_keys(self.query, 3))

    def test_query_in_another_bucket_gets_nothing(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0",)))

        # Negating the query flips every hyperplane bit, so the bucket differs.
        self.assertIsNone(cache.start_keys(-self.query, 2))

    def test_one_query_results_are_split_by_peer(self) -> None:
        cache = self.make_cache(record_k=3)
        cache.record(self.query, [(2, "doc_0"), (3, "doc_4"), (2, "doc_1"), (3, "doc_5")])

        self.assertEqual(sorted(cache.start_keys(self.query, 2)), ["doc_0", "doc_1"])
        # doc_5 is fourth, beyond record_k.
        self.assertEqual(cache.start_keys(self.query, 3), ["doc_4"])

    def test_record_k_keeps_the_closest_docs(self) -> None:
        cache = self.make_cache(record_k=2)
        cache.record(self.query, _results(2, ("doc_0", "doc_1", "doc_2", "doc_3")))

        self.assertEqual(sorted(cache.start_keys(self.query, 2)), ["doc_0", "doc_1"])

    def test_full_bucket_evicts_the_furthest_doc_of_the_oldest_query(self) -> None:
        cache = self.make_cache(bucket_capacity=3)
        cache.record(self.query, _results(2, ("doc_0", "doc_1", "doc_2")))
        cache.record(self.query, _results(3, ("doc_5",)))

        self.assertEqual(sorted(cache.start_keys(self.query, 2)), ["doc_0", "doc_1"])
        self.assertEqual(cache.start_keys(self.query, 3), ["doc_5"])

    def test_recording_a_doc_again_does_not_duplicate_it(self) -> None:
        cache = self.make_cache()
        cache.record(self.query, _results(2, ("doc_0", "doc_1")))
        cache.record(self.query, _results(2, ("doc_1",)))

        self.assertEqual(sorted(cache.start_keys(self.query, 2)), ["doc_0", "doc_1"])
        self.assertEqual(len(cache.entries), 2)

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

    def test_rejects_non_positive_record_k_or_max_keys(self) -> None:
        for kwargs in ({"record_k": 0}, {"max_keys": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.make_cache(**kwargs)


if __name__ == "__main__":
    unittest.main()
