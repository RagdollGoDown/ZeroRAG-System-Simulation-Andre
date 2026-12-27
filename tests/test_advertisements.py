from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.advertisements import AdvertisementSet
from src.network import EmbeddingLookup, SimulationConfig, ZeroRAGNetwork
from src.peer import Peer, VectorComparisonCounts

DIM = 16


def _unit_rows(rng: np.random.Generator, count: int) -> np.ndarray:
    rows = rng.standard_normal((count, DIM))
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _clustered_docs(rng: np.random.Generator, clusters: int, per_cluster: int) -> np.ndarray:
    centers = _unit_rows(rng, clusters)
    rows = np.repeat(centers, per_cluster, axis=0) + 0.05 * rng.standard_normal(
        (clusters * per_cluster, DIM)
    )
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def _owned(vectors: np.ndarray, prefix: str = "doc") -> dict[str, np.ndarray]:
    return {f"{prefix}_{row}": vector for row, vector in enumerate(vectors)}


class AdvertisementSetTests(unittest.TestCase):
    def test_small_peer_advertises_every_doc_for_free(self) -> None:
        owned = _owned(_unit_rows(np.random.default_rng(0), 5))
        ads = AdvertisementSet(size=8)
        ads.rebuild(owned)
        self.assertEqual(sorted(ads.doc_ids), sorted(owned))
        self.assertEqual(ads.build_comparisons, 0)

    def test_large_peer_advertises_distinct_owned_docs(self) -> None:
        owned = _owned(_clustered_docs(np.random.default_rng(1), clusters=6, per_cluster=40))
        ads = AdvertisementSet(size=6)
        ads.rebuild(owned)
        self.assertEqual(len(ads.doc_ids), 6)
        self.assertEqual(len(set(ads.doc_ids)), 6)
        self.assertTrue(set(ads.doc_ids) <= set(owned))
        self.assertGreater(ads.build_comparisons, 0)
        # seeding (240 each for 6 picks) + iterations and medoid pick (240 x 6 each)
        self.assertEqual(ads.build_comparisons % (240 * 6), 0)

    def test_medoids_cover_every_topic(self) -> None:
        # 6 well-separated topics, 6 advertisements: k-medoids picks one doc per topic.
        owned = _owned(_clustered_docs(np.random.default_rng(2), clusters=6, per_cluster=40))
        ads = AdvertisementSet(size=6, seed=3)
        ads.rebuild(owned)
        topics = {int(doc_id.removeprefix("doc_")) // 40 for doc_id in ads.doc_ids}
        self.assertEqual(topics, set(range(6)))

    def test_rebuild_is_deterministic(self) -> None:
        owned = _owned(_clustered_docs(np.random.default_rng(4), clusters=5, per_cluster=30))
        first, second = AdvertisementSet(size=5, peer_id=7), AdvertisementSet(size=5, peer_id=7)
        first.rebuild(owned)
        second.rebuild(owned)
        self.assertEqual(first.doc_ids, second.doc_ids)

    def test_best_referral_counts_one_comparison_per_advertisement(self) -> None:
        rng = np.random.default_rng(5)
        owned = _owned(_clustered_docs(rng, clusters=4, per_cluster=50))
        ads = AdvertisementSet(size=4)
        counts = VectorComparisonCounts()
        query = _unit_rows(rng, 1)[0]
        referral = ads.best_referral(
            owned_docs=owned, peer_id=3, query_embedding=query, source="replica",
            comparison_counts=counts,
        )
        self.assertEqual(counts.neighbor_doc_vector_comparisons, 4)
        self.assertIn(referral.closest_doc_id, ads.doc_ids)
        expected = max(float(owned[doc_id] @ query) for doc_id in ads.doc_ids)
        self.assertAlmostEqual(referral.similarity, expected, places=5)
        self.assertEqual(referral.peer_id, 3)

    def test_refreshes_only_after_enough_changes(self) -> None:
        rng = np.random.default_rng(6)
        owned = _owned(_clustered_docs(rng, clusters=4, per_cluster=25))  # 100 docs
        ads = AdvertisementSet(size=4, refresh_fraction=0.1)
        ads.rebuild(owned)
        for change in range(10):  # 10 changes = 10%: not more than the fraction yet
            ads.note_change()
        self.assertFalse(ads.needs_refresh(len(owned)))
        ads.note_change()
        self.assertTrue(ads.needs_refresh(len(owned)))
        ads.refresh_if_stale(owned)
        self.assertEqual(ads.builds, 2)
        self.assertFalse(ads.needs_refresh(len(owned)))


class PeerAdvertisementTests(unittest.TestCase):
    def test_uncapped_peer_scores_every_owned_doc(self) -> None:
        rng = np.random.default_rng(7)
        peer = Peer(peer_id=1)
        for doc_id, vector in _owned(_unit_rows(rng, 30)).items():
            peer.add_owned_doc(doc_id, vector)
        counts = VectorComparisonCounts()
        peer.best_owned_doc_referral(_unit_rows(rng, 1)[0], source="replica", comparison_counts=counts)
        self.assertEqual(counts.neighbor_doc_vector_comparisons, 30)

    def test_capped_peer_scores_only_advertisements_and_tracks_changes(self) -> None:
        rng = np.random.default_rng(8)
        peer = Peer(peer_id=1, advertisements=AdvertisementSet(size=5, refresh_fraction=0.0))
        for doc_id, vector in _owned(_clustered_docs(rng, clusters=5, per_cluster=20)).items():
            peer.add_owned_doc(doc_id, vector)
        counts = VectorComparisonCounts()
        peer.best_owned_doc_referral(_unit_rows(rng, 1)[0], source="replica", comparison_counts=counts)
        self.assertEqual(counts.neighbor_doc_vector_comparisons, 5)
        self.assertEqual(peer.advertisements.builds, 1)

        peer.add_owned_doc("new_doc", _unit_rows(rng, 1)[0])  # refresh_fraction 0: any change
        peer.best_owned_doc_referral(_unit_rows(rng, 1)[0], source="replica")
        self.assertEqual(peer.advertisements.builds, 2)

        peer.clear_owned_docs()
        self.assertFalse(peer.advertisements.is_built)
        self.assertIsNone(peer.best_owned_doc_referral(_unit_rows(rng, 1)[0], source="replica"))


class NetworkAdvertisementTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(9)
        self.doc_vectors = _clustered_docs(rng, clusters=4, per_cluster=30)
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name)
        np.save(path / "query_keys.npy", np.asarray(["q_0"], dtype=str))
        np.save(path / "query_embeddings.npy", _unit_rows(rng, 1))
        np.save(path / "doc_keys.npy", np.asarray([f"doc_{row}" for row in range(120)], dtype=str))
        np.save(path / "doc_embeddings.npy", self.doc_vectors)
        self.query_lookup = EmbeddingLookup(
            keys_path=path / "query_keys.npy", embeddings_path=path / "query_embeddings.npy"
        )
        self.doc_lookup = EmbeddingLookup(
            keys_path=path / "doc_keys.npy", embeddings_path=path / "doc_embeddings.npy"
        )

    def _network(self, **config_kwargs) -> ZeroRAGNetwork:
        network = ZeroRAGNetwork(
            peer_ids=[1, 2],
            query_lookup=self.query_lookup,
            doc_lookup=self.doc_lookup,
            config=SimulationConfig(**config_kwargs),
        )
        network.seed_peer_docs({1: [f"doc_{row}" for row in range(120)], 2: ["doc_0"]})
        return network

    def test_default_keeps_uncapped_scoring(self) -> None:
        network = self._network()
        self.assertIsNone(network.peers[1].advertisements)
        self.assertIsNone(network.advertisement_stats())

    def test_seeding_builds_advertisements_eagerly(self) -> None:
        network = self._network(advertisement_size=4)
        ads = network.peers[1].advertisements
        self.assertTrue(ads.is_built)
        self.assertEqual(len(ads.doc_ids), 4)
        stats = network.advertisement_stats()
        self.assertEqual(stats["peers"], 2)
        self.assertEqual(stats["builds"], 2)
        self.assertEqual(stats["advertised_docs_max"], 4)
        self.assertEqual(stats["advertised_docs_min"], 1)
        self.assertEqual(stats["build_comparisons"], ads.build_comparisons)

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            SimulationConfig(advertisement_size=-1)


if __name__ == "__main__":
    unittest.main()
