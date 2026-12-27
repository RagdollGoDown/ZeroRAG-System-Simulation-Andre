from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import faiss  # noqa: F401
except ImportError:  # pragma: no cover - depends on the environment
    faiss = None

from src.data_root import resolve_dataset_dir
from src.dataset import (
    RELEVANT_DOC_IDS_BY_QID_FILENAME,
    load_query_events,
    load_relevant_doc_ids_by_qid,
    load_searchable_query_annotations,
)

PEERS, QUERIES_PER_PEER, DOCS_PER_PEER, DIM = 12, 4, 25, 16
GT_K, RELEVANT_K = 15, 5


class UniformResolverTests(unittest.TestCase):
    def test_env_override_resolves_uniform_dataset(self) -> None:
        saved = os.environ.get("LOW_COORD_DHT_DATA_ROOT")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["LOW_COORD_DHT_DATA_ROOT"] = tmp
                resolved, source = resolve_dataset_dir("uniform", return_source=True)
                self.assertEqual(source, "env_override")
                self.assertEqual(resolved, Path(tmp) / "uniform")
        finally:
            if saved is None:
                os.environ.pop("LOW_COORD_DHT_DATA_ROOT", None)
            else:
                os.environ["LOW_COORD_DHT_DATA_ROOT"] = saved


@unittest.skipIf(faiss is None, "faiss is not installed")
class UniformPrecomputeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.out = Path(self.temp_dir.name) / "uniform"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _precompute(self, out: Path, seed: int = 7) -> dict:
        import precompute_uniform

        args = precompute_uniform.build_parser().parse_args([
            "--output-dir", str(out),
            "--num-peers", str(PEERS),
            "--queries-per-peer", str(QUERIES_PER_PEER),
            "--docs-per-peer", str(DOCS_PER_PEER),
            "--dim", str(DIM),
            "--gt-k", str(GT_K),
            "--relevant-k", str(RELEVANT_K),
            "--seed", str(seed),
            "--threads", "1",
        ])
        return precompute_uniform.precompute(args)

    def test_vectors_are_normalised_draws_from_the_cube(self) -> None:
        from precompute_uniform import random_unit_vectors

        whole = random_unit_vectors(1000, DIM, np.random.default_rng(3))
        chunked = random_unit_vectors(1000, DIM, np.random.default_rng(3), chunk=7)
        np.testing.assert_array_equal(whole, chunked)
        np.testing.assert_allclose(np.linalg.norm(whole, axis=1), 1.0, rtol=1e-5)
        # Normalising a centred cube draw keeps the mean direction near zero.
        self.assertLess(np.abs(whole.mean(axis=0)).max(), 0.1)

    def test_every_peer_owns_docs_per_peer_docs_and_every_doc_one_owner(self) -> None:
        self._precompute(self.out)
        with gzip.open(self.out / "peer_future_doc_ids.json.gz", "rt", encoding="utf-8") as handle:
            inventory = json.load(handle)
        self.assertEqual(sorted(inventory, key=int), [str(p) for p in range(PEERS)])
        owned = [doc for docs in inventory.values() for doc in docs]
        self.assertTrue(all(len(docs) == DOCS_PER_PEER for docs in inventory.values()))
        self.assertEqual(len(owned), len(set(owned)))
        self.assertEqual(set(owned), {str(d) for d in range(PEERS * DOCS_PER_PEER)})
        for peer, docs in inventory.items():
            self.assertTrue(all(int(doc) // DOCS_PER_PEER == int(peer) for doc in docs))

    def test_ground_truth_targets_and_relevant_docs_are_exact(self) -> None:
        self._precompute(self.out)
        emb = self.out / "embeddings"
        docs = np.load(emb / "doc_embeddings.npy")
        queries = np.load(emb / "query_embeddings.npy")
        doc_keys = np.load(emb / "doc_keys.npy")
        self.assertEqual(docs.shape, (PEERS * DOCS_PER_PEER, DIM))
        self.assertEqual(queries.shape, (PEERS * QUERIES_PER_PEER, DIM))
        np.testing.assert_array_equal(doc_keys, np.arange(len(docs)).astype(str))

        expected = np.argsort(-(queries @ docs.T), axis=1, kind="stable")[:, :RELEVANT_K]
        relevant = load_relevant_doc_ids_by_qid(self.out / RELEVANT_DOC_IDS_BY_QID_FILENAME)
        events = load_query_events(self.out / "events.csv", progress_interval=0)
        self.assertEqual(len(events), PEERS * QUERIES_PER_PEER)
        for event in events:
            self.assertEqual(event.user_id, event.qid // QUERIES_PER_PEER)
            self.assertEqual(relevant[event.qid], frozenset(str(d) for d in expected[event.qid]))
            self.assertEqual(event.clicked_doc_id, str(expected[event.qid, 0]))

    def test_searchable_means_another_peer_owns_the_target(self) -> None:
        summary = self._precompute(self.out)
        searchable = load_searchable_query_annotations(self.out / "seeded_searchable_queries.csv.gz")
        events = load_query_events(self.out / "events.csv", progress_interval=0)
        for event in events:
            owner = int(event.clicked_doc_id) // DOCS_PER_PEER
            self.assertEqual(searchable[event.qid], owner != event.user_id)
        self.assertEqual(summary["counts"]["searchable_events"], sum(searchable.values()))

    def test_randomized_trace_is_a_permutation_of_the_events(self) -> None:
        self._precompute(self.out)
        ordered = load_query_events(self.out / "events.csv", progress_interval=0)
        shuffled = load_query_events(self.out / "metadata_seeded_randomized.csv.gz", progress_interval=0)
        self.assertEqual(sorted(e.qid for e in shuffled), [e.qid for e in ordered])
        self.assertNotEqual([e.qid for e in shuffled], [e.qid for e in ordered])
        by_qid = {e.qid: (e.user_id, e.query_text, e.clicked_doc_id) for e in ordered}
        for event in shuffled:
            self.assertEqual(by_qid[event.qid], (event.user_id, event.query_text, event.clicked_doc_id))

    def test_manifest_and_summary_describe_the_outputs(self) -> None:
        summary = self._precompute(self.out)
        manifest = json.loads((self.out / "embeddings" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["dataset"], "uniform")
        self.assertTrue(manifest["embeddings_l2_normalized"])
        self.assertEqual(manifest["doc_count"], PEERS * DOCS_PER_PEER)
        self.assertEqual(manifest["query_count"], PEERS * QUERIES_PER_PEER)
        self.assertEqual(len(np.load(manifest["query_keys_path"])), manifest["query_count"])
        on_disk = json.loads((self.out / "uniform_precompute_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["parameters"], summary["parameters"])
        self.assertEqual(summary["parameters"]["docs_per_peer"], DOCS_PER_PEER)
        self.assertEqual(summary["docs_per_peer"]["mean"], DOCS_PER_PEER)

    def test_same_seed_same_dataset_other_seed_different(self) -> None:
        self._precompute(self.out, seed=7)
        again = Path(self.temp_dir.name) / "again"
        other = Path(self.temp_dir.name) / "other"
        self._precompute(again, seed=7)
        self._precompute(other, seed=8)
        for name in ("doc_embeddings.npy", "query_embeddings.npy"):
            first = np.load(self.out / "embeddings" / name)
            np.testing.assert_array_equal(first, np.load(again / "embeddings" / name))
            self.assertFalse(np.array_equal(first, np.load(other / "embeddings" / name)))
        for name in ("events.csv", "metadata_seeded_randomized.csv.gz"):
            self.assertEqual(
                _read_lines(self.out / name), _read_lines(again / name)
            )


def _read_lines(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return handle.read().splitlines()


if __name__ == "__main__":
    unittest.main()
