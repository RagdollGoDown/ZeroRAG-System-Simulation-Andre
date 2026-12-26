from __future__ import annotations

import argparse
import csv
import gzip
import json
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

from precompute_tripclick import (  # noqa: E402
    HOT_TOPIC_INJECTIONS_FILENAME,
    build_inventories,
    hot_topic_doc_sets,
    inject_hot_topic,
    parse_hot_topic,
    sample_trace,
    select_hot_topic,
)

TOPICS, ROWS_PER_TOPIC, GT_K, RELEVANT_K = 6, 8, 15, 5
PEERS, QUERIES_PER_PEER = 30, 10


def _toy_trace(seed: int = 0):
    """Six topics whose ground truth uses disjoint doc ranges, so each topic owns its docs."""

    rng = np.random.default_rng(seed)
    rows = TOPICS * ROWS_PER_TOPIC
    gt_ids = np.empty((rows, GT_K), dtype=np.int32)
    for row in range(rows):
        topic = row // ROWS_PER_TOPIC
        gt_ids[row] = topic * 1000 + rng.choice(40, size=GT_K, replace=False)
    pools = [np.arange(t * ROWS_PER_TOPIC, (t + 1) * ROWS_PER_TOPIC) for t in range(TOPICS)]
    user_ids, topic_ids, source_rows, _ = sample_trace(
        peer_count=PEERS,
        queries_per_peer=QUERIES_PER_PEER,
        pools=pools,
        concentration=2.0,
        topic_choice="uniform",
        rng=rng,
    )
    targets, distractors, _ = build_inventories(
        user_ids=user_ids,
        source_rows=source_rows,
        gt_ids=gt_ids,
        peer_count=PEERS,
        distractors_per_peer=5,
        rank_start=RELEVANT_K + 1,
        rank_end=GT_K,
        rng=rng,
    )
    event_order = np.random.default_rng(seed + 4).permutation(user_ids.size)
    return {
        "gt_ids": gt_ids,
        "pools_by_topic": {t: pool for t, pool in enumerate(pools)},
        "user_ids": user_ids,
        "topic_ids": topic_ids,
        "source_rows": source_rows,
        "targets": targets,
        "distractors": distractors,
        "event_order": event_order,
    }


def _inject(toy, *, topic=None, holders=4, fraction=0.3, max_docs=10_000, seed=1):
    return inject_hot_topic(
        topic_ids=toy["topic_ids"],
        source_rows=toy["source_rows"],
        event_order=toy["event_order"],
        pools_by_topic=toy["pools_by_topic"],
        gt_ids=toy["gt_ids"],
        relevant_k=RELEVANT_K,
        targets_by_peer=toy["targets"],
        distractors_by_peer=toy["distractors"],
        peer_count=PEERS,
        requested_topic=topic,
        max_docs=max_docs,
        start_fraction=0.4,
        end_fraction=0.6,
        query_fraction=fraction,
        holder_count=holders,
        rng=np.random.default_rng(seed),
    )


def _quietest_topic(toy) -> int:
    """Topic with the fewest queries inside the [0.4, 0.6) window, so a 0.3 burst always fits."""

    n = toy["event_order"].size
    window = toy["topic_ids"][toy["event_order"][int(n * 0.4) : int(n * 0.6)]]
    return int(np.argmin(np.bincount(window, minlength=TOPICS)))


class HotTopicInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.toy = _toy_trace()
        self.topic = _quietest_topic(self.toy)
        self.burst = _inject(self.toy, topic=self.topic)

    def test_window_holds_the_requested_fraction_of_hot_queries(self) -> None:
        burst, order = self.burst, self.toy["event_order"]
        window = order[burst.start_index : burst.end_index]
        hot_in_window = int((burst.topic_ids[window] == self.topic).sum())
        self.assertEqual(hot_in_window, round(0.3 * window.size))
        self.assertEqual(burst.positions.size, hot_in_window)
        self.assertEqual(burst.source_rows.size, self.toy["source_rows"].size)

    def test_only_window_slots_are_overwritten_with_pool_queries(self) -> None:
        burst, toy = self.burst, self.toy
        changed = np.flatnonzero(burst.topic_ids != toy["topic_ids"])
        positions = np.argsort(toy["event_order"])[changed]
        self.assertTrue(np.all((positions >= burst.start_index) & (positions < burst.end_index)))
        self.assertTrue(np.isin(burst.source_rows[changed], toy["pools_by_topic"][self.topic]).all())
        unchanged = np.setdiff1d(np.arange(toy["source_rows"].size), changed)
        np.testing.assert_array_equal(burst.source_rows[unchanged], toy["source_rows"][unchanged])

    def test_hot_docs_leave_every_inventory(self) -> None:
        hot = set(self.burst.hot_docs.tolist())
        expected = set(np.unique(self.toy["gt_ids"][self.toy["pools_by_topic"][self.topic], :RELEVANT_K]).tolist())
        self.assertEqual(hot, expected)
        for peer in range(PEERS):
            self.assertFalse(hot & self.burst.targets_by_peer[peer])
            self.assertFalse(hot & set(self.burst.distractors_by_peer[peer]))

    def test_r_holders_for_the_whole_topic_receive_every_doc_at_window_start(self) -> None:
        burst = self.burst
        self.assertEqual(len(set(burst.holders.tolist())), 4)
        pairs = {(item["peer_id"], item["doc_id"]) for item in burst.injections}
        expected = {(int(p), str(int(d))) for p in burst.holders for d in burst.hot_docs}
        self.assertEqual(pairs, expected)
        self.assertEqual({item["event_index"] for item in burst.injections}, {burst.start_index})

    def test_holders_avoid_former_owners_when_possible(self) -> None:
        hot = set(self.burst.hot_docs.tolist())
        former = {
            peer for peer in range(PEERS)
            if hot & self.toy["targets"][peer] or hot & set(self.toy["distractors"][peer])
        }
        if PEERS - len(former) >= 4:
            self.assertFalse(former & set(self.burst.holders.tolist()))
            self.assertFalse(self.burst.summary["holders_drawn_from_all_peers"])

    def test_inputs_are_not_modified(self) -> None:
        fresh = _toy_trace()
        np.testing.assert_array_equal(self.toy["topic_ids"], fresh["topic_ids"])
        np.testing.assert_array_equal(self.toy["source_rows"], fresh["source_rows"])
        self.assertEqual(self.toy["targets"], fresh["targets"])
        self.assertEqual(self.toy["distractors"], fresh["distractors"])

    def test_same_seed_gives_same_burst(self) -> None:
        again = _inject(_toy_trace(), topic=self.topic)
        np.testing.assert_array_equal(again.source_rows, self.burst.source_rows)
        np.testing.assert_array_equal(again.holders, self.burst.holders)

    def test_window_already_fuller_than_target_is_rejected(self) -> None:
        n = self.toy["event_order"].size
        window = self.toy["topic_ids"][self.toy["event_order"][int(n * 0.4) : int(n * 0.6)]]
        counts = np.bincount(window, minlength=TOPICS)
        busiest = int(np.argmax(counts))
        self.assertGreater(counts[busiest], 1)
        one_slot = 1.0 / window.size  # target of exactly one hot query
        with self.assertRaisesRegex(ValueError, "already holds"):
            _inject(self.toy, topic=busiest, fraction=one_slot)

    def test_zero_hot_queries_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no hot-topic queries"):
            _inject(self.toy, topic=self.topic, fraction=1e-9)


class HotTopicSelectionTests(unittest.TestCase):
    def test_random_choice_respects_max_docs(self) -> None:
        doc_sets = {0: np.arange(5), 1: np.arange(50), 2: np.arange(8)}
        picks = {select_hot_topic(doc_sets, requested=None, max_docs=10, rng=np.random.default_rng(s)) for s in range(40)}
        self.assertEqual(picks, {0, 2})

    def test_requested_topic_and_errors(self) -> None:
        doc_sets = {0: np.arange(5), 3: np.arange(50)}
        self.assertEqual(select_hot_topic(doc_sets, requested=3, max_docs=1, rng=np.random.default_rng(0)), 3)
        with self.assertRaises(ValueError):
            select_hot_topic(doc_sets, requested=7, max_docs=100, rng=np.random.default_rng(0))
        with self.assertRaises(ValueError):
            select_hot_topic(doc_sets, requested=None, max_docs=1, rng=np.random.default_rng(0))

    def test_doc_sets_cover_relevant_k_only(self) -> None:
        gt = np.asarray([[1, 2, 9], [2, 3, 9]], dtype=np.int32)
        sets = hot_topic_doc_sets({0: np.asarray([0, 1])}, gt, relevant_k=2)
        np.testing.assert_array_equal(sets[0], [1, 2, 3])

    def test_parse_hot_topic(self) -> None:
        self.assertIsNone(parse_hot_topic("none"))
        self.assertEqual(parse_hot_topic("Random"), "random")
        self.assertEqual(parse_hot_topic("12"), 12)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_hot_topic("hot")


@unittest.skipIf(faiss is None, "faiss is not installed")
class HotTopicPrecomputeTests(unittest.TestCase):
    """End to end on tiny random matrices: the artifacts the simulator reads."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.queries = root / "queries.npy"
        self.docs = root / "docs.npy"
        np.save(self.queries, rng.standard_normal((400, 16)).astype(np.float32))
        np.save(self.docs, rng.standard_normal((600, 16)).astype(np.float32))
        self.root = root

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, out: Path, *extra: str) -> dict:
        import precompute_tripclick

        args = precompute_tripclick.build_parser().parse_args([
            "--query-source", str(self.queries),
            "--doc-source", str(self.docs),
            "--output-dir", str(out),
            "--num-queries", "400",
            "--gt-k", "15",
            "--relevant-k", "5",
            "--num-topics", "40",
            "--num-peers", "40",
            "--queries-per-peer", "10",
            "--distractors-per-peer", "5",
            "--distractor-rank-start", "6",
            "--distractor-rank-end", "15",
            "--threads", "1",
            *extra,
        ])
        return precompute_tripclick.precompute(args)

    def test_hot_topic_artifacts(self) -> None:
        out = self.root / "hot"
        summary = self._run(out, "--hot-topic", "random", "--hot-holders", "3",
                            "--hot-max-docs", "1000", "--hot-query-fraction", "0.5")
        hot = summary["hot_topic"]
        start, end = hot["start_event_index"], hot["end_event_index"]

        with gzip.open(out / HOT_TOPIC_INJECTIONS_FILENAME, "rt", encoding="utf-8") as handle:
            injections = json.load(handle)
        self.assertEqual(len(injections), hot["hot_doc_count"] * 3)
        self.assertEqual({item["event_index"] for item in injections}, {start})
        hot_docs = {item["doc_id"] for item in injections}

        # Injected docs must be embedded or network.py silently skips them.
        doc_keys = set(np.load(out / "embeddings" / "doc_keys.npy").tolist())
        self.assertTrue(hot_docs <= doc_keys)

        with gzip.open(out / "peer_future_doc_ids.json.gz", "rt", encoding="utf-8") as handle:
            inventories = json.load(handle)
        self.assertFalse(hot_docs & {doc for docs in inventories.values() for doc in docs})

        # Only the randomized order is written; its window holds the burst.
        self.assertFalse((out / "events.csv").exists())
        self.assertFalse((out / "events_log_order.csv.gz").exists())
        with gzip.open(out / "query_topics.csv.gz", "rt", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        in_window = [r for r in rows if r["phase"] == "burst"]
        self.assertEqual(len(in_window), end - start)
        self.assertEqual(sum(r["is_drift_topic"] == "true" for r in in_window), round(0.5 * (end - start)))
        self.assertTrue(all(start <= int(r["event_index"]) < end for r in in_window))

        query_keys = set(np.load(out / "embeddings" / "query_keys.npy").tolist())
        self.assertTrue({r["query"] for r in rows} <= query_keys)

    def test_default_run_writes_no_injections_and_removes_stale_ones(self) -> None:
        out = self.root / "plain"
        out.mkdir()
        (out / HOT_TOPIC_INJECTIONS_FILENAME).write_bytes(b"stale")
        summary = self._run(out)
        self.assertNotIn("hot_topic", summary)
        self.assertFalse((out / HOT_TOPIC_INJECTIONS_FILENAME).exists())
        self.assertTrue((out / "events.csv").exists())


if __name__ == "__main__":
    unittest.main()
