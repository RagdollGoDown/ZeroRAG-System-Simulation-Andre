"""How LSH bucket traffic spreads, for the three bucketed structures.

Three per-peer structures hash queries into ``2**num_hash`` LSH buckets:

* ``routed_query_memory`` (``--routed-query-memory catapult_buckets``),
* ``start_key_cache`` (``--start-key-cache catapult_buckets``),
* ``local_catapults`` (``--document-index vamana_catapults``).

Each keeps a ``BucketTraffic``: lookups and insertions per bucket. Bucket sizes
alone cannot show an overused bucket, since every bucket is capped and evicts
its least recently used entry; traffic can.

Whether bucket ``i`` means the same thing on every peer depends on the structure:

* local catapults: every peer's graph hashes with the same seed (the
  ``CatapultGraphDocumentIndex`` default), so bucket ``i`` is the same region
  of query space on every peer and per-bucket counts add up across peers;
* routed-query memory and start-key cache: each peer draws its own
  hyperplanes (``ZeroRAGNetwork._lsh_seed``, seeded by peer id), so bucket
  ``i`` is a different region on each peer. Their per-peer spread
  (``per_peer_lookups``) is meaningful, but the network-wide ``per_bucket``
  arrays and window snapshots add up unrelated regions: read their spread as
  load balance across bucket indices, not as traffic to one part of query
  space.

What counts as a lookup / insertion:

* routed-query memory: one lookup per query a peer scores, one insertion per
  query it remembers;
* start-key cache: one lookup per peer the querier asks keys for, one
  insertion per ``(peer, doc)`` pair it records;
* local catapults: every graph search reads its bucket and caches its best
  result there, so one lookup and one insertion per search. Finding the
  bucket hashes the query once more (``VamanaIndex.bucket_of``), as
  measurement only: it is not counted as cost.

``BucketTraffic`` optionally also adds lookups to a network-wide array, which
``ZeroRAGNetwork`` snapshots every ``metrics_window`` events to show how the
spread changes over the run. In ``epoch_parallel`` runs, counts made inside
forked workers are lost with them.
"""

from __future__ import annotations

import math

import numpy as np


class BucketTraffic:
    """Lookups and insertions per LSH bucket for one structure of one peer."""

    __slots__ = ("num_buckets", "lookups", "inserts", "_shared_lookups")

    def __init__(self, num_buckets: int, shared_lookups: np.ndarray | None = None) -> None:
        self.num_buckets = num_buckets
        # Allocated on first use: most peers in a large network touch few buckets.
        self.lookups: np.ndarray | None = None
        self.inserts: np.ndarray | None = None
        self._shared_lookups = shared_lookups

    def _counts(self, name: str) -> np.ndarray:
        counts = getattr(self, name)
        if counts is None:
            counts = np.zeros(self.num_buckets, dtype=np.int64)
            setattr(self, name, counts)
        return counts

    def lookup(self, signature: int) -> None:
        self._counts("lookups")[signature] += 1
        if self._shared_lookups is not None:
            self._shared_lookups[signature] += 1

    def insert(self, signature: int, count: int = 1) -> None:
        self._counts("inserts")[signature] += count


def distribution_summary(counts: np.ndarray) -> dict[str, float | int | None]:
    """How evenly ``counts`` spread over buckets.

    ``top_share``: share of the busiest bucket. ``effective_buckets``: exp of the
    entropy, i.e. the number of equally used buckets with the same spread (1 when
    everything lands in one bucket, ``len(counts)`` when perfectly even).
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return {
            "total": 0,
            "buckets_used": 0,
            "top_bucket": None,
            "top_share": None,
            "effective_buckets": None,
        }
    shares = counts / total
    nonzero = shares[shares > 0]
    entropy = float(-(nonzero * np.log(nonzero)).sum())
    return {
        "total": int(total),
        "buckets_used": int((counts > 0).sum()),
        "top_bucket": int(np.argmax(counts)),
        "top_share": float(shares.max()),
        "effective_buckets": float(math.exp(entropy)),
    }


def _stat_block(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "max": float(array.max()),
    }


def structure_summary(
    traffics: list[BucketTraffic],
    final_sizes: list[list[int]],
    *,
    num_buckets: int,
    windows: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Network-wide and per-peer spread of one structure's bucket traffic."""
    lookups = np.zeros(num_buckets, dtype=np.int64)
    inserts = np.zeros(num_buckets, dtype=np.int64)
    sizes = np.zeros(num_buckets, dtype=np.int64)
    peer_top_shares: list[float] = []
    peer_effective: list[float] = []
    peer_used: list[float] = []
    for traffic in traffics:
        if traffic.inserts is not None:
            inserts += traffic.inserts
        if traffic.lookups is None:
            continue
        lookups += traffic.lookups
        summary = distribution_summary(traffic.lookups)
        peer_top_shares.append(summary["top_share"])
        peer_effective.append(summary["effective_buckets"])
        peer_used.append(summary["buckets_used"])
    for peer_sizes in final_sizes:
        if len(peer_sizes) == num_buckets:
            sizes += np.asarray(peer_sizes, dtype=np.int64)
    return {
        "num_buckets": num_buckets,
        "lookups": {**distribution_summary(lookups), "per_bucket": lookups.tolist()},
        "inserts": {**distribution_summary(inserts), "per_bucket": inserts.tolist()},
        "final_sizes": {**distribution_summary(sizes), "per_bucket": sizes.tolist()},
        "per_peer_lookups": {
            "peers": len(peer_top_shares),
            "top_share": _stat_block(peer_top_shares),
            "effective_buckets": _stat_block(peer_effective),
            "buckets_used": _stat_block(peer_used),
        },
        "windows": windows or [],
    }
