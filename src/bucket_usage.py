"""How LSH bucket traffic spreads in the bucketed routed-query memory.

With ``--routed-query-memory catapult_buckets`` each peer hashes queries into
``2**num_hash`` LSH buckets and keeps a ``BucketTraffic``: one lookup per query
it scores, one insertion per query it remembers. Bucket sizes alone cannot show
an overused bucket, since every bucket is capped and evicts its least recently
used entry; traffic can.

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

    def insert(self, signature: int) -> None:
        self._counts("inserts")[signature] += 1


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
