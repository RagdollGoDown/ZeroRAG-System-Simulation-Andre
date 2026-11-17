"""How concentrated routing gets: referral sources, repeats and coverage.

Tests whether a large routed-query memory over-focuses routing: remembered
queries crowd out the replica (advertisement) referrals that point at document
holders, peers that asked similar questions keep referring each other, and
walks end with an empty frontier before reaching every peer that holds a
relevant document.

Three levels, all sequential-only (``epoch_parallel`` workers bypass the
walk wrapper, so their walk-level counters stay 0):

* per response, counted by the answering peer in ``note_response_referrals``:
  where its top-``r`` referrals came from, how many replica referrals the
  routed-query memory pushed out of the top ``r``, and how often several
  remembered queries point at the same peer;
* per walk, counted by ``ReferralWalk`` on the querier's side: distinct peers
  referred, referrals to peers already queried, how many peers holding a
  relevant document were queried, and, per relevant-doc rank (``RankedHolders``),
  how many referrals named a holder of that doc and how many of its holders
  were queried (see ``ZeroRAGNetwork.process_event``);
* network-wide, in ``ReferralTraffic``: how unevenly referrals spread over
  peers per metrics window, and at the end of a run how many distinct peers
  each routed-query memory points at (``memory_diversity``).

Per-response and per-walk counters live on ``VectorComparisonCounts`` and
reach ``QueryLog`` / ``MetricsTracker`` by name through
``src.metrics.CONCENTRATION_FIELDS``, like the usage counters.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from src.peer import Referral, RoutedQuery, VectorComparisonCounts

ROUTED_QUERY_SOURCE = "routed_query"


def note_response_referrals(
    counts: VectorComparisonCounts,
    *,
    referrals: Sequence[Referral],
    replica_only_referrals: Sequence[Referral],
    routed_referrals: Sequence[Referral],
    exclude_peer_id: int | None,
) -> None:
    """Count one response's referral mix.

    ``referrals`` is what the peer returned (top ``r``, one per peer, over both
    sources); ``replica_only_referrals`` is the top ``r`` it would have returned
    from replica referrals alone; ``routed_referrals`` are the raw
    routed-query-memory matches above the similarity threshold, one per
    remembered query.
    """
    counts.referral_responses += 1
    counts.referrals_returned += len(referrals)
    counts.routed_query_referrals += sum(
        1 for referral in referrals if referral.source == ROUTED_QUERY_SOURCE
    )
    if referrals and referrals[0].source == ROUTED_QUERY_SOURCE:
        counts.responses_top_referral_routed_query += 1

    candidates = [
        referral for referral in routed_referrals if referral.peer_id != exclude_peer_id
    ]
    counts.routed_query_candidates += len(candidates)
    counts.routed_query_candidate_repeats += len(candidates) - len(
        {referral.peer_id for referral in candidates}
    )

    if candidates:
        returned_peer_ids = {referral.peer_id for referral in referrals}
        counts.replica_referrals_displaced += sum(
            1 for referral in replica_only_referrals if referral.peer_id not in returned_peer_ids
        )
    if candidates and replica_only_referrals:
        counts.responses_with_both_sources += 1
        counts.top_similarity_gap_sum += max(
            referral.similarity for referral in candidates
        ) - max(referral.similarity for referral in replica_only_referrals)


def rank_relevant_docs(
    query_embedding: np.ndarray,
    doc_ids: Iterable[str],
    embedding_of: Callable[[str], np.ndarray],
) -> list[str]:
    """``doc_ids`` most similar to the query first (cosine; ties by doc id).

    Relevant docs are loaded as a frozenset, so this rebuilds their exact top-k
    order: rank 0 is the most relevant doc.
    """
    query = np.asarray(query_embedding, dtype=np.float64)
    query_norm = float(np.linalg.norm(query)) or 1.0
    scored = []
    for doc_id in doc_ids:
        doc = np.asarray(embedding_of(doc_id), dtype=np.float64)
        similarity = float(query @ doc) / (query_norm * (float(np.linalg.norm(doc)) or 1.0))
        scored.append((-similarity, doc_id))
    return [doc_id for _, doc_id in sorted(scored)]


class RankedHolders:
    """Peers holding each relevant doc, indexed by the doc's rank for this query.

    Built before the walk (ownership only changes after it). A peer holding
    several relevant docs appears under each of their ranks.
    """

    __slots__ = ("holders_by_rank", "ranks_by_peer")

    def __init__(self, holders_by_rank: Sequence[Iterable[int]]) -> None:
        self.holders_by_rank = [set(holders) for holders in holders_by_rank]
        self.ranks_by_peer: dict[int, list[int]] = {}
        for rank, holders in enumerate(self.holders_by_rank):
            for peer_id in holders:
                self.ranks_by_peer.setdefault(peer_id, []).append(rank)

    def __len__(self) -> int:
        return len(self.holders_by_rank)


class ReferralWalk:
    """The querier's view of one walk: who was queried and who got referred."""

    __slots__ = ("counts", "traffic", "ranked_holders", "queried", "referred")

    def __init__(
        self,
        counts: VectorComparisonCounts,
        traffic: ReferralTraffic | None = None,
        ranked_holders: RankedHolders | None = None,
    ) -> None:
        self.counts = counts
        self.traffic = traffic
        self.ranked_holders = ranked_holders
        self.queried: set[int] = set()
        self.referred: set[int] = set()
        if ranked_holders is not None:
            counts.referrals_by_relevant_rank = [0] * len(ranked_holders)

    def observe(self, peer_id: int, referrals: Iterable[Referral]) -> None:
        """Record that ``peer_id`` was queried and answered with ``referrals``."""
        self.queried.add(peer_id)
        for referral in referrals:
            if referral.peer_id in self.queried:
                self.counts.referrals_to_queried_peers += 1
            self.referred.add(referral.peer_id)
            if self.ranked_holders is not None:
                for rank in self.ranked_holders.ranks_by_peer.get(referral.peer_id, ()):
                    self.counts.referrals_by_relevant_rank[rank] += 1
            if self.traffic is not None:
                self.traffic.note(referral.peer_id)
        self.counts.distinct_peers_referred = len(self.referred)


def note_holder_coverage(
    counts: VectorComparisonCounts,
    *,
    holder_peer_ids: Iterable[int],
    queried_peer_ids: Iterable[int],
    ranked_holders: RankedHolders | None = None,
) -> None:
    """Peers holding a relevant document, and how many of them the walk queried.

    With ``ranked_holders``, also per relevant-doc rank.
    """
    holders = set(holder_peer_ids)
    queried = set(queried_peer_ids)
    counts.relevant_holders = len(holders)
    counts.relevant_holders_reached = len(holders & queried)
    if ranked_holders is not None:
        counts.holders_by_relevant_rank = [len(rank) for rank in ranked_holders.holders_by_rank]
        counts.holders_reached_by_relevant_rank = [
            len(rank & queried) for rank in ranked_holders.holders_by_rank
        ]


def concentration_summary(counts: np.ndarray, population: int) -> dict[str, float | int | None]:
    """How unevenly ``counts`` (one entry per peer that got any) spread over ``population`` peers.

    Peers that got nothing count as zeros. ``gini``: 0 when every peer gets the
    same, near 1 when one peer gets everything. ``top_1pct_share``: share going
    to the busiest 1% of the population (at least one peer).
    ``effective_peers``: exp of the entropy, as ``effective_buckets`` in
    :func:`src.bucket_usage.distribution_summary`.
    """
    values = np.asarray(counts, dtype=np.float64)
    total = float(values.sum())
    population = max(int(population), int(values.size))
    if total <= 0 or population == 0:
        return {
            "total": 0,
            "peers_referred": 0,
            "population": population,
            "top_share": None,
            "top_1pct_share": None,
            "gini": None,
            "effective_peers": None,
        }
    padded = np.zeros(population, dtype=np.float64)
    padded[: values.size] = values
    ascending = np.sort(padded)
    ranks = np.arange(1, population + 1, dtype=np.float64)
    gini = float((2.0 * (ranks * ascending).sum()) / (population * total) - (population + 1) / population)
    top_count = max(1, math.ceil(population / 100))
    shares = values[values > 0] / total
    entropy = float(-(shares * np.log(shares)).sum())
    return {
        "total": int(total),
        "peers_referred": int((values > 0).sum()),
        "population": population,
        "top_share": float(values.max() / total),
        "top_1pct_share": float(ascending[-top_count:].sum() / total),
        "gini": gini,
        "effective_peers": float(math.exp(entropy)),
    }


class ReferralTraffic:
    """Referrals each peer received network-wide, summarised per metrics window."""

    __slots__ = ("_window", "_overall", "windows")

    def __init__(self) -> None:
        self._window: Counter[int] = Counter()
        self._overall: Counter[int] = Counter()
        self.windows: list[dict[str, object]] = []

    def note(self, peer_id: int) -> None:
        self._window[peer_id] += 1

    @property
    def pending(self) -> bool:
        return bool(self._window)

    def snapshot(self, *, window_index: int, population: int) -> None:
        """Close the current window; ``window_index`` matches ``MetricsTracker.windows``."""
        self.windows.append(
            {
                "window_index": window_index,
                **concentration_summary(np.fromiter(self._window.values(), dtype=np.int64), population),
            }
        )
        self._overall.update(self._window)
        self._window = Counter()

    def summary(self, *, population: int) -> dict[str, object]:
        overall = self._overall + self._window
        return {
            "overall": concentration_summary(np.fromiter(overall.values(), dtype=np.int64), population),
            "windows": self.windows,
        }


def _stat_block(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def memory_diversity(memories: Iterable[object]) -> dict[str, object]:
    """Distinct peers each routed-query memory points at, read once at the end of a run.

    ``distinct_peer_share`` is distinct peers / entries, over memories holding
    at least one entry: 1 when every remembered query came from a different
    peer, low when a few peers fill the memory.
    """
    distinct: list[float] = []
    shares: list[float] = []
    for memory in memories:
        entries: list[RoutedQuery] = list(getattr(memory, "entries", []))
        if not entries:
            continue
        peer_count = len({entry.original_peer_id for entry in entries})
        distinct.append(float(peer_count))
        shares.append(peer_count / len(entries))
    return {
        "peers_with_entries": len(distinct),
        "distinct_peers": _stat_block(distinct),
        "distinct_peer_share": _stat_block(shares),
    }
