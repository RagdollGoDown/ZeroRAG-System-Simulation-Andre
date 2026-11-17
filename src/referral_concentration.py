"""How concentrated routing gets: referral sources, repeats and coverage.

Tests whether a large routed-query memory over-focuses routing: remembered
queries crowd out the advertisement referrals that point at document holders
(the source this codebase tags ``"replica"``), peers that asked similar
questions keep referring each other, and walks end with an empty frontier
before reaching every peer that holds a relevant document.

Two levels, both sequential-only (``epoch_parallel`` workers bypass the
walk wrapper, so their walk-level counters stay 0):

* per response, counted by the answering peer in ``note_response_referrals``:
  where its top-``r`` referrals came from, how the best remembered query
  scores against the best advertisement, and how often several remembered
  queries point at the same peer;
* per walk, counted by ``ReferralWalk`` on the querier's side: referrals to
  peers already queried, how many peers holding a
  relevant document were queried, and, per relevant-doc rank (``RankedHolders``),
  how many referrals named a holder of that doc and how many of its holders
  were queried (see ``ZeroRAGNetwork.process_event``).

Both live on ``VectorComparisonCounts`` and
reach ``QueryLog`` / ``MetricsTracker`` by name through
``src.metrics.CONCENTRATION_FIELDS``, like the usage counters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from src.peer import Referral, VectorComparisonCounts

ROUTED_QUERY_SOURCE = "routed_query"


def note_response_referrals(
    counts: VectorComparisonCounts,
    *,
    referrals: Sequence[Referral],
    advertisement_referrals: Sequence[Referral],
    routed_referrals: Sequence[Referral],
    exclude_peer_id: int | None,
) -> None:
    """Count one response's referral mix.

    ``referrals`` is what the peer returned (top ``r``, one per peer, over both
    sources). ``advertisement_referrals`` are its raw advertisement matches, one
    per neighbor; ``routed_referrals`` its raw routed-query-memory matches above
    the similarity threshold, one per remembered query.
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

    advertisements = [
        referral for referral in advertisement_referrals if referral.peer_id != exclude_peer_id
    ]
    if candidates and advertisements:
        counts.responses_with_both_sources += 1
        counts.top_similarity_gap_sum += max(
            referral.similarity for referral in candidates
        ) - max(referral.similarity for referral in advertisements)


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

    __slots__ = ("counts", "ranked_holders", "queried")

    def __init__(
        self,
        counts: VectorComparisonCounts,
        ranked_holders: RankedHolders | None = None,
    ) -> None:
        self.counts = counts
        self.ranked_holders = ranked_holders
        self.queried: set[int] = set()
        if ranked_holders is not None:
            counts.referrals_by_relevant_rank = [0] * len(ranked_holders)

    def observe(self, peer_id: int, referrals: Iterable[Referral]) -> None:
        """Record that ``peer_id`` was queried and answered with ``referrals``."""
        self.queried.add(peer_id)
        for referral in referrals:
            if referral.peer_id in self.queried:
                self.counts.referrals_to_queried_peers += 1
            if self.ranked_holders is not None:
                for rank in self.ranked_holders.ranks_by_peer.get(referral.peer_id, ()):
                    self.counts.referrals_by_relevant_rank[rank] += 1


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
