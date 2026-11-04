from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.peer import PeerResponse, Referral
from src.routing import (
    run_best_first_multi_relevant_search,
    run_best_first_search,
    run_fanout_multi_relevant_search,
    rank_search_hits,
    run_fanout_search,
    requests_until_retrieved,
)


def _response(
    peer_id: int,
    *,
    found: bool = False,
    referrals: list[Referral] | None = None,
    found_relevant_doc_ids: tuple[str, ...] = (),
    searched_docs: tuple[tuple[str, float], ...] = (),
) -> PeerResponse:
    """``searched_docs`` gives ``(doc_id, similarity)`` pairs, closest first."""
    return PeerResponse(
        queried_peer_id=peer_id,
        found=found,
        found_doc_id="target" if found else None,
        referrals=referrals or [],
        found_relevant_doc_ids=found_relevant_doc_ids,
        searched_doc_ids=tuple(doc_id for doc_id, _ in searched_docs),
        searched_doc_similarities=tuple(similarity for _, similarity in searched_docs),
    )


def _ref(peer_id: int, similarity: float) -> Referral:
    return Referral(
        peer_id=peer_id,
        closest_doc_id=f"doc_{peer_id}",
        similarity=similarity,
        source="test",
    )


class SearchBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        # Peer 2 holds the target; 3 also holds it; 4 is reachable after both.
        self.responses = {
            1: _response(1, referrals=[_ref(2, 0.9)]),
            2: _response(2, found=True, referrals=[_ref(3, 0.8)]),
            3: _response(3, found=True, referrals=[_ref(4, 0.7)]),
            4: _response(4),
        }

    def test_best_first_stops_on_found_by_default(self) -> None:
        result = run_best_first_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            query_peer=self.responses.__getitem__,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2])
        self.assertEqual(result.termination_reason, "found")
        self.assertEqual(result.requests_until_first_relevant, 2)

    def test_best_first_full_budget_keeps_first_finder(self) -> None:
        result = run_best_first_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            query_peer=self.responses.__getitem__,
            stop_on_found=False,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3, 4])
        self.assertEqual(result.result_symbol, "+")
        self.assertEqual(result.termination_reason, "exhausted")
        self.assertEqual(result.successful_peer_id, 2)
        self.assertEqual(result.best_known_peer_id, 2)
        self.assertEqual(result.requests_until_first_relevant, 2)

    def test_best_first_full_budget_ends_at_cap(self) -> None:
        result = run_best_first_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=3,
            query_peer=self.responses.__getitem__,
            stop_on_found=False,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3])
        self.assertEqual(result.termination_reason, "cap")
        self.assertEqual(result.result_symbol, "+")

    def test_best_first_full_budget_miss(self) -> None:
        result = run_best_first_search(
            querier_peer_id=1,
            target_doc_id="other",
            max_cycles=10,
            query_peer=self.responses.__getitem__,
            stop_on_found=False,
        )

        self.assertEqual(result.result_symbol, "-")
        self.assertIsNone(result.successful_peer_id)
        self.assertIsNone(result.requests_until_first_relevant)
        self.assertEqual(result.best_known_peer_id, 2)

    def test_fanout_full_budget_keeps_going_after_found_round(self) -> None:
        result = run_fanout_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            fanout=1,
            query_peer=self.responses.__getitem__,
            stop_on_found=False,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3, 4])
        self.assertEqual(result.termination_reason, "exhausted")
        self.assertEqual(result.successful_peer_id, 2)
        self.assertEqual(result.requests_until_first_relevant, 2)


class FanoutSearchTests(unittest.TestCase):
    def test_multi_relevant_best_first_continues_after_first_hit(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9)]),
            2: _response(2, found_relevant_doc_ids=("d2",), referrals=[_ref(3, 0.8)]),
            3: _response(3, found_relevant_doc_ids=("d3",)),
        }

        result = run_best_first_multi_relevant_search(
            querier_peer_id=1,
            max_cycles=10,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3])
        self.assertEqual(result.result_symbol, "+")
        self.assertEqual(result.retrieved_relevant_doc_ids, ("d2", "d3"))
        self.assertEqual(result.best_contributing_peer_id, 2)
        self.assertEqual(result.requests_until_first_relevant, 2)
        self.assertEqual(result.termination_reason, "exhausted")

    def test_multi_relevant_best_first_records_requests_per_retrieved_doc(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9)]),
            2: _response(2, found_relevant_doc_ids=("d1", "d2"), referrals=[_ref(3, 0.8)]),
            3: _response(3, found_relevant_doc_ids=("d2",), referrals=[_ref(4, 0.7)]),
            4: _response(4, found_relevant_doc_ids=("d3",)),
        }

        result = run_best_first_multi_relevant_search(
            querier_peer_id=1,
            max_cycles=10,
            query_peer=responses.__getitem__,
        )

        # d1 and d2 arrive together on request 2; the repeat of d2 adds nothing.
        self.assertEqual(result.requests_by_retrieved_count, (2, 2, 4))
        self.assertEqual(requests_until_retrieved(result, 1), 2)
        self.assertEqual(requests_until_retrieved(result, 3), 4)
        self.assertIsNone(requests_until_retrieved(result, 4))
        self.assertIsNone(requests_until_retrieved(result, 0))

    def test_multi_relevant_fanout_records_requests_per_retrieved_doc(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9), _ref(3, 0.8)]),
            2: _response(2, found_relevant_doc_ids=("d2",)),
            3: _response(3, found_relevant_doc_ids=("d3", "d4")),
        }

        result = run_fanout_multi_relevant_search(
            querier_peer_id=1,
            max_cycles=10,
            fanout=2,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.requests_by_retrieved_count, (2, 3, 3))

    def test_every_search_returns_the_merged_local_results_closest_first(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9), _ref(3, 0.8)]),
            2: _response(2, searched_docs=(("d_a", 0.7), ("d_b", 0.4))),
            3: _response(3, searched_docs=(("d_c", 0.95), ("d_a", 0.7), ("d_d", 0.4))),
        }
        # d_a ties: the copy of the first peer queried stays. d_b and d_d tie as well.
        expected = ((3, "d_c"), (2, "d_a"), (2, "d_b"), (3, "d_d"))
        searches = {
            "best_first": lambda: run_best_first_search(
                querier_peer_id=1,
                target_doc_id="none",
                max_cycles=10,
                query_peer=responses.__getitem__,
            ),
            "fanout": lambda: run_fanout_search(
                querier_peer_id=1,
                target_doc_id="none",
                max_cycles=10,
                fanout=2,
                query_peer=responses.__getitem__,
            ),
            "best_first_multi": lambda: run_best_first_multi_relevant_search(
                querier_peer_id=1, max_cycles=10, query_peer=responses.__getitem__
            ),
            "fanout_multi": lambda: run_fanout_multi_relevant_search(
                querier_peer_id=1,
                max_cycles=10,
                fanout=2,
                query_peer=responses.__getitem__,
            ),
        }
        for name, search in searches.items():
            with self.subTest(name):
                self.assertEqual(search().ranked_results, expected)

    def test_rank_search_hits_keeps_the_closest_copy_of_a_doc(self) -> None:
        hits = [(0.2, 2, "doc_a"), (0.9, 3, "doc_b"), (0.5, 4, "doc_a")]
        self.assertEqual(rank_search_hits(hits), ((3, "doc_b"), (4, "doc_a")))

    def test_multi_relevant_best_first_tracks_largest_contributor(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9), _ref(3, 0.8)]),
            2: _response(2, found_relevant_doc_ids=("d2",)),
            3: _response(3, found_relevant_doc_ids=("d3", "d4")),
        }

        result = run_best_first_multi_relevant_search(
            querier_peer_id=1,
            max_cycles=10,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.contributing_peer_ids, (2, 3))
        self.assertEqual(result.best_contributing_peer_id, 3)

    def test_multi_relevant_fanout_tracks_largest_contributor(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9), _ref(3, 0.8)]),
            2: _response(2, found_relevant_doc_ids=("d2",)),
            3: _response(3, found_relevant_doc_ids=("d3", "d4", "d5")),
        }

        result = run_fanout_multi_relevant_search(
            querier_peer_id=1,
            max_cycles=10,
            fanout=2,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.contributing_peer_ids, (2, 3))
        self.assertEqual(result.best_contributing_peer_id, 3)

    def test_fanout_queries_top_candidates_by_similarity_then_peer_id(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(3, 0.7), _ref(2, 0.9), _ref(4, 0.8)]),
            2: _response(2, referrals=[_ref(5, 0.95)]),
            4: _response(4, referrals=[_ref(6, 0.6)]),
        }

        result = run_fanout_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=1,
            fanout=2,
            query_peer=lambda peer_id: responses.get(peer_id, _response(peer_id)),
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 4])
        self.assertEqual(result.cycles_used, 1)
        self.assertEqual(result.termination_reason, "cap")
        self.assertEqual(result.best_known_peer_id, 5)

    def test_fanout_tie_breaks_by_peer_id_within_round(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(3, 0.9), _ref(2, 0.9)]),
            2: _response(2, found=True),
            3: _response(3, found=True),
        }

        result = run_fanout_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            fanout=2,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3])
        self.assertEqual(result.cycles_used, 1)
        self.assertEqual(result.successful_peer_id, 2)
        self.assertEqual(result.termination_reason, "found")

    def test_fanout_deduplicates_candidates_and_keeps_best_similarity(self) -> None:
        responses = {
            1: _response(1, referrals=[_ref(2, 0.9), _ref(3, 0.8)]),
            2: _response(2, referrals=[_ref(4, 0.4)]),
            3: _response(3, referrals=[_ref(4, 0.95)]),
            4: _response(4, found=True),
        }

        result = run_fanout_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            fanout=2,
            query_peer=responses.__getitem__,
        )

        self.assertEqual(result.queried_peer_ids, [1, 2, 3, 4])
        self.assertEqual(result.cycles_used, 2)
        self.assertEqual(result.result_symbol, "+")
        self.assertEqual(result.successful_peer_id, 4)

    def test_fanout_exhausts_when_no_candidates_remain(self) -> None:
        result = run_fanout_search(
            querier_peer_id=1,
            target_doc_id="target",
            max_cycles=10,
            fanout=10,
            query_peer=lambda peer_id: _response(peer_id),
        )

        self.assertEqual(result.queried_peer_ids, [1])
        self.assertEqual(result.cycles_used, 0)
        self.assertEqual(result.termination_reason, "exhausted")
        self.assertIsNone(result.best_known_peer_id)


if __name__ == "__main__":
    unittest.main()
