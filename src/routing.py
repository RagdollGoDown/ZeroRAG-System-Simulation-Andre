from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.peer import PeerResponse, Referral


@dataclass(slots=True)
class SearchResult:
    cycles_used: int
    result_symbol: str
    termination_reason: str
    queried_peer_ids: list[int]
    successful_peer_id: int | None
    best_known_peer_id: int | None
    retrieved_relevant_doc_ids: tuple[str, ...] = ()
    contributing_peer_ids: tuple[int, ...] = ()
    requests_until_first_relevant: int | None = None
    best_contributing_peer_id: int | None = None
    # Multi-relevant: entry i is the number of peers queried when the
    # (i + 1)-th relevant doc was retrieved.
    requests_by_retrieved_count: tuple[int, ...] = ()
    # Every doc the queried peers' local searches returned, as (peer_id, doc_id),
    # closest to the query first; empty when hops do not search.
    ranked_results: tuple[tuple[int, str], ...] = ()


SearchHit = tuple[float, int, str]  # (similarity, peer_id, doc_id)


def _collect_search_hits(hits: list[SearchHit], peer_id: int, response: PeerResponse) -> None:
    hits.extend(
        (similarity, peer_id, doc_id)
        for doc_id, similarity in zip(
            response.searched_doc_ids, response.searched_doc_similarities
        )
    )


def rank_search_hits(hits: list[SearchHit]) -> tuple[tuple[int, str], ...]:
    """Merge hits into ``(peer_id, doc_id)``, closest first.

    A doc returned by several peers keeps its closest occurrence; ties keep the
    order in which peers were queried.
    """
    ranked: list[tuple[int, str]] = []
    seen: set[str] = set()
    for _, peer_id, doc_id in sorted(hits, key=lambda hit: -hit[0]):
        if doc_id not in seen:
            seen.add(doc_id)
            ranked.append((peer_id, doc_id))
    return tuple(ranked)


def requests_until_retrieved(result: SearchResult, count: int) -> int | None:
    """Peers queried when ``count`` relevant docs had been retrieved, or None."""
    if count < 1 or len(result.requests_by_retrieved_count) < count:
        return None
    return result.requests_by_retrieved_count[count - 1]


def record_retrieved_progress(
    requests_by_retrieved_count: list[int], retrieved_count: int, requests: int
) -> None:
    """Fill entries up to ``retrieved_count``; docs found together share ``requests``."""
    while len(requests_by_retrieved_count) < retrieved_count:
        requests_by_retrieved_count.append(requests)


def _best_contributor(
    current_best_peer_id: int | None,
    current_best_count: int,
    peer_id: int,
    relevant_doc_count: int,
) -> tuple[int | None, int]:
    if relevant_doc_count > current_best_count:
        return peer_id, relevant_doc_count
    return current_best_peer_id, current_best_count


def _merge_candidate(candidate_list: dict[int, Referral], referral: Referral) -> None:
    current = candidate_list.get(referral.peer_id)
    if current is None or referral.similarity > current.similarity:
        candidate_list[referral.peer_id] = referral


def _similarity_select(unqueried: list[Referral]) -> Referral:
    return max(unqueried, key=lambda item: item.similarity)


def _similarity_best_known(candidate_list: dict[int, Referral]) -> int | None:
    if not candidate_list:
        return None
    return max(candidate_list.values(), key=lambda item: item.similarity).peer_id


def _rank_referrals(referrals: list[Referral]) -> list[Referral]:
    return sorted(referrals, key=lambda item: (-item.similarity, item.peer_id))


def _single_target_result(
    *,
    cycles_used: int,
    termination_reason: str,
    queried_peer_ids: list[int],
    successful_peer_id: int | None,
    requests_until_found: int | None,
    best_known_peer_id: Callable[[], int | None],
    search_hits: list[SearchHit],
) -> SearchResult:
    return SearchResult(
        cycles_used=cycles_used,
        result_symbol="+" if successful_peer_id is not None else "-",
        termination_reason=termination_reason,
        queried_peer_ids=queried_peer_ids,
        successful_peer_id=successful_peer_id,
        best_known_peer_id=(
            successful_peer_id if successful_peer_id is not None else best_known_peer_id()
        ),
        requests_until_first_relevant=requests_until_found,
        ranked_results=rank_search_hits(search_hits),
    )


def run_best_first_search(
    *,
    querier_peer_id: int,
    target_doc_id: str,
    max_cycles: int,
    query_peer: Callable[[int], PeerResponse],
    select_next: Callable[[list[Referral]], Referral] = _similarity_select,
    best_known: Callable[[dict[int, Referral]], int | None] = _similarity_best_known,
    stop_on_found: bool = True,
) -> SearchResult:
    """Best-first walk for one target doc.

    With ``stop_on_found=False`` the walk keeps going after the target is found
    and only ends on an empty frontier or ``max_cycles``, as in the paper's
    Algorithm 1; the first peer that held the target stays the successful one.
    """

    candidate_list: dict[int, Referral] = {}
    queried_peer_ids: list[int] = []
    queried_set: set[int] = set()
    search_hits: list[SearchHit] = []
    successful_peer_id: int | None = None
    requests_until_found: int | None = None

    def result(termination_reason: str) -> SearchResult:
        return _single_target_result(
            cycles_used=len(queried_peer_ids),
            termination_reason=termination_reason,
            queried_peer_ids=queried_peer_ids,
            successful_peer_id=successful_peer_id,
            requests_until_found=requests_until_found,
            best_known_peer_id=lambda: best_known(candidate_list),
            search_hits=search_hits,
        )

    current_peer_id = querier_peer_id
    while len(queried_peer_ids) < max_cycles:
        response = query_peer(current_peer_id)
        _collect_search_hits(search_hits, current_peer_id, response)
        queried_peer_ids.append(current_peer_id)
        queried_set.add(current_peer_id)

        for referral in response.referrals:
            _merge_candidate(candidate_list, referral)

        if (
            successful_peer_id is None
            and response.found
            and response.found_doc_id == target_doc_id
        ):
            successful_peer_id = current_peer_id
            requests_until_found = len(queried_peer_ids)
            if stop_on_found:
                return result("found")

        unqueried = [
            referral for peer_id, referral in candidate_list.items() if peer_id not in queried_set
        ]
        if not unqueried:
            return result("exhausted")
        current_peer_id = select_next(unqueried).peer_id

    return result("cap")


def run_best_first_multi_relevant_search(
    *,
    querier_peer_id: int,
    max_cycles: int,
    query_peer: Callable[[int], PeerResponse],
    select_next: Callable[[list[Referral]], Referral] = _similarity_select,
    best_known: Callable[[dict[int, Referral]], int | None] = _similarity_best_known,
) -> SearchResult:
    candidate_list: dict[int, Referral] = {}
    queried_peer_ids: list[int] = []
    queried_set: set[int] = set()
    search_hits: list[SearchHit] = []
    retrieved: set[str] = set()
    contributing: set[int] = set()
    requests_until_first: int | None = None
    best_contributing_peer_id: int | None = None
    best_contributing_count = 0
    requests_by_retrieved_count: list[int] = []

    current_peer_id = querier_peer_id
    while len(queried_peer_ids) < max_cycles:
        response = query_peer(current_peer_id)
        _collect_search_hits(search_hits, current_peer_id, response)
        queried_peer_ids.append(current_peer_id)
        queried_set.add(current_peer_id)

        for referral in response.referrals:
            _merge_candidate(candidate_list, referral)

        if response.found_relevant_doc_ids:
            if requests_until_first is None:
                requests_until_first = len(queried_peer_ids)
            retrieved.update(response.found_relevant_doc_ids)
            record_retrieved_progress(
                requests_by_retrieved_count, len(retrieved), len(queried_peer_ids)
            )
            contributing.add(current_peer_id)
            best_contributing_peer_id, best_contributing_count = _best_contributor(
                best_contributing_peer_id,
                best_contributing_count,
                current_peer_id,
                len(response.found_relevant_doc_ids),
            )

        unqueried = [
            referral for peer_id, referral in candidate_list.items() if peer_id not in queried_set
        ]
        if not unqueried:
            return SearchResult(
                cycles_used=len(queried_peer_ids),
                result_symbol="+" if retrieved else "-",
                termination_reason="exhausted",
                queried_peer_ids=queried_peer_ids,
                successful_peer_id=None,
                best_known_peer_id=best_known(candidate_list),
                retrieved_relevant_doc_ids=tuple(sorted(retrieved)),
                contributing_peer_ids=tuple(sorted(contributing)),
                requests_until_first_relevant=requests_until_first,
                requests_by_retrieved_count=tuple(requests_by_retrieved_count),
                ranked_results=rank_search_hits(search_hits),
                best_contributing_peer_id=best_contributing_peer_id,
            )
        current_peer_id = select_next(unqueried).peer_id

    return SearchResult(
        cycles_used=len(queried_peer_ids),
        result_symbol="+" if retrieved else "-",
        termination_reason="cap",
        queried_peer_ids=queried_peer_ids,
        successful_peer_id=None,
        best_known_peer_id=best_known(candidate_list),
        retrieved_relevant_doc_ids=tuple(sorted(retrieved)),
        contributing_peer_ids=tuple(sorted(contributing)),
        requests_until_first_relevant=requests_until_first,
        requests_by_retrieved_count=tuple(requests_by_retrieved_count),
        ranked_results=rank_search_hits(search_hits),
        best_contributing_peer_id=best_contributing_peer_id,
    )


def run_fanout_search(
    *,
    querier_peer_id: int,
    target_doc_id: str,
    max_cycles: int,
    fanout: int,
    query_peer: Callable[[int], PeerResponse],
    best_known: Callable[[dict[int, Referral]], int | None] = _similarity_best_known,
    stop_on_found: bool = True,
) -> SearchResult:
    """Round-based fanout search for one target doc.

    ``stop_on_found`` works as in :func:`run_best_first_search`; the round in
    which the target is found always completes.
    """

    candidate_list: dict[int, Referral] = {}
    queried_peer_ids: list[int] = []
    queried_set: set[int] = set()
    search_hits: list[SearchHit] = []
    current_round_peer_ids = [querier_peer_id]
    rounds_used = -1
    found_peer_id: int | None = None
    requests_until_found: int | None = None

    def result(termination_reason: str) -> SearchResult:
        return _single_target_result(
            cycles_used=rounds_used,
            termination_reason=termination_reason,
            queried_peer_ids=queried_peer_ids,
            successful_peer_id=found_peer_id,
            requests_until_found=requests_until_found,
            best_known_peer_id=lambda: best_known(candidate_list),
            search_hits=search_hits,
        )

    while rounds_used < max_cycles and current_round_peer_ids:
        rounds_used += 1

        for current_peer_id in current_round_peer_ids:
            response = query_peer(current_peer_id)
            _collect_search_hits(search_hits, current_peer_id, response)
            queried_peer_ids.append(current_peer_id)
            queried_set.add(current_peer_id)

            for referral in response.referrals:
                _merge_candidate(candidate_list, referral)

            if (
                found_peer_id is None
                and response.found
                and response.found_doc_id == target_doc_id
            ):
                found_peer_id = current_peer_id
                requests_until_found = len(queried_peer_ids)

        if found_peer_id is not None and stop_on_found:
            return result("found")

        unqueried = [
            referral for peer_id, referral in candidate_list.items() if peer_id not in queried_set
        ]
        if not unqueried:
            return result("exhausted")

        current_round_peer_ids = [
            referral.peer_id for referral in _rank_referrals(unqueried)[: max(fanout, 1)]
        ]

    return result("cap")


def run_fanout_multi_relevant_search(
    *,
    querier_peer_id: int,
    max_cycles: int,
    fanout: int,
    query_peer: Callable[[int], PeerResponse],
    best_known: Callable[[dict[int, Referral]], int | None] = _similarity_best_known,
) -> SearchResult:
    candidate_list: dict[int, Referral] = {}
    queried_peer_ids: list[int] = []
    queried_set: set[int] = set()
    search_hits: list[SearchHit] = []
    current_round_peer_ids = [querier_peer_id]
    rounds_used = 0
    retrieved: set[str] = set()
    contributing: set[int] = set()
    requests_until_first: int | None = None
    best_contributing_peer_id: int | None = None
    best_contributing_count = 0
    requests_by_retrieved_count: list[int] = []

    while rounds_used < max_cycles and current_round_peer_ids:
        rounds_used += 1

        for current_peer_id in current_round_peer_ids:
            response = query_peer(current_peer_id)
            _collect_search_hits(search_hits, current_peer_id, response)
            queried_peer_ids.append(current_peer_id)
            queried_set.add(current_peer_id)

            for referral in response.referrals:
                _merge_candidate(candidate_list, referral)

            if response.found_relevant_doc_ids:
                if requests_until_first is None:
                    requests_until_first = len(queried_peer_ids)
                retrieved.update(response.found_relevant_doc_ids)
                record_retrieved_progress(
                    requests_by_retrieved_count, len(retrieved), len(queried_peer_ids)
                )
                contributing.add(current_peer_id)
                best_contributing_peer_id, best_contributing_count = _best_contributor(
                    best_contributing_peer_id,
                    best_contributing_count,
                    current_peer_id,
                    len(response.found_relevant_doc_ids),
                )

        unqueried = [
            referral for peer_id, referral in candidate_list.items() if peer_id not in queried_set
        ]
        if not unqueried:
            return SearchResult(
                cycles_used=rounds_used,
                result_symbol="+" if retrieved else "-",
                termination_reason="exhausted",
                queried_peer_ids=queried_peer_ids,
                successful_peer_id=None,
                best_known_peer_id=best_known(candidate_list),
                retrieved_relevant_doc_ids=tuple(sorted(retrieved)),
                contributing_peer_ids=tuple(sorted(contributing)),
                requests_until_first_relevant=requests_until_first,
                requests_by_retrieved_count=tuple(requests_by_retrieved_count),
                ranked_results=rank_search_hits(search_hits),
                best_contributing_peer_id=best_contributing_peer_id,
            )

        current_round_peer_ids = [
            referral.peer_id for referral in _rank_referrals(unqueried)[: max(fanout, 1)]
        ]

    return SearchResult(
        cycles_used=rounds_used,
        result_symbol="+" if retrieved else "-",
        termination_reason="cap",
        queried_peer_ids=queried_peer_ids,
        successful_peer_id=None,
        best_known_peer_id=best_known(candidate_list),
        retrieved_relevant_doc_ids=tuple(sorted(retrieved)),
        contributing_peer_ids=tuple(sorted(contributing)),
        requests_until_first_relevant=requests_until_first,
        requests_by_retrieved_count=tuple(requests_by_retrieved_count),
        ranked_results=rank_search_hits(search_hits),
        best_contributing_peer_id=best_contributing_peer_id,
    )
