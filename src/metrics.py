from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TextIO

# QueryLog usage counters, copied from VectorComparisonCounts by name.
USAGE_FIELDS = (
    "local_graph_searches",
    "local_graph_searches_used_catapults",
    "start_key_lookups",
    "start_key_hits",
    "start_keys_sent",
    "start_keys_in_results",
)
# Usage rates reported per window and per run: name -> (numerator, denominator).
USAGE_RATES = {
    "local_catapult_usage_rate": ("local_graph_searches_used_catapults", "local_graph_searches"),
    "start_key_hit_rate": ("start_key_hits", "start_key_lookups"),
    "start_key_result_rate": ("start_keys_in_results", "start_keys_sent"),
}
# QueryLog referral-concentration counters (see src/referral_concentration.py),
# copied from VectorComparisonCounts by name like USAGE_FIELDS.
CONCENTRATION_FIELDS = (
    "referral_responses",
    "referrals_returned",
    "routed_query_referrals",
    "responses_top_referral_routed_query",
    "routed_query_candidates",
    "routed_query_candidate_repeats",
    "replica_referrals_displaced",
    "responses_with_both_sources",
    "top_similarity_gap_sum",
    "distinct_peers_referred",
    "referrals_to_queried_peers",
    "relevant_holders",
    "relevant_holders_reached",
)
# Concentration rates, reported like USAGE_RATES: name -> (numerator, denominator).
CONCENTRATION_RATES = {
    # Share of returned referrals that came from the routed-query memory.
    "routed_query_referral_share": ("routed_query_referrals", "referrals_returned"),
    # Share of responses whose best referral came from the routed-query memory.
    "routed_query_top_referral_rate": ("responses_top_referral_routed_query", "referral_responses"),
    # Replica referrals pushed out of a response's top r by memory matches.
    "replica_referrals_displaced_per_response": ("replica_referrals_displaced", "referral_responses"),
    # Mean (best memory - best replica) similarity, over responses with both.
    "avg_top_similarity_gap": ("top_similarity_gap_sum", "responses_with_both_sources"),
    # Memory matches pointing at a peer another match in the same response already named.
    "routed_query_candidate_repeat_rate": ("routed_query_candidate_repeats", "routed_query_candidates"),
    # Distinct peers referred per referral received (1 - this = repetition).
    "distinct_referral_rate": ("distinct_peers_referred", "referrals_returned"),
    # Referrals naming a peer the walk had already queried.
    "wasted_referral_rate": ("referrals_to_queried_peers", "referrals_returned"),
    # Peers holding a relevant doc that the walk queried.
    "relevant_holder_coverage": ("relevant_holders_reached", "relevant_holders"),
}
RATES = {**USAGE_RATES, **CONCENTRATION_RATES}
# Per-rank counters: lists indexed by relevant-doc rank (0 = most similar to
# the query), summed position by position across queries.
RANK_FIELDS = (
    "referrals_by_relevant_rank",
    "holders_by_relevant_rank",
    "holders_reached_by_relevant_rank",
)


def _add_by_rank(totals: list[int], values: list[int]) -> None:
    if len(values) > len(totals):
        totals.extend([0] * (len(values) - len(totals)))
    for rank, value in enumerate(values):
        totals[rank] += value


def _rank_summary(sums: dict[str, list[int]], prefix: str) -> dict[str, list]:
    """Per-rank sums and ratios; None where the denominator is 0.

    ``referrals_per_holder_by_relevant_rank`` corrects for docs held by more
    peers: referrals naming a holder of the rank-r doc / holders of it, summed
    over queries.
    """
    length = max((len(values) for values in sums.values()), default=0)
    referrals, holders, reached = (
        sums[name] + [0] * (length - len(sums[name])) for name in RANK_FIELDS
    )
    total = sum(referrals)
    return {
        f"{prefix}referrals_by_relevant_rank": referrals,
        f"{prefix}holders_by_relevant_rank": holders,
        f"{prefix}holders_reached_by_relevant_rank": reached,
        f"{prefix}referral_share_by_relevant_rank": [
            count / total if total else None for count in referrals
        ],
        f"{prefix}referrals_per_holder_by_relevant_rank": [
            count / held if held else None for count, held in zip(referrals, holders)
        ],
        f"{prefix}holder_coverage_by_relevant_rank": [
            hit / held if held else None for hit, held in zip(reached, holders)
        ],
    }


def _usage_rates(sums: dict[str, int], prefix: str) -> dict[str, float | None]:
    """Ratios of summed counters; None when the denominator is 0 (nothing to rate)."""
    return {
        f"{prefix}{name}": (sums[numerator] / sums[denominator] if sums[denominator] else None)
        for name, (numerator, denominator) in RATES.items()
    }


@dataclass(slots=True)
class QueryLog:
    event_index: int
    query_id: int
    querier_peer_id: int
    clicked_doc_id: str
    cycles_used: int
    result: str
    termination_reason: str
    doc_vector_comparisons: int = 0
    local_doc_vector_comparisons: int = 0
    neighbor_doc_vector_comparisons: int = 0
    routed_query_memory_comparisons: int = 0
    start_key_cache_comparisons: int = 0
    total_vector_comparisons: int = 0
    # LSH hashing cost in dot products, not part of total_vector_comparisons.
    routed_query_memory_hash_dot_products: int = 0
    start_key_cache_hash_dot_products: int = 0
    document_index_hash_dot_products: int = 0
    total_hash_dot_products: int = 0
    # Graph build/upsert/consolidate comparisons caused by this query (storing a
    # found doc), not part of total_vector_comparisons. Startup builds are per run.
    graph_update_comparisons: int = 0
    # Catapult / start-key usage (see VectorComparisonCounts), not vector work.
    local_graph_searches: int = 0
    local_graph_searches_used_catapults: int = 0
    start_key_lookups: int = 0
    start_key_hits: int = 0
    start_keys_sent: int = 0
    start_keys_in_results: int = 0
    # Referral concentration (see src/referral_concentration.py), not vector work.
    referral_responses: int = 0
    referrals_returned: int = 0
    routed_query_referrals: int = 0
    responses_top_referral_routed_query: int = 0
    routed_query_candidates: int = 0
    routed_query_candidate_repeats: int = 0
    replica_referrals_displaced: int = 0
    responses_with_both_sources: int = 0
    top_similarity_gap_sum: float = 0.0
    distinct_peers_referred: int = 0
    referrals_to_queried_peers: int = 0
    relevant_holders: int = 0
    relevant_holders_reached: int = 0
    referrals_by_relevant_rank: list[int] = field(default_factory=list)
    holders_by_relevant_rank: list[int] = field(default_factory=list)
    holders_reached_by_relevant_rank: list[int] = field(default_factory=list)
    relevant_doc_count: int = 0
    available_relevant_doc_count: int = 0
    retrieved_relevant_doc_count: int = 0
    query_retrieval_recall: float = 0.0
    requests_until_first_relevant: int | None = None
    # Multi-relevant: peers queried until floor(k/2) (at least 1) and all k
    # available relevant docs were retrieved; None if never reached.
    requests_until_half_relevant: int | None = None
    requests_until_all_relevant: int | None = None


class MetricsTracker:
    QUERY_LOG_MODES = {"full", "window", "none"}
    # Averaged per executed query as avg_<field> (window) / overall_avg_<field>.
    # Hashing costs, plus start-key cache comparisons (zero unless per_peer_nearest).
    HASH_FIELDS = (
        "start_key_cache_comparisons",
        "routed_query_memory_hash_dot_products",
        "start_key_cache_hash_dot_products",
        "document_index_hash_dot_products",
        "total_hash_dot_products",
    )
    # Tracked per query, averaged, and kept out of total_vector_comparisons:
    # hashing and graph-update costs, catapult / start-key usage counts, and
    # referral-concentration counts.
    SEPARATE_COST_FIELDS = (
        HASH_FIELDS + ("graph_update_comparisons",) + USAGE_FIELDS + CONCENTRATION_FIELDS
    )

    def __init__(
        self,
        *,
        output_dir: str | Path,
        window_size: int,
        query_log_mode: str = "full",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.window_size = window_size
        if query_log_mode not in self.QUERY_LOG_MODES:
            raise ValueError(
                f"query_log_mode must be one of {sorted(self.QUERY_LOG_MODES)}, "
                f"got {query_log_mode!r}"
            )
        self.query_log_mode = query_log_mode
        self.query_log_path = self.output_dir / "query_log.jsonl"
        self.window_log_path = self.output_dir / "metrics_windows.jsonl"
        self.metrics_json_path = self.output_dir / "metrics.json"

        self.executed_queries = 0
        self.skipped_queries = 0
        self.total_cycles = 0
        self.total_successes = 0
        self.total_doc_vector_comparisons = 0
        self.total_local_doc_vector_comparisons = 0
        self.total_neighbor_doc_vector_comparisons = 0
        self.total_routed_query_memory_comparisons = 0
        self.total_vector_comparisons = 0
        self.total_separate_costs = dict.fromkeys(self.SEPARATE_COST_FIELDS, 0)
        self.total_by_rank: dict[str, list[int]] = {name: [] for name in RANK_FIELDS}
        self.total_available_relevant_docs = 0
        self.total_retrieved_relevant_docs = 0
        self.total_requests_until_first_relevant = 0
        self.first_relevant_found_count = 0
        self.total_requests_until_half_relevant = 0
        self.half_relevant_found_count = 0
        self.total_requests_until_all_relevant = 0
        self.all_relevant_found_count = 0
        self.skipped_by_reason: dict[str, int] = {}
        # Executed queries by SearchResult.termination_reason; "exhausted" walks
        # ran out of unqueried referrals before max_cycles.
        self.termination_by_reason: dict[str, int] = {}

        self.window_executed = 0
        self.window_skipped = 0
        self.window_cycles = 0
        self.window_successes = 0
        self.window_doc_vector_comparisons = 0
        self.window_local_doc_vector_comparisons = 0
        self.window_neighbor_doc_vector_comparisons = 0
        self.window_routed_query_memory_comparisons = 0
        self.window_total_vector_comparisons = 0
        self.window_separate_costs = dict.fromkeys(self.SEPARATE_COST_FIELDS, 0)
        self.window_by_rank: dict[str, list[int]] = {name: [] for name in RANK_FIELDS}
        self.window_available_relevant_docs = 0
        self.window_retrieved_relevant_docs = 0
        self.window_requests_until_first_relevant = 0
        self.window_first_relevant_found_count = 0
        self.window_requests_until_half_relevant = 0
        self.window_half_relevant_found_count = 0
        self.window_requests_until_all_relevant = 0
        self.window_all_relevant_found_count = 0
        self.window_skipped_by_reason: dict[str, int] = {}
        self.window_termination_by_reason: dict[str, int] = {}
        self.windows: list[dict[str, float | int]] = []
        self.last_query_log: QueryLog | None = None
        self.window_start_event_index: int | None = None
        self.window_end_event_index: int | None = None

        self._log_handle: TextIO | None = (
            self.query_log_path.open("w", encoding="utf-8")
            if self.query_log_mode == "full"
            else None
        )
        self._window_log_handle: TextIO | None = (
            self.window_log_path.open("w", encoding="utf-8")
            if self.query_log_mode == "window"
            else None
        )

    def log_query(self, query_log: QueryLog) -> None:
        self.last_query_log = query_log
        self.executed_queries += 1
        self.total_cycles += query_log.cycles_used
        self.total_successes += int(query_log.result == "+")
        reason = query_log.termination_reason
        self.termination_by_reason[reason] = self.termination_by_reason.get(reason, 0) + 1
        self.window_termination_by_reason[reason] = (
            self.window_termination_by_reason.get(reason, 0) + 1
        )
        self.total_doc_vector_comparisons += query_log.doc_vector_comparisons
        self.total_local_doc_vector_comparisons += query_log.local_doc_vector_comparisons
        self.total_neighbor_doc_vector_comparisons += query_log.neighbor_doc_vector_comparisons
        self.total_routed_query_memory_comparisons += (
            query_log.routed_query_memory_comparisons
        )
        self.total_vector_comparisons += query_log.total_vector_comparisons
        for name in self.SEPARATE_COST_FIELDS:
            value = getattr(query_log, name)
            self.total_separate_costs[name] += value
            self.window_separate_costs[name] += value
        for name in RANK_FIELDS:
            values = getattr(query_log, name)
            _add_by_rank(self.total_by_rank[name], values)
            _add_by_rank(self.window_by_rank[name], values)
        self.total_available_relevant_docs += query_log.available_relevant_doc_count
        self.total_retrieved_relevant_docs += query_log.retrieved_relevant_doc_count
        if query_log.requests_until_first_relevant is not None:
            self.total_requests_until_first_relevant += query_log.requests_until_first_relevant
            self.first_relevant_found_count += 1
        if query_log.requests_until_half_relevant is not None:
            self.total_requests_until_half_relevant += query_log.requests_until_half_relevant
            self.half_relevant_found_count += 1
        if query_log.requests_until_all_relevant is not None:
            self.total_requests_until_all_relevant += query_log.requests_until_all_relevant
            self.all_relevant_found_count += 1

        self.window_executed += 1
        if self.window_start_event_index is None:
            self.window_start_event_index = query_log.event_index
        self.window_end_event_index = query_log.event_index
        self.window_cycles += query_log.cycles_used
        self.window_successes += int(query_log.result == "+")
        self.window_doc_vector_comparisons += query_log.doc_vector_comparisons
        self.window_local_doc_vector_comparisons += query_log.local_doc_vector_comparisons
        self.window_neighbor_doc_vector_comparisons += (
            query_log.neighbor_doc_vector_comparisons
        )
        self.window_routed_query_memory_comparisons += (
            query_log.routed_query_memory_comparisons
        )
        self.window_total_vector_comparisons += query_log.total_vector_comparisons
        self.window_available_relevant_docs += query_log.available_relevant_doc_count
        self.window_retrieved_relevant_docs += query_log.retrieved_relevant_doc_count
        if query_log.requests_until_first_relevant is not None:
            self.window_requests_until_first_relevant += query_log.requests_until_first_relevant
            self.window_first_relevant_found_count += 1
        if query_log.requests_until_half_relevant is not None:
            self.window_requests_until_half_relevant += query_log.requests_until_half_relevant
            self.window_half_relevant_found_count += 1
        if query_log.requests_until_all_relevant is not None:
            self.window_requests_until_all_relevant += query_log.requests_until_all_relevant
            self.window_all_relevant_found_count += 1

        if self._log_handle is not None:
            self._log_handle.write(json.dumps(asdict(query_log)) + "\n")

        if self.window_executed >= self.window_size:
            self._flush_window()

    def note_skipped_query(self, reason: str) -> None:
        self.skipped_queries += 1
        self.window_skipped += 1
        self.skipped_by_reason[reason] = self.skipped_by_reason.get(reason, 0) + 1
        self.window_skipped_by_reason[reason] = self.window_skipped_by_reason.get(reason, 0) + 1

    def _flush_window(self) -> None:
        if self.window_executed == 0 and self.window_skipped == 0:
            return
        recall = self.window_successes / self.window_executed if self.window_executed else 0.0
        avg_cycles = self.window_cycles / self.window_executed if self.window_executed else 0.0
        avg_doc_vector_comparisons = (
            self.window_doc_vector_comparisons / self.window_executed
            if self.window_executed
            else 0.0
        )
        avg_local_doc_vector_comparisons = (
            self.window_local_doc_vector_comparisons / self.window_executed
            if self.window_executed
            else 0.0
        )
        avg_neighbor_doc_vector_comparisons = (
            self.window_neighbor_doc_vector_comparisons / self.window_executed
            if self.window_executed
            else 0.0
        )
        avg_routed_query_memory_comparisons = (
            self.window_routed_query_memory_comparisons / self.window_executed
            if self.window_executed
            else 0.0
        )
        avg_total_vector_comparisons = (
            self.window_total_vector_comparisons / self.window_executed
            if self.window_executed
            else 0.0
        )
        skip_total = self.window_executed + self.window_skipped
        skip_rate = self.window_skipped / skip_total if skip_total else 0.0
        retrieval_recall = (
            self.window_retrieved_relevant_docs / self.window_available_relevant_docs
            if self.window_available_relevant_docs
            else 0.0
        )
        avg_retrieved_relevant_doc_count = (
            self.window_retrieved_relevant_docs / self.window_executed
            if self.window_executed
            else 0.0
        )
        avg_requests_until_first_relevant = (
            self.window_requests_until_first_relevant / self.window_first_relevant_found_count
            if self.window_first_relevant_found_count
            else 0.0
        )
        avg_requests_until_half_relevant = (
            self.window_requests_until_half_relevant / self.window_half_relevant_found_count
            if self.window_half_relevant_found_count
            else 0.0
        )
        avg_requests_until_all_relevant = (
            self.window_requests_until_all_relevant / self.window_all_relevant_found_count
            if self.window_all_relevant_found_count
            else 0.0
        )
        window = {
            "window_index": len(self.windows),
            "event_start": self.window_start_event_index if self.window_start_event_index is not None else -1,
            "event_end": self.window_end_event_index if self.window_end_event_index is not None else -1,
            "executed_queries": self.window_executed,
            "skipped_queries": self.window_skipped,
            "skipped_by_reason": dict(sorted(self.window_skipped_by_reason.items())),
            "termination_by_reason": dict(sorted(self.window_termination_by_reason.items())),
            "exhausted_rate": (
                self.window_termination_by_reason.get("exhausted", 0) / self.window_executed
                if self.window_executed
                else 0.0
            ),
            "recall": recall,
            "avg_cycles": avg_cycles,
            "avg_doc_vector_comparisons": avg_doc_vector_comparisons,
            "avg_local_doc_vector_comparisons": avg_local_doc_vector_comparisons,
            "avg_neighbor_doc_vector_comparisons": avg_neighbor_doc_vector_comparisons,
            "avg_routed_query_memory_comparisons": avg_routed_query_memory_comparisons,
            "avg_total_vector_comparisons": avg_total_vector_comparisons,
            **{
                f"avg_{name}": (
                    self.window_separate_costs[name] / self.window_executed
                    if self.window_executed
                    else 0.0
                )
                for name in self.SEPARATE_COST_FIELDS
            },
            **_usage_rates(self.window_separate_costs, prefix=""),
            **_rank_summary(self.window_by_rank, prefix=""),
            "retrieval_recall": retrieval_recall,
            "available_relevant_doc_count": self.window_available_relevant_docs,
            "retrieved_relevant_doc_count": self.window_retrieved_relevant_docs,
            "avg_retrieved_relevant_doc_count": avg_retrieved_relevant_doc_count,
            "avg_requests_until_first_relevant": avg_requests_until_first_relevant,
            "first_relevant_found_count": self.window_first_relevant_found_count,
            "avg_requests_until_half_relevant": avg_requests_until_half_relevant,
            "half_relevant_found_count": self.window_half_relevant_found_count,
            "avg_requests_until_all_relevant": avg_requests_until_all_relevant,
            "all_relevant_found_count": self.window_all_relevant_found_count,
            "skip_rate": skip_rate,
        }
        self.windows.append(window)
        if self._window_log_handle is not None:
            self._window_log_handle.write(json.dumps(window, sort_keys=True) + "\n")
            self._window_log_handle.flush()
            print(
                "[metrics.window] "
                f"index={window['window_index']} "
                f"executed={window['executed_queries']} "
                f"skipped={window['skipped_queries']} "
                f"recall={window['recall']:.6f} "
                f"avg_cycles={window['avg_cycles']:.3f} "
                f"exhausted_rate={window['exhausted_rate']:.3f} "
                f"skip_rate={window['skip_rate']:.6f}",
                flush=True,
            )
        self.window_executed = 0
        self.window_skipped = 0
        self.window_cycles = 0
        self.window_successes = 0
        self.window_doc_vector_comparisons = 0
        self.window_local_doc_vector_comparisons = 0
        self.window_neighbor_doc_vector_comparisons = 0
        self.window_routed_query_memory_comparisons = 0
        self.window_total_vector_comparisons = 0
        self.window_separate_costs = dict.fromkeys(self.SEPARATE_COST_FIELDS, 0)
        self.window_by_rank: dict[str, list[int]] = {name: [] for name in RANK_FIELDS}
        self.window_available_relevant_docs = 0
        self.window_retrieved_relevant_docs = 0
        self.window_requests_until_first_relevant = 0
        self.window_first_relevant_found_count = 0
        self.window_requests_until_half_relevant = 0
        self.window_half_relevant_found_count = 0
        self.window_requests_until_all_relevant = 0
        self.window_all_relevant_found_count = 0
        self.window_skipped_by_reason = {}
        self.window_termination_by_reason = {}
        self.window_start_event_index = None
        self.window_end_event_index = None

    def finalize(self) -> dict[str, object]:
        self._flush_window()
        if self._log_handle is not None:
            self._log_handle.close()
        if self._window_log_handle is not None:
            self._window_log_handle.close()

        overall_recall = self.total_successes / self.executed_queries if self.executed_queries else 0.0
        overall_avg_cycles = self.total_cycles / self.executed_queries if self.executed_queries else 0.0
        overall_avg_doc_vector_comparisons = (
            self.total_doc_vector_comparisons / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        overall_avg_local_doc_vector_comparisons = (
            self.total_local_doc_vector_comparisons / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        overall_avg_neighbor_doc_vector_comparisons = (
            self.total_neighbor_doc_vector_comparisons / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        overall_avg_routed_query_memory_comparisons = (
            self.total_routed_query_memory_comparisons / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        overall_avg_total_vector_comparisons = (
            self.total_vector_comparisons / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        total_events = self.executed_queries + self.skipped_queries
        overall_skip_rate = self.skipped_queries / total_events if total_events else 0.0
        overall_retrieval_recall = (
            self.total_retrieved_relevant_docs / self.total_available_relevant_docs
            if self.total_available_relevant_docs
            else 0.0
        )
        overall_avg_retrieved_relevant_doc_count = (
            self.total_retrieved_relevant_docs / self.executed_queries
            if self.executed_queries
            else 0.0
        )
        overall_avg_requests_until_first_relevant = (
            self.total_requests_until_first_relevant / self.first_relevant_found_count
            if self.first_relevant_found_count
            else 0.0
        )
        overall_avg_requests_until_half_relevant = (
            self.total_requests_until_half_relevant / self.half_relevant_found_count
            if self.half_relevant_found_count
            else 0.0
        )
        overall_avg_requests_until_all_relevant = (
            self.total_requests_until_all_relevant / self.all_relevant_found_count
            if self.all_relevant_found_count
            else 0.0
        )

        payload: dict[str, object] = {
            "query_log_mode": self.query_log_mode,
            "query_log_path": str(self.query_log_path) if self.query_log_mode == "full" else None,
            "window_log_path": str(self.window_log_path) if self.query_log_mode == "window" else None,
            "executed_queries": self.executed_queries,
            "skipped_queries": self.skipped_queries,
            "skipped_by_reason": dict(sorted(self.skipped_by_reason.items())),
            "termination_by_reason": dict(sorted(self.termination_by_reason.items())),
            "overall_exhausted_rate": (
                self.termination_by_reason.get("exhausted", 0) / self.executed_queries
                if self.executed_queries
                else 0.0
            ),
            "overall_recall": overall_recall,
            "overall_avg_cycles": overall_avg_cycles,
            "overall_avg_doc_vector_comparisons": overall_avg_doc_vector_comparisons,
            "overall_avg_local_doc_vector_comparisons": (
                overall_avg_local_doc_vector_comparisons
            ),
            "overall_avg_neighbor_doc_vector_comparisons": (
                overall_avg_neighbor_doc_vector_comparisons
            ),
            "overall_avg_routed_query_memory_comparisons": (
                overall_avg_routed_query_memory_comparisons
            ),
            "overall_avg_total_vector_comparisons": overall_avg_total_vector_comparisons,
            **{
                f"overall_avg_{name}": (
                    self.total_separate_costs[name] / self.executed_queries
                    if self.executed_queries
                    else 0.0
                )
                for name in self.SEPARATE_COST_FIELDS
            },
            **_usage_rates(self.total_separate_costs, prefix="overall_"),
            **_rank_summary(self.total_by_rank, prefix="overall_"),
            "overall_retrieval_recall": overall_retrieval_recall,
            "total_available_relevant_doc_count": self.total_available_relevant_docs,
            "total_retrieved_relevant_doc_count": self.total_retrieved_relevant_docs,
            "overall_avg_retrieved_relevant_doc_count": (
                overall_avg_retrieved_relevant_doc_count
            ),
            "overall_avg_requests_until_first_relevant": (
                overall_avg_requests_until_first_relevant
            ),
            "first_relevant_found_count": self.first_relevant_found_count,
            "overall_avg_requests_until_half_relevant": (
                overall_avg_requests_until_half_relevant
            ),
            "half_relevant_found_count": self.half_relevant_found_count,
            "overall_avg_requests_until_all_relevant": (
                overall_avg_requests_until_all_relevant
            ),
            "all_relevant_found_count": self.all_relevant_found_count,
            "overall_skip_rate": overall_skip_rate,
            "windows": self.windows,
        }
        self.metrics_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

