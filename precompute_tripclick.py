#!/usr/bin/env python3
"""Build ZeroRAG simulator artifacts from TripClick MedCPT embeddings.

Inputs (no text, embeddings only):
  * TripClick query embeddings, one row per raw log query, in log order
    (``tripclick_embeds.npy``, 5.3M x 768, MedCPT query encoder).
  * PubMed document embeddings (DiskANN ``.bin`` or ``.npy``, MedCPT article
    encoder). A document's id is its row index in this matrix.

Pipeline:
  1. Exact cosine top-K ground truth for the first N log queries (cached).
  2. Spherical k-means over those N query vectors -> topics (stand-in for MeSH).
  3. ZeroRAG/PubMedQA user model: per-peer Chinese-restaurant-process draw of
     topics (Dirichlet-multinomial, concentration = T * alpha), then a query
     drawn uniformly from the topic's pool (duplicates kept, so frequent
     queries stay frequent). New topics are chosen proportionally to cluster
     size by default to preserve TripClick's popularity skew.
  4. Each event targets its query's top-1 document. A peer owns the targets of
     its own queries plus ``d`` topical distractors drawn from ranks
     [distractor_rank_start, distractor_rank_end] of its own queries' ground
     truth (outside the relevant top-k, so never relevant to that query).
     With ``--inventory-mode sampled`` a peer instead owns ``--distractors-per-peer``
     docs drawn uniformly from the top-``gt_k`` of its own queries, top-1 not
     forced in.
  5. Write events / searchable / inventory / relevant-docs / embedding
     artifacts in the formats used by ``experiments/run_simulation.py``.

Stored embeddings are L2-normalised: the simulator scores with a raw dot
product, so normalisation makes its scores cosine similarities, matching the
ground truth.
"""

from __future__ import annotations

import os

# Keep BLAS/OpenMP polite on the shared cluster unless the caller overrides.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import argparse
import csv
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (  # noqa: E402
    AMAZON_EVENTS_FIELDNAMES,
    RELEVANT_DOC_IDS_BY_QID_FILENAME,
    SEARCHABLE_QUERY_FIELDNAMES,
    synthetic_timestamp_for_index,
)
from src.path_defaults import default_data_root  # noqa: E402

EVENTS_FILENAME = "events.csv"
RANDOMIZED_EVENTS_FILENAME = "metadata_seeded_randomized.csv.gz"
LOG_ORDER_EVENTS_FILENAME = "events_log_order.csv.gz"
SEEDED_SEARCHABLE_FILENAME = "seeded_searchable_queries.csv.gz"
PEER_FUTURE_DOCS_FILENAME = "peer_future_doc_ids.json.gz"
PEER_DOC_ROLES_FILENAME = "peer_doc_roles.json.gz"
QUERY_TOPICS_FILENAME = "query_topics.csv.gz"
SUMMARY_FILENAME = "tripclick_precompute_summary.json"

# PubMedQA defaults from the ZeroRAG paper: 23,904 MeSH topics * alpha 7e-5.
PAPER_CONCENTRATION = 23_904 * 7e-5

DEFAULT_QUERY_SOURCE = default_data_root() / "TripClick" / "datasets" / "tripclick_embeds.npy"
DEFAULT_DOC_SOURCE = Path("/mnt/nfs/shared/indexed1m/ann_vectors.bin")
DEFAULT_OUTPUT_DIR = default_data_root() / "tripclick"


def _log(message: str) -> None:
    print(f"[tripclick] {message}", flush=True)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _open_text_writer(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8", newline="")
    return path.open("w", encoding="utf-8", newline="")


def _file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size, "mtime": int(stat.st_mtime)}


def open_matrix(path: Path, limit: int | None = None) -> np.ndarray:
    """Memory-map a float32 matrix from ``.npy`` or DiskANN ``.bin`` (int32 n, int32 d header)."""

    if path.suffix == ".npy":
        matrix = np.load(path, mmap_mode="r")
    elif path.suffix == ".bin":
        n, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
        expected = 8 + n * d * 4
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: size {path.stat().st_size} != header-implied {expected}")
        matrix = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    else:
        raise ValueError(f"Unsupported matrix format: {path}")
    if matrix.dtype != np.float32 or matrix.ndim != 2:
        raise ValueError(f"{path}: expected 2-D float32, got {matrix.dtype} {matrix.shape}")
    if limit is not None:
        if limit > matrix.shape[0]:
            raise ValueError(f"{path}: requested {limit} rows but only {matrix.shape[0]} exist")
        matrix = matrix[:limit]
    return matrix


def normalized_copy(matrix: np.ndarray, *, chunk: int = 65_536) -> np.ndarray:
    out = np.empty(matrix.shape, dtype=np.float32)
    for start in range(0, matrix.shape[0], chunk):
        block = np.asarray(matrix[start : start + chunk], dtype=np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError(f"zero-norm vector in rows {start}..{start + len(block)}")
        out[start : start + len(block)] = block / norms
    return out


# --------------------------------------------------------------------------- #
# Stage 1: ground truth
# --------------------------------------------------------------------------- #
def compute_ground_truth(
    *,
    queries: np.ndarray,
    docs: np.ndarray,
    k: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    n = queries.shape[0]
    ids = np.empty((n, k), dtype=np.int32)
    scores = np.empty((n, k), dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_scores, batch_ids = faiss.knn(
            queries[start:end], docs, k, metric=faiss.METRIC_INNER_PRODUCT
        )
        ids[start:end] = batch_ids
        scores[start:end] = batch_scores
        elapsed = time.perf_counter() - started
        _log(f"ground truth {end}/{n} queries ({elapsed:.0f}s, eta {elapsed / end * (n - end):.0f}s)")
    if np.any(ids < 0):
        raise RuntimeError("faiss returned missing neighbours (k larger than corpus?)")
    return ids, scores


def load_or_compute_ground_truth(
    *,
    gt_dir: Path,
    meta: dict[str, Any],
    queries: np.ndarray,
    docs_loader,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    meta_path = gt_dir / "gt_meta.json"
    ids_path = gt_dir / "gt_ids.npy"
    scores_path = gt_dir / "gt_scores.npy"
    if meta_path.exists() and ids_path.exists() and scores_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached == meta:
            _log(f"reusing cached ground truth in {gt_dir}")
            return np.load(ids_path), np.load(scores_path)
        _log("cached ground truth does not match parameters; recomputing")
    docs = docs_loader()
    ids, scores = compute_ground_truth(queries=queries, docs=docs, k=meta["k"], batch_size=batch_size)
    gt_dir.mkdir(parents=True, exist_ok=True)
    np.save(ids_path, ids)
    np.save(scores_path, scores)
    _write_json(meta_path, meta)
    return ids, scores


# --------------------------------------------------------------------------- #
# Stage 2: topics
# --------------------------------------------------------------------------- #
def cluster_queries(queries: np.ndarray, *, k: int, niter: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    kmeans = faiss.Kmeans(queries.shape[1], k, niter=niter, seed=seed, spherical=True, verbose=False)
    kmeans.train(queries)
    _, assignment = kmeans.index.search(queries, 1)
    return kmeans.centroids.copy(), assignment[:, 0].astype(np.int32)


# --------------------------------------------------------------------------- #
# Stage 3: peers (ZeroRAG / PubMedQA user model)
# --------------------------------------------------------------------------- #
def sample_trace(
    *,
    peer_count: int,
    queries_per_peer: int,
    pools: list[np.ndarray],
    concentration: float,
    topic_choice: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Chinese-restaurant-process trace, as in ``precompute_pubmedqa_original_all_mesh._sample_trace``.

    Draw ``i`` of a peer reuses one of its topics with probability
    ``i / (i + concentration)`` (proportional to that topic's count so far),
    otherwise opens a new topic. ``concentration`` is ``T * alpha``.
    """

    topic_count = len(pools)
    sizes = np.asarray([len(pool) for pool in pools], dtype=np.float64)
    if np.any(sizes == 0):
        raise ValueError("empty topic pool")
    if topic_choice == "size":
        cumulative = np.cumsum(sizes / sizes.sum())
    elif topic_choice == "uniform":
        cumulative = None
    else:
        raise ValueError(f"unknown topic_choice {topic_choice!r}")

    total = peer_count * queries_per_peer
    user_ids = np.repeat(np.arange(peer_count, dtype=np.int32), queries_per_peer)
    topic_ids = np.empty(total, dtype=np.int32)
    source_rows = np.empty(total, dtype=np.int64)
    unique_topics_per_peer = np.empty(peer_count, dtype=np.int32)
    write = 0
    for peer in range(peer_count):
        counts: Counter[int] = Counter()
        for draw in range(queries_per_peer):
            if draw and rng.random() < draw / (draw + concentration):
                local = list(counts.keys())
                weights = np.asarray([counts[t] for t in local], dtype=np.float64)
                topic = int(local[int(np.searchsorted(np.cumsum(weights / weights.sum()), rng.random()))])
            elif cumulative is None:
                topic = int(rng.integers(0, topic_count))
            else:
                topic = int(min(np.searchsorted(cumulative, rng.random()), topic_count - 1))
            counts[topic] += 1
            pool = pools[topic]
            topic_ids[write] = topic
            source_rows[write] = pool[int(rng.integers(0, len(pool)))]
            write += 1
        unique_topics_per_peer[peer] = len(counts)

    summary = {
        "avg_unique_topics_per_peer": float(unique_topics_per_peer.mean()),
        "min_unique_topics_per_peer": int(unique_topics_per_peer.min()),
        "max_unique_topics_per_peer": int(unique_topics_per_peer.max()),
    }
    return user_ids, topic_ids, source_rows, summary


# --------------------------------------------------------------------------- #
# Stage 4: inventories
# --------------------------------------------------------------------------- #
def _rows_by_peer(user_ids: np.ndarray, source_rows: np.ndarray, peer_count: int):
    """Yield ``(peer, source rows of that peer's queries)``; ``user_ids`` must be sorted."""

    boundaries = np.searchsorted(user_ids, np.arange(peer_count + 1))
    for peer in range(peer_count):
        yield peer, source_rows[boundaries[peer] : boundaries[peer + 1]]


def _count_summary(label: str, docs_by_peer: dict[int, list[int]], shortfalls: int) -> dict[str, Any]:
    counts = np.asarray([len(v) for v in docs_by_peer.values()], dtype=np.int64)
    return {
        f"peers_with_{label}_shortfall": shortfalls,
        f"avg_{label}s_per_peer": float(counts.mean()) if len(counts) else 0.0,
        f"min_{label}s_per_peer": int(counts.min()) if len(counts) else 0,
    }


def build_inventories(
    *,
    user_ids: np.ndarray,
    source_rows: np.ndarray,
    gt_ids: np.ndarray,
    peer_count: int,
    distractors_per_peer: int,
    rank_start: int,
    rank_end: int,
    rng: np.random.Generator,
) -> tuple[dict[int, set[int]], dict[int, list[int]], dict[str, Any]]:
    """Targets = top-1 of each own query; distractors = ranks [rank_start, rank_end] (1-based) of own queries."""

    targets_by_peer: dict[int, set[int]] = {}
    distractors_by_peer: dict[int, list[int]] = {}
    shortfalls = 0
    for peer, rows in _rows_by_peer(user_ids, source_rows, peer_count):
        targets = {int(doc) for doc in gt_ids[rows, 0].tolist()}
        targets_by_peer[peer] = targets
        if distractors_per_peer <= 0:
            distractors_by_peer[peer] = []
            continue
        candidates = gt_ids[rows, rank_start - 1 : rank_end].ravel()
        candidates = candidates[rng.permutation(len(candidates))]
        _, first = np.unique(candidates, return_index=True)
        ordered = candidates[np.sort(first)]
        ordered = [int(doc) for doc in ordered.tolist() if int(doc) not in targets]
        chosen = ordered[:distractors_per_peer]
        if len(chosen) < distractors_per_peer:
            shortfalls += 1
        distractors_by_peer[peer] = chosen
    return targets_by_peer, distractors_by_peer, _count_summary("distractor", distractors_by_peer, shortfalls)


def build_inventories_sampled(
    *,
    user_ids: np.ndarray,
    source_rows: np.ndarray,
    gt_ids: np.ndarray,
    peer_count: int,
    docs_per_peer: int,
    relevant_k: int,
    rng: np.random.Generator,
) -> tuple[dict[int, set[int]], dict[int, list[int]], dict[str, Any]]:
    """Each peer holds ``docs_per_peer`` docs drawn uniformly, without replacement,
    from the distinct docs in the top-``gt_k`` of its own queries.

    The own top-1 is not forced in. Returned in the same shape as
    ``build_inventories``: "targets" are the sampled docs that happen to be the
    top-1 of one of the peer's queries, "distractors" are the rest.
    The summary reports, averaged over peers, the fraction of the peer's own
    top-1 docs and of its own top-``relevant_k`` docs that it ended up holding.
    """

    targets_by_peer: dict[int, set[int]] = {}
    distractors_by_peer: dict[int, list[int]] = {}
    shortfalls = 0
    own_top1_held: list[float] = []
    own_topk_held: list[float] = []
    for peer, rows in _rows_by_peer(user_ids, source_rows, peer_count):
        pool = np.unique(gt_ids[rows].ravel())
        if len(pool) < docs_per_peer:
            shortfalls += 1
        chosen = rng.choice(pool, size=min(docs_per_peer, len(pool)), replace=False)
        own_top1 = {int(doc) for doc in gt_ids[rows, 0].tolist()}
        held = {int(doc) for doc in chosen.tolist()}
        targets_by_peer[peer] = held & own_top1
        distractors_by_peer[peer] = sorted(held - own_top1)
        own_top1_held.append(len(targets_by_peer[peer]) / len(own_top1) if own_top1 else 0.0)
        own_topk = {int(doc) for doc in gt_ids[rows, :relevant_k].ravel().tolist()}
        own_topk_held.append(len(held & own_topk) / len(own_topk) if own_topk else 0.0)
    docs_by_peer = {p: [*targets_by_peer[p], *distractors_by_peer[p]] for p in targets_by_peer}
    summary = _count_summary("doc", docs_by_peer, shortfalls)
    summary["avg_own_top1_held_fraction"] = float(np.mean(own_top1_held)) if own_top1_held else 0.0
    summary["avg_own_topk_held_fraction"] = float(np.mean(own_topk_held)) if own_topk_held else 0.0
    return targets_by_peer, distractors_by_peer, summary


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def precompute(args: argparse.Namespace) -> dict[str, Any]:
    import faiss

    faiss.omp_set_num_threads(args.threads)
    started = time.perf_counter()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if not 1 <= args.relevant_k <= args.gt_k:
        raise SystemExit("--relevant-k must be within [1, --gt-k]")
    if args.inventory_mode == "targets":
        if args.distractors_per_peer > 0 and not (
            args.relevant_k < args.distractor_rank_start <= args.distractor_rank_end <= args.gt_k
        ):
            raise SystemExit("distractor ranks must satisfy relevant_k < start <= end <= gt_k")
    elif args.inventory_mode == "sampled" and args.distractors_per_peer < args.relevant_k:
        raise SystemExit("--distractors-per-peer must be >= k")

    # ---- queries -----------------------------------------------------------
    query_source = args.query_source
    query_matrix = open_matrix(query_source, args.num_queries)
    _log(f"normalising {query_matrix.shape[0]} queries from {query_source}")
    queries = normalized_copy(query_matrix)
    dim = queries.shape[1]

    # ---- ground truth -----------------------------------------------------
    doc_source = args.doc_source
    doc_matrix = open_matrix(doc_source, args.doc_limit)
    doc_count = int(doc_matrix.shape[0])
    if doc_matrix.shape[1] != dim:
        raise SystemExit(f"dimension mismatch: queries {dim}, docs {doc_matrix.shape[1]}")
    docs_cache: dict[str, np.ndarray] = {}

    def load_docs() -> np.ndarray:
        if "docs" not in docs_cache:
            _log(f"loading + normalising {doc_count} documents from {doc_source}")
            docs_cache["docs"] = normalized_copy(doc_matrix)
        return docs_cache["docs"]

    gt_meta = {
        "k": args.gt_k,
        "metric": "cosine",
        "num_queries": int(queries.shape[0]),
        "query_source": _file_fingerprint(query_source),
        "doc_source": _file_fingerprint(doc_source),
        "doc_count": doc_count,
    }
    gt_ids, gt_scores = load_or_compute_ground_truth(
        gt_dir=out_dir / "ground_truth",
        meta=gt_meta,
        queries=queries,
        docs_loader=load_docs,
        batch_size=args.gt_batch_size,
    )

    # ---- topics -----------------------------------------------------------
    _log(f"spherical k-means: {args.num_topics} topics over {queries.shape[0]} queries")
    centroids, topic_of_row = cluster_queries(queries, k=args.num_topics, niter=args.kmeans_iters, seed=args.seed)
    topics_dir = out_dir / "topics"
    topics_dir.mkdir(parents=True, exist_ok=True)
    np.save(topics_dir / "centroids.npy", centroids)
    np.save(topics_dir / "query_topic_by_source_row.npy", topic_of_row)
    pools = [np.flatnonzero(topic_of_row == t) for t in range(args.num_topics)]
    nonempty = [t for t, pool in enumerate(pools) if len(pool)]
    if len(nonempty) != len(pools):
        _log(f"dropping {len(pools) - len(nonempty)} empty clusters")
    pools = [pools[t] for t in nonempty]
    topic_labels = np.asarray(nonempty, dtype=np.int32)
    pool_sizes = np.asarray([len(p) for p in pools])

    # ---- peers ------------------------------------------------------------
    concentration = args.concentration
    alpha = concentration / len(pools)
    _log(f"sampling {args.num_peers} peers x {args.queries_per_peer} queries (T*alpha={concentration:.4f}, alpha={alpha:.3g})")
    user_ids, local_topic_ids, source_rows, trace_summary = sample_trace(
        peer_count=args.num_peers,
        queries_per_peer=args.queries_per_peer,
        pools=pools,
        concentration=concentration,
        topic_choice=args.topic_choice,
        rng=rng,
    )
    topic_ids = topic_labels[local_topic_ids]
    event_count = int(user_ids.shape[0])
    target_docs = gt_ids[source_rows, 0]

    if args.inventory_mode == "targets":
        targets_by_peer, distractors_by_peer, inventory_summary = build_inventories(
            user_ids=user_ids,
            source_rows=source_rows,
            gt_ids=gt_ids,
            peer_count=args.num_peers,
            distractors_per_peer=args.distractors_per_peer,
            rank_start=args.distractor_rank_start,
            rank_end=args.distractor_rank_end,
            rng=rng,
        )
    else:
        targets_by_peer, distractors_by_peer, inventory_summary = build_inventories_sampled(
            user_ids=user_ids,
            source_rows=source_rows,
            gt_ids=gt_ids,
            peer_count=args.num_peers,
            docs_per_peer=args.distractors_per_peer,
            relevant_k=args.relevant_k,
            rng=rng,
        )

    owners: dict[int, set[int]] = defaultdict(set)
    target_owners: dict[int, set[int]] = defaultdict(set)
    for peer, docs in targets_by_peer.items():
        for doc in docs:
            owners[doc].add(peer)
            target_owners[doc].add(peer)
    for peer, docs in distractors_by_peer.items():
        for doc in docs:
            owners[doc].add(peer)

    searchable = np.fromiter(
        (bool(owners[int(d)] - {int(u)}) for u, d in zip(user_ids.tolist(), target_docs.tolist())),
        dtype=bool,
        count=event_count,
    )
    searchable_targets_only = np.fromiter(
        (bool(target_owners[int(d)] - {int(u)}) for u, d in zip(user_ids.tolist(), target_docs.tolist())),
        dtype=bool,
        count=event_count,
    )
    # Same check over each event's whole relevant set (top-relevant_k), as the
    # multi_relevant simulator scores it, but excluding the querier, whose own
    # copies a search never counts.
    retrievable_relevant = np.empty(event_count, dtype=np.float64)
    for qid, (user, row) in enumerate(zip(user_ids.tolist(), source_rows.tolist())):
        relevant_docs = gt_ids[row, : args.relevant_k].tolist()
        retrievable_relevant[qid] = sum(
            1 for doc in relevant_docs if owners.get(int(doc), set()) - {user}
        ) / len(relevant_docs)

    # ---- embeddings -------------------------------------------------------
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    # owners is a defaultdict, so lookups above may have added unheld docs with no owners
    held_docs = np.asarray(sorted(doc for doc, peers in owners.items() if peers), dtype=np.int64)
    docs = load_docs() if docs_cache or held_docs.size > doc_count // 4 else None
    doc_vectors = docs[held_docs] if docs is not None else normalized_copy(doc_matrix[held_docs])
    doc_keys = np.asarray([str(int(d)) for d in held_docs])
    np.save(emb_dir / "doc_keys.npy", doc_keys)
    np.save(emb_dir / "doc_embeddings.npy", doc_vectors.astype(np.float32, copy=False))
    del doc_vectors

    unique_rows = np.unique(source_rows)
    width = max(7, len(str(int(unique_rows.max()))))

    def query_key(row: int) -> str:
        return f"tc{int(row):0{width}d}"

    query_keys = np.asarray([query_key(r) for r in unique_rows])
    np.save(emb_dir / "query_keys.npy", query_keys)
    np.save(emb_dir / "query_embeddings.npy", queries[unique_rows])

    # ---- events -----------------------------------------------------------
    def event_row(qid: int, event_index: int) -> dict[str, Any]:
        return {
            "timestamp": synthetic_timestamp_for_index(event_index),
            "qid": qid,
            "user_id": int(user_ids[qid]),
            "query": query_key(int(source_rows[qid])),
            "target_doc_id": str(int(target_docs[qid])),
            "candidate_doc_ids": "[]",
        }

    orders = {
        EVENTS_FILENAME: np.arange(event_count),
        RANDOMIZED_EVENTS_FILENAME: np.random.default_rng(args.seed + 4).permutation(event_count),
        LOG_ORDER_EVENTS_FILENAME: np.lexsort((np.arange(event_count), source_rows)),
    }
    for filename, order in orders.items():
        with _open_text_writer(out_dir / filename) as handle:
            writer = csv.DictWriter(handle, fieldnames=AMAZON_EVENTS_FIELDNAMES)
            writer.writeheader()
            for event_index, qid in enumerate(order.tolist()):
                writer.writerow(event_row(int(qid), event_index))

    with _open_text_writer(out_dir / SEEDED_SEARCHABLE_FILENAME) as handle:
        writer = csv.DictWriter(handle, fieldnames=SEARCHABLE_QUERY_FIELDNAMES)
        writer.writeheader()
        for qid in range(event_count):
            writer.writerow({"query_id": qid, "searchable": "true" if searchable[qid] else "false"})

    with _open_text_writer(out_dir / QUERY_TOPICS_FILENAME) as handle:
        fields = (
            "qid", "user_id", "query", "source_row", "topic_id", "target_doc_id",
            "target_similarity", "searchable", "searchable_targets_only",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for qid in range(event_count):
            row = int(source_rows[qid])
            writer.writerow({
                "qid": qid,
                "user_id": int(user_ids[qid]),
                "query": query_key(row),
                "source_row": row,
                "topic_id": int(topic_ids[qid]),
                "target_doc_id": str(int(target_docs[qid])),
                "target_similarity": f"{float(gt_scores[row, 0]):.6f}",
                "searchable": "true" if searchable[qid] else "false",
                "searchable_targets_only": "true" if searchable_targets_only[qid] else "false",
            })

    relevant = {
        str(qid): [str(int(d)) for d in gt_ids[int(source_rows[qid]), : args.relevant_k].tolist()]
        for qid in range(event_count)
    }
    with gzip.open(out_dir / RELEVANT_DOC_IDS_BY_QID_FILENAME, "wt", encoding="utf-8") as handle:
        json.dump(relevant, handle)

    with gzip.open(out_dir / PEER_FUTURE_DOCS_FILENAME, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                str(p): sorted(str(d) for d in targets_by_peer[p] | set(distractors_by_peer[p]))
                for p in range(args.num_peers)
            },
            handle,
            sort_keys=True,
        )
    with gzip.open(out_dir / PEER_DOC_ROLES_FILENAME, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                str(p): {
                    "targets": sorted(str(d) for d in targets_by_peer[p]),
                    "distractors": [str(d) for d in distractors_by_peer[p]],
                }
                for p in range(args.num_peers)
            },
            handle,
            sort_keys=True,
        )

    # ---- manifest + summary ----------------------------------------------
    manifest = {
        "dataset": "tripclick",
        "metadata_path": str(out_dir / RANDOMIZED_EVENTS_FILENAME),
        "searchable_queries_path": str(out_dir / SEEDED_SEARCHABLE_FILENAME),
        "output_dir": str(emb_dir),
        "model": "ncbi/MedCPT (query encoder for queries, article encoder for documents)",
        "embedding_dim": dim,
        "embedding_dtype": "float32",
        "embeddings_l2_normalized": True,
        "query_keys_path": str(emb_dir / "query_keys.npy"),
        "query_embeddings_path": str(emb_dir / "query_embeddings.npy"),
        "query_count": int(unique_rows.size),
        "doc_keys_path": str(emb_dir / "doc_keys.npy"),
        "doc_embeddings_path": str(emb_dir / "doc_embeddings.npy"),
        "doc_count": int(held_docs.size),
        "doc_id_semantics": "row index in doc_source",
    }
    _write_json(emb_dir / "manifest.json", manifest)

    owner_counts = np.asarray([len(owners[int(d)]) for d in np.unique(target_docs)], dtype=np.int64)
    docs_per_peer = np.asarray(
        [len(targets_by_peer[p] | set(distractors_by_peer[p])) for p in range(args.num_peers)], dtype=np.int64
    )
    top1 = gt_scores[source_rows, 0]
    summary = {
        "dataset": "tripclick",
        "output_dir": str(out_dir),
        "parameters": {
            "query_source": _file_fingerprint(query_source),
            "doc_source": _file_fingerprint(doc_source),
            "num_queries": int(queries.shape[0]),
            "doc_count": doc_count,
            "gt_k": args.gt_k,
            "relevant_k": args.relevant_k,
            "num_topics_requested": args.num_topics,
            "num_topics_nonempty": len(pools),
            "kmeans_iters": args.kmeans_iters,
            "num_peers": args.num_peers,
            "queries_per_peer": args.queries_per_peer,
            "concentration_T_alpha": concentration,
            "dirichlet_alpha": alpha,
            "topic_choice": args.topic_choice,
            "inventory_mode": args.inventory_mode,
            **(
                {
                    "distractors_per_peer": args.distractors_per_peer,
                    "distractor_rank_start": args.distractor_rank_start,
                    "distractor_rank_end": args.distractor_rank_end,
                }
                if args.inventory_mode == "targets"
                else {"distractors_per_peer": args.distractors_per_peer}
            ),
            "seed": args.seed,
        },
        "counts": {
            "events": event_count,
            "unique_source_queries_used": int(unique_rows.size),
            "unique_targets": int(np.unique(target_docs).size),
            "held_docs": int(held_docs.size),
            "searchable_events": int(searchable.sum()),
            "searchable_fraction": float(searchable.mean()),
            "searchable_fraction_targets_only": float(searchable_targets_only.mean()),
            "relevant_searchable_fraction": float((retrievable_relevant > 0).mean()),
            "avg_retrievable_relevant_fraction": float(retrievable_relevant.mean()),
            "events_searchable_only_via_distractor_holders": int((searchable & ~searchable_targets_only).sum()),
        },
        "target_owner_count": {
            "mean": float(owner_counts.mean()),
            "median": float(np.median(owner_counts)),
            "single_owner_fraction": float((owner_counts == 1).mean()),
        },
        "docs_per_peer": {
            "mean": float(docs_per_peer.mean()),
            "min": int(docs_per_peer.min()),
            "max": int(docs_per_peer.max()),
        },
        "topic_pool_size": {
            "min": int(pool_sizes.min()),
            "median": float(np.median(pool_sizes)),
            "max": int(pool_sizes.max()),
        },
        "top1_cosine": {
            "mean": float(top1.mean()),
            "p05": float(np.percentile(top1, 5)),
            "p95": float(np.percentile(top1, 95)),
        },
        "trace": trace_summary,
        "inventory": inventory_summary,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    _write_json(out_dir / SUMMARY_FILENAME, summary)
    _log(f"wrote {out_dir / SUMMARY_FILENAME}")
    print(json.dumps(summary["counts"], indent=2), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query-source", type=Path, default=DEFAULT_QUERY_SOURCE)
    parser.add_argument("--doc-source", type=Path, default=DEFAULT_DOC_SOURCE)
    parser.add_argument("--doc-limit", type=int, default=None, help="use only the first N documents")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-queries", type=int, default=100_000, help="first N log queries")
    parser.add_argument("--gt-k", type=int, default=100)
    parser.add_argument("--gt-batch-size", type=int, default=4096)
    parser.add_argument("--relevant-k", type=int, default=10)
    parser.add_argument("--num-topics", type=int, default=1000)
    parser.add_argument("--kmeans-iters", type=int, default=20)
    parser.add_argument("--num-peers", type=int, default=10_000)
    parser.add_argument("--queries-per-peer", type=int, default=30)
    parser.add_argument("--concentration", type=float, default=PAPER_CONCENTRATION, help="T * alpha")
    parser.add_argument("--topic-choice", choices=("size", "uniform"), default="size")
    parser.add_argument(
        "--inventory-mode",
        choices=("targets", "sampled"),
        default="targets",
        help="targets: own top-1s + distractors from the distractor rank range; "
        "sampled: --distractors-per-peer docs drawn uniformly from the top-gt_k of own queries",
    )
    parser.add_argument("--distractors-per-peer", type=int, default=500, 
                        help="extra docs per peer outside the top-1 of its own queries" \
                        "or inventory size in sampled mode")
    parser.add_argument("--distractor-rank-start", type=int, default=11)
    parser.add_argument("--distractor-rank-end", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    return parser


def main() -> None:
    precompute(build_parser().parse_args())


if __name__ == "__main__":
    main()
