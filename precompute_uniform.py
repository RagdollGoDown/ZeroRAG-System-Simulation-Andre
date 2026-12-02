#!/usr/bin/env python3
"""Build ZeroRAG simulator artifacts from uniformly random embeddings.

A locality-free counterpart to ``precompute_tripclick.py``: no topics, no
popular queries, no peer specialisation. It follows the "Uniform" workload of
the CatapultDB paper (vectors drawn uniformly from ``[-1, 1]^d``), applied to
documents as well as queries.

Pipeline:
  1. Documents: ``P * D`` vectors from ``[-1, 1]^d``, L2-normalised. Document
     ``i`` belongs to peer ``i // D``, so every peer holds exactly ``D``
     documents and every document has exactly one owner. The vectors are
     i.i.d., so this is a uniformly random spread over peers.
  2. Queries: ``P * Q`` vectors drawn the same way from a separate stream.
     Query ``j`` is issued by peer ``j // Q``. Every query is used exactly
     once, so no query repeats.
  3. Exact cosine top-K ground truth for every query (cached, as for
     TripClick). An event targets its query's top-1 document; its relevant
     documents are the top ``relevant_k``.
  4. Events are replayed in a uniformly random order.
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
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from precompute_tripclick import (  # noqa: E402
    EVENTS_FILENAME,
    PEER_FUTURE_DOCS_FILENAME,
    RANDOMIZED_EVENTS_FILENAME,
    SEEDED_SEARCHABLE_FILENAME,
    _open_text_writer,
    _write_json,
    load_or_compute_ground_truth,
)
from src.dataset import (  # noqa: E402
    AMAZON_EVENTS_FIELDNAMES,
    RELEVANT_DOC_IDS_BY_QID_FILENAME,
    SEARCHABLE_QUERY_FIELDNAMES,
    synthetic_timestamp_for_index,
)
from src.path_defaults import default_data_root  # noqa: E402

QUERY_TARGETS_FILENAME = "query_targets.csv.gz"
SUMMARY_FILENAME = "uniform_precompute_summary.json"
VECTOR_DISTRIBUTION = "uniform on [-1, 1]^d, then L2-normalised"

DEFAULT_OUTPUT_DIR = default_data_root() / "uniform"


def _log(message: str) -> None:
    print(f"[uniform] {message}", flush=True)


def random_unit_vectors(
    count: int, dim: int, rng: np.random.Generator, *, chunk: int = 65_536
) -> np.ndarray:
    """``count`` vectors drawn uniformly from ``[-1, 1]^dim``, each L2-normalised.

    Rows are drawn in order from ``rng``, so the result does not depend on ``chunk``.
    """

    out = np.empty((count, dim), dtype=np.float32)
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        block = rng.random((end - start, dim), dtype=np.float32)
        block *= 2.0
        block -= 1.0
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        out[start:end] = block
    return out


def _key_width(count: int) -> int:
    return max(7, len(str(max(count - 1, 0))))


def precompute(args: argparse.Namespace) -> dict[str, Any]:
    import faiss

    faiss.omp_set_num_threads(args.threads)
    started = time.perf_counter()

    peers, queries_per_peer, docs_per_peer = args.num_peers, args.queries_per_peer, args.docs_per_peer
    if min(peers, queries_per_peer, docs_per_peer, args.dim) < 1:
        raise SystemExit("--num-peers, --queries-per-peer, --docs-per-peer and --dim must be >= 1")
    doc_count, query_count = peers * docs_per_peer, peers * queries_per_peer
    if not 1 <= args.relevant_k <= args.gt_k <= doc_count:
        raise SystemExit("need 1 <= --relevant-k <= --gt-k <= num_peers * docs_per_peer")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # One independent stream per step, so changing one step never reshuffles another.
    doc_rng, query_rng, trace_rng = (
        np.random.default_rng(stream) for stream in np.random.SeedSequence(args.seed).spawn(3)
    )

    # ---- vectors ----------------------------------------------------------
    _log(f"drawing {doc_count} documents ({peers} peers x {docs_per_peer}) and "
         f"{query_count} queries ({peers} peers x {queries_per_peer}), dim {args.dim}")
    docs = random_unit_vectors(doc_count, args.dim, doc_rng)
    queries = random_unit_vectors(query_count, args.dim, query_rng)
    doc_owner = np.arange(doc_count, dtype=np.int64) // docs_per_peer
    user_ids = np.arange(query_count, dtype=np.int64) // queries_per_peer

    # ---- ground truth -----------------------------------------------------
    # Vectors are a function of these parameters alone, so they key the cache.
    gt_meta = {
        "k": args.gt_k,
        "metric": "cosine",
        "num_queries": query_count,
        "doc_count": doc_count,
        "dim": args.dim,
        "num_peers": peers,
        "queries_per_peer": queries_per_peer,
        "docs_per_peer": docs_per_peer,
        "seed": args.seed,
        "vector_distribution": VECTOR_DISTRIBUTION,
    }
    gt_ids, gt_scores = load_or_compute_ground_truth(
        gt_dir=out_dir / "ground_truth",
        meta=gt_meta,
        queries=queries,
        docs_loader=lambda: docs,
        batch_size=args.gt_batch_size,
    )

    target_docs = gt_ids[:, 0].astype(np.int64)
    target_owner = doc_owner[target_docs]
    searchable = target_owner != user_ids
    relevant_ids = gt_ids[:, : args.relevant_k].astype(np.int64)
    relevant_held_elsewhere = doc_owner[relevant_ids] != user_ids[:, None]

    # ---- embeddings -------------------------------------------------------
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "doc_keys.npy", np.arange(doc_count).astype(str))
    np.save(emb_dir / "doc_embeddings.npy", docs)
    width = _key_width(query_count)

    def query_key(qid: int) -> str:
        return f"uq{qid:0{width}d}"

    np.save(emb_dir / "query_keys.npy", np.asarray([query_key(q) for q in range(query_count)]))
    np.save(emb_dir / "query_embeddings.npy", queries)

    # ---- events -----------------------------------------------------------
    def event_row(qid: int, event_index: int) -> dict[str, Any]:
        return {
            "timestamp": synthetic_timestamp_for_index(event_index),
            "qid": qid,
            "user_id": int(user_ids[qid]),
            "query": query_key(qid),
            "target_doc_id": str(int(target_docs[qid])),
            "candidate_doc_ids": "[]",
        }

    orders = {
        EVENTS_FILENAME: np.arange(query_count),
        RANDOMIZED_EVENTS_FILENAME: trace_rng.permutation(query_count),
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
        for qid in range(query_count):
            writer.writerow({"query_id": qid, "searchable": "true" if searchable[qid] else "false"})

    with _open_text_writer(out_dir / QUERY_TARGETS_FILENAME) as handle:
        fields = ("qid", "user_id", "query", "target_doc_id", "target_owner", "target_similarity", "searchable")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for qid in range(query_count):
            writer.writerow({
                "qid": qid,
                "user_id": int(user_ids[qid]),
                "query": query_key(qid),
                "target_doc_id": str(int(target_docs[qid])),
                "target_owner": int(target_owner[qid]),
                "target_similarity": f"{float(gt_scores[qid, 0]):.6f}",
                "searchable": "true" if searchable[qid] else "false",
            })

    with gzip.open(out_dir / RELEVANT_DOC_IDS_BY_QID_FILENAME, "wt", encoding="utf-8") as handle:
        json.dump({str(qid): [str(int(d)) for d in relevant_ids[qid].tolist()] for qid in range(query_count)}, handle)

    with gzip.open(out_dir / PEER_FUTURE_DOCS_FILENAME, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                str(peer): [str(doc) for doc in range(peer * docs_per_peer, (peer + 1) * docs_per_peer)]
                for peer in range(peers)
            },
            handle,
            sort_keys=True,
        )

    # ---- manifest + summary ----------------------------------------------
    manifest = {
        "dataset": "uniform",
        "metadata_path": str(out_dir / RANDOMIZED_EVENTS_FILENAME),
        "searchable_queries_path": str(out_dir / SEEDED_SEARCHABLE_FILENAME),
        "output_dir": str(emb_dir),
        "model": f"none: random vectors, {VECTOR_DISTRIBUTION}",
        "embedding_dim": args.dim,
        "embedding_dtype": "float32",
        "embeddings_l2_normalized": True,
        "query_keys_path": str(emb_dir / "query_keys.npy"),
        "query_embeddings_path": str(emb_dir / "query_embeddings.npy"),
        "query_count": query_count,
        "doc_keys_path": str(emb_dir / "doc_keys.npy"),
        "doc_embeddings_path": str(emb_dir / "doc_embeddings.npy"),
        "doc_count": doc_count,
        "doc_id_semantics": "row index in doc_embeddings.npy; owner peer = doc_id // docs_per_peer",
    }
    _write_json(emb_dir / "manifest.json", manifest)

    top1 = gt_scores[:, 0]
    top_relevant = gt_scores[:, args.relevant_k - 1]
    summary = {
        "dataset": "uniform",
        "output_dir": str(out_dir),
        "parameters": {
            "vector_distribution": VECTOR_DISTRIBUTION,
            "dim": args.dim,
            "num_peers": peers,
            "queries_per_peer": queries_per_peer,
            "docs_per_peer": docs_per_peer,
            "num_queries": query_count,
            "doc_count": doc_count,
            "gt_k": args.gt_k,
            "relevant_k": args.relevant_k,
            "seed": args.seed,
        },
        "counts": {
            "events": query_count,
            "docs": doc_count,
            "unique_targets": int(np.unique(target_docs).size),
            "searchable_events": int(searchable.sum()),
            "searchable_fraction": float(searchable.mean()),
            # Ceiling on retrieval recall: relevant docs another peer can return.
            "relevant_held_by_other_peer_fraction": float(relevant_held_elsewhere.mean()),
        },
        "docs_per_peer": {"mean": float(docs_per_peer), "min": docs_per_peer, "max": docs_per_peer},
        "top1_cosine": {
            "mean": float(top1.mean()),
            "p05": float(np.percentile(top1, 5)),
            "p95": float(np.percentile(top1, 95)),
        },
        # How far the top-1 stands out from the last relevant doc: small = weak nearest neighbours.
        "top1_minus_top_relevant_cosine": {
            "relevant_k": args.relevant_k,
            "mean": float((top1 - top_relevant).mean()),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    _write_json(out_dir / SUMMARY_FILENAME, summary)
    _log(f"wrote {out_dir / SUMMARY_FILENAME}")
    print(json.dumps(summary["counts"], indent=2), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-peers", type=int, default=10_000)
    parser.add_argument("--queries-per-peer", type=int, default=30)
    parser.add_argument("--docs-per-peer", type=int, default=50)
    parser.add_argument("--dim", type=int, default=768, help="embedding dimension (MedCPT: 768)")
    parser.add_argument("--gt-k", type=int, default=100)
    parser.add_argument("--gt-batch-size", type=int, default=4096)
    parser.add_argument("--relevant-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    return parser


def main() -> None:
    precompute(build_parser().parse_args())


if __name__ == "__main__":
    main()
