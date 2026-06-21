#!/usr/bin/env python3
"""Materialize CPU-only text candidate roots from Q1 source-balanced splits.

The output mirrors the candidate-root file layout used by Stage-B scripts, but
queries/documents intentionally do not contain embeddings. This keeps the data
engineering step CPU-only and makes the remaining embedding fill explicit.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any


DEFAULT_DATA_BANK_DIR = Path("/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1")
DEFAULT_BEIR_ROOT = Path("/home/huoju/leask/data/beir_official")
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_BANK_DIR / "text_candidate_roots"

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
STOPWORDS = {
    "a",
    "about",
    "after",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "but",
    "by",
    "can",
    "could",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "my",
    "not",
    "of",
    "on",
    "or",
    "our",
    "should",
    "so",
    "than",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}


@dataclass
class TextRecord:
    text: str
    title: str = ""
    metadata: dict[str, Any] | None = None


class BM25Index:
    def __init__(self, docs: dict[str, TextRecord], *, k1: float = 1.2, b: float = 0.75):
        self.doc_ids = list(docs)
        self.doc_len: list[int] = []
        self.inverted: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.k1 = k1
        self.b = b
        total_len = 0
        for idx, doc_id in enumerate(self.doc_ids):
            text = docs[doc_id].text
            counts = Counter(tokenize(text))
            length = sum(counts.values())
            self.doc_len.append(length)
            total_len += length
            for term, tf in counts.items():
                self.inverted[term].append((idx, tf))
        self.n_docs = len(self.doc_ids)
        self.avgdl = total_len / max(1, self.n_docs)

    def score(self, query_text: str) -> dict[str, float]:
        query_terms = set(tokenize(query_text))
        scores: dict[int, float] = defaultdict(float)
        if not query_terms or not self.doc_ids:
            return {}
        for term in query_terms:
            postings = self.inverted.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in postings:
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[doc_idx] / max(1e-9, self.avgdl)
                )
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return {self.doc_ids[idx]: score for idx, score in scores.items()}

    def topk(self, query_text: str, k: int) -> list[tuple[str, float]]:
        scores = self.score(query_text)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in TOKEN_RE.finditer(text or ""):
        token = match.group(0).lower()
        if len(token) <= 1 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-bank-dir", type=Path, default=DEFAULT_DATA_BANK_DIR)
    parser.add_argument("--beir-root", type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=80)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "gate_dev", "heldout"],
        choices=["train", "gate_dev", "heldout", "mining"],
    )
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        default=0,
        help="Optional smoke cap after reading each split. 0 means all rows.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if line.strip():
                yield idx, json.loads(line)


def parse_beir_query_id(query_id: str | None) -> tuple[str, str] | None:
    if not query_id:
        return None
    parts = query_id.split(":")
    if len(parts) >= 4 and parts[0].startswith("beir") and parts[2] == "q":
        return parts[1], parts[3]
    return None


def parse_beir_doc_id(doc_id: str | None) -> tuple[str, str] | None:
    if not doc_id:
        return None
    parts = doc_id.split(":")
    if len(parts) >= 4 and parts[0].startswith("beir") and parts[2] == "d":
        return parts[1], parts[3]
    return None


def normalize_text_record(
    *,
    text: str | None,
    title: str | None = "",
    metadata: dict[str, Any] | None = None,
) -> TextRecord | None:
    clean_text = (text or "").strip()
    clean_title = (title or "").strip()
    if not clean_text and not clean_title:
        return None
    full_text = f"{clean_title}\n{clean_text}".strip() if clean_title else clean_text
    return TextRecord(text=full_text, title=clean_title, metadata=metadata or {})


def load_trec_queries(data_bank_dir: Path) -> dict[str, TextRecord]:
    out: dict[str, TextRecord] = {}
    path = data_bank_dir / "rows" / "trec_dl_queries.enriched.jsonl"
    if not path.exists():
        return out
    for _idx, row in iter_jsonl(path):
        record = normalize_text_record(
            text=row.get("query_text"),
            metadata={"source": "trec_dl_queries", "dataset_id": row.get("dataset_id")},
        )
        if record:
            out[str(row["query_id"])] = record
    return out


def collect_rows(
    data_bank_dir: Path,
    splits: list[str],
    max_rows_per_split: int,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, TextRecord],
    dict[str, TextRecord],
    dict[str, dict[str, dict[str, float]]],
    dict[str, set[str]],
    dict[str, set[str]],
    Counter,
]:
    split_rows: dict[str, list[dict[str, Any]]] = {}
    query_texts: dict[str, TextRecord] = {}
    doc_texts: dict[str, TextRecord] = {}
    qrels: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    needed_beir_queries: dict[str, set[str]] = defaultdict(set)
    needed_beir_docs: dict[str, set[str]] = defaultdict(set)
    stats: Counter = Counter()

    split_dir = data_bank_dir / "splits"
    for split in splits:
        path = split_dir / f"q1_{split}.source_balanced.jsonl"
        rows: list[dict[str, Any]] = []
        for idx, row in iter_jsonl(path):
            if max_rows_per_split and len(rows) >= max_rows_per_split:
                break
            rows.append(row)
            stats[f"{split}:rows_read"] += 1

            query_id = str(row.get("query_id") or "")
            doc_id = str(row.get("doc_id") or "")

            query_record = normalize_text_record(
                text=row.get("query_text"),
                title=row.get("query_title"),
                metadata={"inline_source": row.get("row_kind"), "split": split},
            )
            if query_id and query_record:
                query_texts.setdefault(query_id, query_record)
            doc_record = normalize_text_record(
                text=row.get("doc_text"),
                title=row.get("doc_title"),
                metadata={"inline_source": row.get("row_kind"), "split": split},
            )
            if doc_id and doc_record:
                doc_texts.setdefault(doc_id, doc_record)

            beir_query = parse_beir_query_id(query_id)
            if beir_query:
                needed_beir_queries[beir_query[0]].add(beir_query[1])
            if doc_id:
                beir_doc = parse_beir_doc_id(doc_id)
                if beir_doc:
                    needed_beir_docs[beir_doc[0]].add(beir_doc[1])

            if row.get("row_kind") == "candidate_row":
                for candidate_doc_id in row.get("candidate_doc_ids") or []:
                    beir_doc = parse_beir_doc_id(str(candidate_doc_id))
                    if beir_doc:
                        needed_beir_docs[beir_doc[0]].add(beir_doc[1])
                for candidate_doc_id, label in zip(
                    row.get("candidate_doc_ids") or [],
                    row.get("labels") or [],
                ):
                    try:
                        label_value = float(label)
                    except (TypeError, ValueError):
                        label_value = 0.0
                    if label_value > 0.0:
                        qrels[split][query_id][str(candidate_doc_id)] = max(
                            label_value,
                            qrels[split][query_id].get(str(candidate_doc_id), 0.0),
                        )
            else:
                try:
                    label_value = float(row.get("binary_label", row.get("label", 1.0)) or 0.0)
                except (TypeError, ValueError):
                    label_value = 0.0
                if query_id and doc_id and label_value > 0.0:
                    qrels[split][query_id][doc_id] = max(
                        label_value,
                        qrels[split][query_id].get(doc_id, 0.0),
                    )
        split_rows[split] = rows
    return (
        split_rows,
        query_texts,
        doc_texts,
        qrels,
        needed_beir_queries,
        needed_beir_docs,
        stats,
    )


def load_needed_beir_queries(
    beir_root: Path,
    needed: dict[str, set[str]],
    query_texts: dict[str, TextRecord],
    stats: Counter,
) -> None:
    for dataset_id, raw_ids in sorted(needed.items()):
        missing = set(raw_ids)
        path = beir_root / dataset_id / "queries.jsonl"
        if not path.exists():
            stats[f"missing_beir_queries_file:{dataset_id}"] += len(raw_ids)
            continue
        for _idx, row in iter_jsonl(path):
            raw_id = str(row.get("_id"))
            if raw_id not in missing:
                continue
            query_id = f"beir15:{dataset_id}:q:{raw_id}"
            record = normalize_text_record(
                text=row.get("text"),
                metadata={"dataset_id": dataset_id, "raw_id": raw_id, "source": "beir"},
            )
            if record:
                query_texts.setdefault(query_id, record)
            missing.remove(raw_id)
            if not missing:
                break
        stats[f"missing_beir_queries:{dataset_id}"] += len(missing)


def load_needed_beir_docs(
    beir_root: Path,
    needed: dict[str, set[str]],
    doc_texts: dict[str, TextRecord],
    stats: Counter,
) -> None:
    for dataset_id, raw_ids in sorted(needed.items()):
        missing = set(raw_ids)
        path = beir_root / dataset_id / "corpus.jsonl"
        if not path.exists():
            stats[f"missing_beir_corpus_file:{dataset_id}"] += len(raw_ids)
            continue
        for _idx, row in iter_jsonl(path):
            raw_id = str(row.get("_id"))
            if raw_id not in missing:
                continue
            doc_id = f"beir15:{dataset_id}:d:{raw_id}"
            record = normalize_text_record(
                title=row.get("title"),
                text=row.get("text"),
                metadata={"dataset_id": dataset_id, "raw_id": raw_id, "source": "beir"},
            )
            if record:
                doc_texts.setdefault(doc_id, record)
            missing.remove(raw_id)
            if not missing:
                break
        stats[f"missing_beir_docs:{dataset_id}"] += len(missing)


def corpus_for_doc_id(row: dict[str, Any], doc_id: str) -> str:
    if row.get("corpus_id"):
        return str(row["corpus_id"])
    beir_doc = parse_beir_doc_id(doc_id)
    if beir_doc:
        return f"beir15:{beir_doc[0]}"
    return "unknown"


def build_doc_pools(
    split_rows: dict[str, list[dict[str, Any]]],
    qrels: dict[str, dict[str, dict[str, float]]],
    doc_texts: dict[str, TextRecord],
) -> dict[str, dict[str, dict[str, TextRecord]]]:
    pools: dict[str, dict[str, dict[str, TextRecord]]] = defaultdict(lambda: defaultdict(dict))
    for split, rows in split_rows.items():
        for row in rows:
            if row.get("row_kind") == "candidate_row":
                for doc_id in row.get("candidate_doc_ids") or []:
                    doc_id = str(doc_id)
                    record = doc_texts.get(doc_id)
                    if record:
                        pools[split][corpus_for_doc_id(row, doc_id)][doc_id] = record
            else:
                doc_id = str(row.get("doc_id") or "")
                record = doc_texts.get(doc_id)
                if doc_id and record:
                    pools[split][corpus_for_doc_id(row, doc_id)][doc_id] = record
                for positive_doc_id in qrels[split].get(str(row.get("query_id") or ""), {}):
                    record = doc_texts.get(positive_doc_id)
                    if record:
                        pools[split][corpus_for_doc_id(row, positive_doc_id)][positive_doc_id] = record
    return pools


def row_qrel_labels(row: dict[str, Any], qrels: dict[str, dict[str, float]]) -> dict[str, float]:
    query_id = str(row.get("query_id") or "")
    labels = dict(qrels.get(query_id, {}))
    doc_id = str(row.get("doc_id") or "")
    if doc_id and row.get("row_kind") != "candidate_row":
        try:
            label = float(row.get("binary_label", row.get("label", 1.0)) or 0.0)
        except (TypeError, ValueError):
            label = 0.0
        if label > 0.0:
            labels[doc_id] = max(label, labels.get(doc_id, 0.0))
    return labels


def build_candidate_doc_ids(
    row: dict[str, Any],
    query_text: str,
    labels_by_doc: dict[str, float],
    index: BM25Index,
    candidate_k: int,
) -> tuple[list[str], list[float]]:
    positives = [
        doc_id for doc_id, label in sorted(labels_by_doc.items()) if label > 0.0
    ]
    scores_by_doc = index.score(query_text)
    candidates = list(positives)
    top_items = heapq.nlargest(
        max(candidate_k * 4, candidate_k + len(positives)),
        scores_by_doc.items(),
        key=lambda item: (item[1], item[0]),
    )
    for doc_id, _score in sorted(top_items, key=lambda item: (-item[1], item[0])):
        if doc_id not in labels_by_doc and doc_id not in candidates:
            candidates.append(doc_id)
        if len(candidates) >= candidate_k:
            break
    candidates = candidates[:candidate_k]
    scores = [float(scores_by_doc.get(doc_id, 0.0)) for doc_id in candidates]
    return candidates, scores


def materialize_split(
    *,
    split: str,
    rows: list[dict[str, Any]],
    output_root: Path,
    query_texts: dict[str, TextRecord],
    doc_texts: dict[str, TextRecord],
    qrels: dict[str, dict[str, float]],
    indexes: dict[str, BM25Index],
    candidate_k: int,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    candidate_path = output_root / "candidate_rows.jsonl"
    queries_path = output_root / "queries.jsonl"
    docs_path = output_root / "documents.jsonl"
    qrels_path = output_root / "quality_qrels.json"

    used_queries: set[str] = set()
    used_docs: set[str] = set()
    quality_qrels: dict[str, dict[str, float]] = defaultdict(dict)
    counters: Counter = Counter()
    generated_candidate_cache: dict[
        tuple[str, str],
        tuple[list[str], list[float], list[float]],
    ] = {}

    with candidate_path.open("w", encoding="utf-8") as out:
        for row_index, row in enumerate(rows):
            query_id = str(row.get("query_id") or "")
            query_record = query_texts.get(query_id)
            if not query_id or query_record is None:
                counters["dropped_missing_query_text"] += 1
                continue
            labels_by_doc = row_qrel_labels(row, qrels)
            if not labels_by_doc:
                counters["dropped_no_positive_label"] += 1
                continue
            corpus_id = str(row.get("corpus_id") or corpus_for_doc_id(row, next(iter(labels_by_doc))))
            candidate_doc_ids: list[str]
            bm25_scores: list[float]
            dense_scores: list[float]
            labels: list[float]

            if row.get("row_kind") == "candidate_row" and row.get("candidate_doc_ids"):
                candidate_doc_ids = [str(doc_id) for doc_id in row.get("candidate_doc_ids") or []]
                labels = [float(value) for value in row.get("labels") or []]
                bm25_scores = [float(value) for value in row.get("bm25_scores") or []]
                dense_scores = [float(value) for value in row.get("dense_scores") or []]
                if len(candidate_doc_ids) < candidate_k:
                    counters["dropped_short_original_candidate_row"] += 1
                    continue
                candidate_doc_ids = candidate_doc_ids[:candidate_k]
                labels = (labels + [0.0] * candidate_k)[:candidate_k]
                bm25_scores = (bm25_scores + [0.0] * candidate_k)[:candidate_k]
                dense_scores = (dense_scores + [0.0] * candidate_k)[:candidate_k]
                if not any(label > 0.0 for label in labels):
                    counters["dropped_original_no_positive_in_topk"] += 1
                    continue
            else:
                index = indexes.get(corpus_id)
                if index is None:
                    counters[f"dropped_missing_bm25_index:{corpus_id}"] += 1
                    continue
                cache_key = (corpus_id, query_id)
                cached = generated_candidate_cache.get(cache_key)
                if cached is None:
                    candidate_doc_ids, bm25_scores = build_candidate_doc_ids(
                        row,
                        query_record.text,
                        labels_by_doc,
                        index,
                        candidate_k,
                    )
                    if len(candidate_doc_ids) < candidate_k:
                        counters[f"dropped_short_bm25_candidate_row:{corpus_id}"] += 1
                        continue
                    labels = [
                        float(labels_by_doc.get(doc_id, 0.0))
                        for doc_id in candidate_doc_ids
                    ]
                    generated_candidate_cache[cache_key] = (
                        candidate_doc_ids,
                        bm25_scores,
                        labels,
                    )
                else:
                    candidate_doc_ids, bm25_scores, labels = cached
                dense_scores = [0.0] * len(candidate_doc_ids)
                if not any(label > 0.0 for label in labels):
                    counters["dropped_bm25_no_positive_in_topk"] += 1
                    continue

            missing_docs = [doc_id for doc_id in candidate_doc_ids if doc_id not in doc_texts]
            if missing_docs:
                counters["dropped_missing_doc_text"] += 1
                continue

            materialized = {
                "id": f"q1-text:{split}:{row_index}",
                "query_id": query_id,
                "candidate_doc_ids": candidate_doc_ids,
                "labels": labels,
                "bm25_scores": bm25_scores,
                "dense_scores": dense_scores,
                "split": "validation" if split == "gate_dev" else split,
                "source_family": (
                    f"q1_text_candidate:{row.get('sampler_bucket')}:{row.get('dataset_id')}"
                ),
                "row_category": row.get("row_category") or row.get("sampler_bucket"),
                "row_weight": float(row.get("row_weight") or 1.0),
                "q1_sampler_bucket": row.get("sampler_bucket"),
                "q1_source_row_identity": row.get("sampler_row_identity"),
                "embedding_status": "missing_cpu_only_text_root",
            }
            out.write(json_dumps(materialized) + "\n")
            counters["candidate_rows"] += 1
            counters[f"candidate_rows_by_bucket:{row.get('sampler_bucket')}"] += 1
            counters[f"candidate_rows_by_dataset:{row.get('dataset_id')}"] += 1
            used_queries.add(query_id)
            used_docs.update(candidate_doc_ids)
            for doc_id, label in zip(candidate_doc_ids, labels):
                if label > 0.0:
                    quality_qrels[query_id][doc_id] = max(
                        float(label),
                        quality_qrels[query_id].get(doc_id, 0.0),
                    )

    counters["bm25_generated_candidate_cache_entries"] = len(generated_candidate_cache)

    with queries_path.open("w", encoding="utf-8") as out:
        for query_id in sorted(used_queries):
            record = query_texts[query_id]
            out.write(
                json_dumps(
                    {
                        "id": query_id,
                        "text": record.text,
                        "metadata": {
                            **(record.metadata or {}),
                            "embedding_status": "missing_cpu_only_text_root",
                        },
                    }
                )
                + "\n"
            )
    with docs_path.open("w", encoding="utf-8") as out:
        for doc_id in sorted(used_docs):
            record = doc_texts[doc_id]
            out.write(
                json_dumps(
                    {
                        "id": doc_id,
                        "title": record.title,
                        "text": record.text,
                        "metadata": {
                            **(record.metadata or {}),
                            "embedding_status": "missing_cpu_only_text_root",
                        },
                    }
                )
                + "\n"
            )
    write_json(qrels_path, quality_qrels)
    write_json(
        output_root / "manifest.json",
        {
            "split": split,
            "candidate_k": candidate_k,
            "embedding_status": "missing_cpu_only_text_root",
            "candidate_rows": counters["candidate_rows"],
            "query_rows": len(used_queries),
            "document_rows": len(used_docs),
            "qrel_pairs": sum(len(items) for items in quality_qrels.values()),
            "counters": dict(counters),
            "outputs": {
                "candidate_rows": str(candidate_path),
                "queries": str(queries_path),
                "documents": str(docs_path),
                "quality_qrels": str(qrels_path),
            },
        },
    )
    return {
        "split": split,
        "output_root": str(output_root),
        "candidate_rows": counters["candidate_rows"],
        "query_rows": len(used_queries),
        "document_rows": len(used_docs),
        "qrel_pairs": sum(len(items) for items in quality_qrels.values()),
        "counters": dict(counters),
    }


def main() -> int:
    args = parse_args()
    if args.candidate_k <= 0:
        raise ValueError("--candidate-k must be positive")

    (
    split_rows,
    query_texts,
    doc_texts,
    qrels_by_split,
        needed_beir_queries,
        needed_beir_docs,
        stats,
    ) = collect_rows(args.data_bank_dir, args.splits, args.max_rows_per_split)
    query_texts.update(load_trec_queries(args.data_bank_dir))
    load_needed_beir_queries(args.beir_root, needed_beir_queries, query_texts, stats)
    load_needed_beir_docs(args.beir_root, needed_beir_docs, doc_texts, stats)

    doc_pools = build_doc_pools(split_rows, qrels_by_split, doc_texts)
    indexes = {
        split: {
            corpus_id: BM25Index(docs)
            for corpus_id, docs in sorted(split_pools.items())
            if len(docs) >= args.candidate_k
        }
        for split, split_pools in sorted(doc_pools.items())
    }

    summaries = []
    for split, rows in split_rows.items():
        summaries.append(
            materialize_split(
                split=split,
                rows=rows,
                output_root=args.output_dir / f"q1_{split}_text_candidate_root",
                query_texts=query_texts,
                doc_texts=doc_texts,
                qrels=qrels_by_split[split],
                indexes=indexes.get(split, {}),
                candidate_k=args.candidate_k,
            )
        )

    manifest = {
        "artifact_id": "RLT-SAE-Q1-TEXT-CANDIDATE-ROOTS",
        "data_bank_dir": str(args.data_bank_dir),
        "beir_root": str(args.beir_root),
        "output_dir": str(args.output_dir),
        "candidate_k": args.candidate_k,
        "embedding_status": "missing_cpu_only_text_root",
        "splits": args.splits,
        "max_rows_per_split": args.max_rows_per_split,
        "collection_stats": dict(stats),
        "doc_pool_sizes": {
            f"{split}:{corpus_id}": len(docs)
            for split, split_pools in sorted(doc_pools.items())
            for corpus_id, docs in sorted(split_pools.items())
        },
        "indexed_corpora": {
            f"{split}:{corpus_id}": len(index.doc_ids)
            for split, split_indexes in sorted(indexes.items())
            for corpus_id, index in sorted(split_indexes.items())
        },
        "split_summaries": summaries,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"output_dir": str(args.output_dir), "splits": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
