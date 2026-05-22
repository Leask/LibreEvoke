#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from research_sae_common import (
    ensure_dir,
    parse_vector,
    read_jsonl,
    tokenize,
    write_json,
    write_jsonl,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = Path('/Volumes/Betty/Tmp')
DEFAULT_OUTPUT_DIR = TMP_ROOT / 'psql_bm25s_sae_m80' / 'neutral-stage-a-smoke'
DEFAULT_BEIR_ROOT = TMP_ROOT / 'psql_bm25s_sae_beir15_shared'
DEFAULT_M52_ROOT = (
    TMP_ROOT
    / 'psql_bm25s_sae_m52_stage_a_smoke_test2'
    / 'm52-stage-a-format-smoke'
)
DEFAULT_M39_ROOT = (
    TMP_ROOT
    / 'psql_bm25s_sae_m39_train_merged'
    / 'm39-broad-plus-nfcorpus-expanded'
)
DEFAULT_REAL_ROOT = TMP_ROOT / 'psql_bm25s_sae_real_m20_pilot'
DEFAULT_BEIR_DATASETS = [
    'arguana',
    'fiqa',
    'msmarco',
    'nfcorpus',
    'scifact',
    'trec-covid',
]
DEFAULT_M39_DATASETS = [
    'fiqa',
    'msmarco',
    'm39-trec-covid-broad-neighborhood',
    'nfcorpus',
    'scifact',
]
DEFAULT_REAL_SOURCES = ['arxiv', 'pubmed']


@dataclass(frozen=True)
class TextRecord:
    raw_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class QueryRecord(TextRecord):
    relevant_ids: list[str]


class BM25Index:
    def __init__(
        self,
        rows: Sequence[TextRecord],
        *,
        k1: float,
        b: float,
    ) -> None:
        self.rows = list(rows)
        self.k1 = k1
        self.b = b
        self.doc_lens = np.asarray(
            [max(1, len(tokenize(row.text))) for row in self.rows],
            dtype=np.float32,
        )
        self.avg_len = float(np.mean(self.doc_lens)) if len(self.rows) else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self._build()

    def _build(self) -> None:
        doc_freq: Counter[str] = Counter()
        for index, row in enumerate(self.rows):
            counts = Counter(tokenize(row.text))
            for token, count in counts.items():
                self.postings[token].append((index, int(count)))
                doc_freq[token] += 1
        total_docs = max(1, len(self.rows))
        for token, freq in doc_freq.items():
            self.idf[token] = math.log(
                1.0 + (total_docs - freq + 0.5) / (freq + 0.5),
            )

    def top(self, query: str, *, k: int) -> list[tuple[str, float]]:
        scores = np.zeros(len(self.rows), dtype=np.float32)
        for token in set(tokenize(query)):
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf.get(token, 0.0)
            for index, term_freq in postings:
                doc_len = float(self.doc_lens[index])
                denom = term_freq + self.k1 * (
                    1.0 - self.b + self.b * doc_len / self.avg_len
                )
                scores[index] += idf * term_freq * (self.k1 + 1.0) / denom
        return top_scores(self.rows, scores, k=k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M80 neutral Stage-A candidate-set corpus artifacts.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--beir-root', type=Path, default=DEFAULT_BEIR_ROOT)
    parser.add_argument('--m52-root', type=Path, default=DEFAULT_M52_ROOT)
    parser.add_argument('--m39-root', type=Path, default=DEFAULT_M39_ROOT)
    parser.add_argument('--real-root', type=Path, default=DEFAULT_REAL_ROOT)
    parser.add_argument('--beir-datasets', nargs='+', default=DEFAULT_BEIR_DATASETS)
    parser.add_argument('--m39-datasets', nargs='+', default=DEFAULT_M39_DATASETS)
    parser.add_argument('--real-sources', nargs='+', default=DEFAULT_REAL_SOURCES)
    parser.add_argument('--max-docs-per-beir-dataset', type=int, default=400)
    parser.add_argument('--max-queries-per-beir-dataset', type=int, default=40)
    parser.add_argument('--max-docs-per-m39-dataset', type=int, default=300)
    parser.add_argument('--max-queries-per-m39-dataset', type=int, default=40)
    parser.add_argument('--max-m52-docs', type=int, default=400)
    parser.add_argument('--max-m52-queries', type=int, default=100)
    parser.add_argument('--max-real-docs-per-source', type=int, default=400)
    parser.add_argument('--include-policy-probe', action='store_true')
    parser.add_argument('--max-policy-docs', type=int, default=200)
    parser.add_argument('--candidate-k', type=int, default=64)
    parser.add_argument('--dense-negative-k', type=int, default=24)
    parser.add_argument('--bm25-negative-k', type=int, default=24)
    parser.add_argument('--random-negative-k', type=int, default=16)
    parser.add_argument('--min-text-chars', type=int, default=40)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=80)
    return parser.parse_args()


def stable_float(value: str, *, seed: int) -> float:
    digest = hashlib.sha1(f'{seed}:{value}'.encode('utf-8')).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def stable_sample(
    rows: Sequence[Any],
    *,
    limit: int,
    seed: int,
    key: str,
) -> list[Any]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    scored = [
        (stable_float(f'{key}:{row_key(row)}', seed=seed), row)
        for row in rows
    ]
    scored.sort(key=lambda item: item[0])
    return [row for _, row in scored[:limit]]


def row_key(row: Any) -> str:
    if isinstance(row, TextRecord):
        return row.raw_id
    return str(row)


def split_for_group(group_id: str, *, seed: int) -> str:
    value = stable_float(group_id, seed=seed)
    if value < 0.82:
        return 'train'
    if value < 0.92:
        return 'validation'
    return 'holdout'


def text_record(row: dict[str, Any]) -> TextRecord | None:
    raw_id = row.get('id', row.get('record_id'))
    text = str(row.get('text') or '').strip()
    if raw_id is None or not text:
        return None
    return TextRecord(
        raw_id=str(raw_id),
        text=text,
        embedding=parse_vector(row.get('embedding')),
        metadata=dict(row.get('metadata') or {}),
    )


def query_record(row: dict[str, Any]) -> QueryRecord | None:
    raw_id = row.get('id', row.get('record_id'))
    text = str(row.get('text') or '').strip()
    if raw_id is None or not text:
        return None
    relevant = [str(value) for value in row.get('relevant_ids') or []]
    return QueryRecord(
        raw_id=str(raw_id),
        text=text,
        embedding=parse_vector(row.get('embedding')),
        relevant_ids=relevant,
        metadata=dict(row.get('metadata') or {}),
    )


def load_text_records(path: Path, *, min_chars: int) -> list[TextRecord]:
    if not path.exists():
        return []
    rows: list[TextRecord] = []
    for row in read_jsonl(path):
        record = text_record(row)
        if record is None or len(record.text) < min_chars:
            continue
        rows.append(record)
    return rows


def load_query_records(
    path: Path,
    *,
    min_chars: int,
) -> list[QueryRecord]:
    if not path.exists():
        return []
    rows: list[QueryRecord] = []
    for row in read_jsonl(path):
        record = query_record(row)
        if record is None or len(record.text) < min_chars:
            continue
        rows.append(record)
    return rows


def load_qrels(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    rows: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        query_id = row.get('query_id', row.get('id', row.get('record_id')))
        if query_id is None:
            continue
        relevant = [str(value) for value in row.get('relevant_ids') or []]
        if relevant:
            rows[str(query_id)] = relevant
    return rows


def load_quality_qrels(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows: dict[str, list[str]] = {}
    for query_id, values in payload.items():
        if isinstance(values, dict):
            relevant = [
                str(doc_id)
                for doc_id, score in values.items()
                if float(score) > 0.0
            ]
        else:
            relevant = [str(doc_id) for doc_id in values]
        if relevant:
            rows[str(query_id)] = relevant
    return rows


def merge_qrels(dataset_dir: Path) -> dict[str, list[str]]:
    rows = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    for query_id, relevant in load_qrels(dataset_dir / 'qrels.jsonl').items():
        rows.setdefault(query_id, relevant)
    return rows


def top_scores(
    rows: Sequence[TextRecord],
    scores: np.ndarray,
    *,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or len(rows) == 0:
        return []
    k = min(k, len(rows))
    local = np.argpartition(-scores, k - 1)[:k]
    ordered = local[np.argsort(-scores[local])]
    return [(rows[int(index)].raw_id, float(scores[int(index)])) for index in ordered]


def dense_top(
    rows: Sequence[TextRecord],
    query: QueryRecord,
    *,
    k: int,
) -> list[tuple[str, float]]:
    if k <= 0 or not query.embedding:
        return []
    usable = [
        (index, row.embedding)
        for index, row in enumerate(rows)
        if row.embedding and len(row.embedding) == len(query.embedding)
    ]
    if not usable:
        return []
    matrix = np.asarray([embedding for _, embedding in usable], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix = matrix / norms
    query_vector = np.asarray(query.embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query_vector)
    if query_norm <= 0.0:
        return []
    scores = matrix @ (query_vector / query_norm)
    usable_rows = [rows[index] for index, _ in usable]
    return top_scores(usable_rows, scores, k=k)


def make_output_doc(
    *,
    record: TextRecord,
    output_id: str,
    source: str,
    source_family: str,
    kind: str,
    group_method: str,
    seed: int,
) -> dict[str, Any]:
    group_id = f'{source}:{record.raw_id}'
    return {
        'id': output_id,
        'text': record.text,
        'embedding': record.embedding,
        'group_id': group_id,
        'split': split_for_group(group_id, seed=seed),
        'source': source,
        'source_family': source_family,
        'kind': kind,
        'group_method': group_method,
        'metadata': {
            **record.metadata,
            'raw_id': record.raw_id,
        },
    }


def make_output_query(
    *,
    record: QueryRecord,
    output_id: str,
    source: str,
    source_family: str,
    group_method: str,
    seed: int,
) -> dict[str, Any]:
    group_id = f'{source}:q:{record.raw_id}'
    return {
        'id': output_id,
        'text': record.text,
        'embedding': record.embedding,
        'relevant_ids': [],
        'group_id': group_id,
        'split': split_for_group(group_id, seed=seed),
        'source': source,
        'source_family': source_family,
        'kind': 'query',
        'group_method': group_method,
        'metadata': {
            **record.metadata,
            'raw_id': record.raw_id,
        },
    }


def build_candidate_rows(
    *,
    source: str,
    source_family: str,
    queries: Sequence[QueryRecord],
    documents: Sequence[TextRecord],
    qrels: dict[str, list[str]],
    doc_output_ids: dict[str, str],
    query_output_ids: dict[str, str],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not queries or not documents:
        return [], {'candidate_queries': 0, 'skipped_queries': len(queries)}
    bm25 = BM25Index(documents, k1=args.bm25_k1, b=args.bm25_b)
    doc_ids = [row.raw_id for row in documents]
    rows: list[dict[str, Any]] = []
    skipped = 0
    for query in queries:
        relevant = [doc_id for doc_id in qrels.get(query.raw_id, []) if doc_id in doc_output_ids]
        if not relevant:
            skipped += 1
            continue
        candidate_sources: dict[str, set[str]] = defaultdict(set)
        scores: dict[str, dict[str, float]] = defaultdict(dict)
        for doc_id in relevant:
            candidate_sources[doc_id].add('qrel_positive')
            scores[doc_id]['label'] = 1.0
        for doc_id, score in dense_top(
            documents,
            query,
            k=args.dense_negative_k,
        ):
            candidate_sources[doc_id].add('dense_teacher')
            scores[doc_id]['dense'] = score
        for doc_id, score in bm25.top(query.text, k=args.bm25_negative_k):
            candidate_sources[doc_id].add('bm25')
            scores[doc_id]['bm25'] = score
        rng = random.Random(f'{args.seed}:{source}:{query.raw_id}')
        for doc_id in rng.sample(doc_ids, min(args.random_negative_k, len(doc_ids))):
            candidate_sources[doc_id].add('random')

        ordered = sorted(
            candidate_sources,
            key=lambda doc_id: (
                0 if doc_id in relevant else 1,
                -scores[doc_id].get('dense', 0.0),
                -scores[doc_id].get('bm25', 0.0),
                doc_id,
            ),
        )[: args.candidate_k]
        if not any(doc_id in relevant for doc_id in ordered):
            ordered = relevant[: args.candidate_k]
        rows.append(
            {
                'id': f'm80-cand:{source}:{query.raw_id}',
                'query_id': query_output_ids[query.raw_id],
                'candidate_doc_ids': [doc_output_ids[doc_id] for doc_id in ordered],
                'labels': [1.0 if doc_id in relevant else 0.0 for doc_id in ordered],
                'dense_scores': [
                    round(scores[doc_id].get('dense', 0.0), 6)
                    for doc_id in ordered
                ],
                'bm25_scores': [
                    round(scores[doc_id].get('bm25', 0.0), 6)
                    for doc_id in ordered
                ],
                'candidate_sources': [
                    sorted(candidate_sources[doc_id])
                    for doc_id in ordered
                ],
                'source': source,
                'source_family': source_family,
                'split': split_for_group(f'{source}:q:{query.raw_id}', seed=args.seed),
                'metadata': {
                    'raw_query_id': query.raw_id,
                    'raw_positive_doc_ids': relevant,
                    'group_method': 'qrel_candidates',
                },
            }
        )
    return rows, {'candidate_queries': len(rows), 'skipped_queries': skipped}


def read_supervised_dataset(
    *,
    root: Path,
    dataset: str,
    source_prefix: str,
    source_family: str,
    max_docs: int,
    max_queries: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    dataset_dir = root / dataset
    docs = load_text_records(
        dataset_dir / 'documents.jsonl',
        min_chars=args.min_text_chars,
    )
    queries = load_query_records(
        dataset_dir / 'queries.jsonl',
        min_chars=1,
    )
    qrels = merge_qrels(dataset_dir)
    queries = [
        query
        for query in queries
        if query.raw_id in qrels and qrels[query.raw_id]
    ]
    queries = stable_sample(
        queries,
        limit=max_queries,
        seed=args.seed,
        key=f'{source_prefix}:{dataset}:queries',
    )
    positive_ids = {
        doc_id
        for query in queries
        for doc_id in qrels.get(query.raw_id, [])
    }
    positive_docs = [row for row in docs if row.raw_id in positive_ids]
    sampled_docs = stable_sample(
        docs,
        limit=max_docs,
        seed=args.seed,
        key=f'{source_prefix}:{dataset}:docs',
    )
    selected_by_id = {row.raw_id: row for row in sampled_docs}
    selected_by_id.update({row.raw_id: row for row in positive_docs})
    selected_docs = sorted(selected_by_id.values(), key=lambda row: row.raw_id)
    source = f'{source_prefix}:{dataset}'
    doc_output_ids = {
        row.raw_id: f'{source}:d:{index:08d}'
        for index, row in enumerate(selected_docs)
    }
    query_output_ids = {
        row.raw_id: f'{source}:q:{index:08d}'
        for index, row in enumerate(queries)
    }
    output_docs = [
        make_output_doc(
            record=row,
            output_id=doc_output_ids[row.raw_id],
            source=source,
            source_family=source_family,
            kind='document',
            group_method='qrel_candidates',
            seed=args.seed,
        )
        for row in selected_docs
    ]
    output_queries = [
        make_output_query(
            record=row,
            output_id=query_output_ids[row.raw_id],
            source=source,
            source_family=source_family,
            group_method='qrel_candidates',
            seed=args.seed,
        )
        for row in queries
    ]
    candidate_rows, candidate_stats = build_candidate_rows(
        source=source,
        source_family=source_family,
        queries=queries,
        documents=selected_docs,
        qrels=qrels,
        doc_output_ids=doc_output_ids,
        query_output_ids=query_output_ids,
        args=args,
    )
    stats = {
        'source': source,
        'source_family': source_family,
        'raw_documents': len(docs),
        'raw_queries_with_qrels': len([query for query in queries if query.raw_id in qrels]),
        'documents': len(output_docs),
        'queries': len(output_queries),
        **candidate_stats,
    }
    return output_docs, output_queries, candidate_rows, stats


def read_representation_dataset(
    *,
    path: Path,
    source: str,
    source_family: str,
    max_docs: int,
    max_queries: int,
    group_method: str,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    docs = load_text_records(path / 'documents.jsonl', min_chars=args.min_text_chars)
    queries = load_query_records(path / 'queries.jsonl', min_chars=1)
    docs = stable_sample(
        docs,
        limit=max_docs,
        seed=args.seed,
        key=f'{source}:docs',
    )
    queries = (
        []
        if max_queries <= 0
        else stable_sample(
            queries,
            limit=max_queries,
            seed=args.seed,
            key=f'{source}:queries',
        )
    )
    output_docs = [
        make_output_doc(
            record=row,
            output_id=f'{source}:d:{index:08d}',
            source=source,
            source_family=source_family,
            kind='document',
            group_method=group_method,
            seed=args.seed,
        )
        for index, row in enumerate(sorted(docs, key=lambda item: item.raw_id))
    ]
    output_queries = [
        make_output_query(
            record=row,
            output_id=f'{source}:q:{index:08d}',
            source=source,
            source_family=source_family,
            group_method=group_method,
            seed=args.seed,
        )
        for index, row in enumerate(sorted(queries, key=lambda item: item.raw_id))
    ]
    return output_docs, output_queries, {
        'source': source,
        'source_family': source_family,
        'documents': len(output_docs),
        'queries': len(output_queries),
        'candidate_queries': 0,
        'skipped_queries': 0,
        'quality_claim_allowed': False,
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    ensure_dir(args.output_dir)
    documents: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []

    for dataset in args.beir_datasets:
        docs, qs, cands, stats = read_supervised_dataset(
            root=args.beir_root,
            dataset=dataset,
            source_prefix='beir15',
            source_family='beir15_current_eval_surface',
            max_docs=args.max_docs_per_beir_dataset,
            max_queries=args.max_queries_per_beir_dataset,
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        candidates.extend(cands)
        source_stats.append(stats)

    for dataset in args.m39_datasets:
        docs, qs, cands, stats = read_supervised_dataset(
            root=args.m39_root,
            dataset=dataset,
            source_prefix='m39',
            source_family='broad_generated_query_surface',
            max_docs=args.max_docs_per_m39_dataset,
            max_queries=args.max_queries_per_m39_dataset,
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        candidates.extend(cands)
        source_stats.append(stats)

    if args.m52_root.exists():
        docs, qs, stats = read_representation_dataset(
            path=args.m52_root,
            source='m52:balanced-stage-a',
            source_family='neutral_representation_mix',
            max_docs=args.max_m52_docs,
            max_queries=args.max_m52_queries,
            group_method='synthetic_neutral',
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        source_stats.append(stats)

    for source in args.real_sources:
        source_path = args.real_root / source
        if not source_path.exists():
            source_stats.append(
                {
                    'source': f'real:{source}',
                    'source_family': 'commons_proxy_representation',
                    'documents': 0,
                    'queries': 0,
                    'candidate_queries': 0,
                    'skipped_queries': 0,
                    'quality_claim_allowed': False,
                    'skipped_reason': 'missing_real_source_path',
                    'path': str(source_path),
                }
            )
            continue
        docs, qs, stats = read_representation_dataset(
            path=source_path,
            source=f'real:{source}',
            source_family='commons_proxy_representation',
            max_docs=args.max_real_docs_per_source,
            max_queries=0,
            group_method='document_chunks',
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        source_stats.append(stats)

    if args.include_policy_probe:
        docs, qs, stats = read_representation_dataset(
            path=args.real_root / 'policy_ca_chunks',
            source='probe:policy_ca_chunks',
            source_family='heldout_policy_probe',
            max_docs=args.max_policy_docs,
            max_queries=0,
            group_method='document_chunks',
            args=args,
        )
        documents.extend(docs)
        queries.extend(qs)
        source_stats.append(stats)

    documents.sort(key=lambda row: row['id'])
    queries.sort(key=lambda row: row['id'])
    candidates.sort(key=lambda row: row['id'])
    write_jsonl(args.output_dir / 'documents.jsonl', documents)
    write_jsonl(args.output_dir / 'queries.jsonl', queries)
    write_jsonl(args.output_dir / 'candidate_rows.jsonl', candidates)
    manifest = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'm80_a0_neutral_candidate_corpus_smoke',
        'output_dir': str(args.output_dir),
        'documents': len(documents),
        'queries': len(queries),
        'candidate_rows': len(candidates),
        'splits': {
            split: sum(1 for row in documents if row['split'] == split)
            for split in ['train', 'validation', 'holdout']
        },
        'source_stats': source_stats,
        'quality_claim_policy': {
            'candidate_rows': 'training/evaluation harness only',
            'beir_m39_qrels': 'supervised candidate-set rows',
            'real_corpus': 'representation and efficiency only',
            'policy_probe': 'held-out probe only when explicitly enabled',
        },
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.output_dir / 'manifest.json', manifest)
    render_summary(manifest, args.output_dir / 'summary.md')
    return manifest


def render_summary(manifest: dict[str, Any], path: Path) -> None:
    lines = [
        '# M80 Neutral Stage-A Corpus',
        '',
        f"- `created_at`: `{manifest['created_at']}`",
        f"- `documents`: `{manifest['documents']:,}`",
        f"- `queries`: `{manifest['queries']:,}`",
        f"- `candidate_rows`: `{manifest['candidate_rows']:,}`",
        '',
        '| Source | Family | Docs | Queries | Candidate rows | Skipped |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in manifest['source_stats']:
        lines.append(
            f"| `{row['source']}` | `{row['source_family']}` | "
            f"{row['documents']:,} | {row['queries']:,} | "
            f"{row['candidate_queries']:,} | {row['skipped_queries']:,} |"
        )
    lines.extend(
        [
            '',
            'This is an M80-A0 smoke artifact. It is meant to feed the next',
            'candidate-set Stage-A trainer. Real arXiv/PubMed and optional',
            'policy rows are representation probes only; they do not carry',
            'product-quality relevance claims.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    manifest = build(args)
    print(f"wrote M80 neutral corpus -> {manifest['output_dir']}")
    print(
        'rows: '
        f"documents={manifest['documents']} "
        f"queries={manifest['queries']} "
        f"candidate_rows={manifest['candidate_rows']}"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
