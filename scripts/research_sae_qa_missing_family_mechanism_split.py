#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

from research_sae_m130_build_pplx_candidate_rows import build_row


METHODS = (
    'bm25',
    'dense',
    'sae',
    'bm25_sae_score_fusion',
    'bm25_dense_score_fusion',
    'bm25_sae_rrf',
    'bm25_dense_rrf',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build query-disjoint mechanism-smoke roots from BEIR test qrels.',
    )
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', required=True)
    parser.add_argument('--train-frac', type=float, default=0.60)
    parser.add_argument('--dev-frac', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42625)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--teacher-dense-weight', type=float, default=0.0)
    parser.add_argument('--teacher-fusion-rank-weight', type=float, default=0.0)
    parser.add_argument('--teacher-bm25-rank-weight', type=float, default=0.0)
    parser.add_argument('--teacher-bm25-sae-rank-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-rank-weight', type=float, default=0.25)
    parser.add_argument('--keep-hard-negative-order', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def symlink_force(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def materialized_doc_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for row in read_jsonl(path):
        ids.add(str(row['id']))
    return ids


def split_query_ids(
    query_ids: Sequence[str],
    *,
    train_frac: float,
    dev_frac: float,
    seed: int,
) -> dict[str, set[str]]:
    values = sorted(query_ids)
    rng = random.Random(seed)
    rng.shuffle(values)
    total = len(values)
    if total < 3:
        raise ValueError(f'need at least 3 queries to split, got {total}')
    train_n = max(1, int(total * train_frac))
    dev_n = max(1, int(total * dev_frac))
    if train_n + dev_n >= total:
        dev_n = max(1, total - train_n - 1)
    test_n = total - train_n - dev_n
    if test_n <= 0:
        train_n = max(1, total - dev_n - 1)
    return {
        'train': set(values[:train_n]),
        'dev': set(values[train_n: train_n + dev_n]),
        'test': set(values[train_n + dev_n:]),
    }


def filter_qrels(
    qrels: dict[str, dict[str, float]],
    *,
    query_ids: set[str],
    doc_ids: set[str],
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for query_id in sorted(query_ids):
        values = {
            str(doc_id): float(score)
            for doc_id, score in (qrels.get(query_id) or {}).items()
            if float(score) > 0.0 and str(doc_id) in doc_ids
        }
        if values:
            output[query_id] = values
    return output


def ranking_doc_ids(row: dict[str, Any], method: str) -> list[str]:
    return [str(doc_id) for doc_id, _score in row.get(method, [])]


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
) -> dict[str, float]:
    rel_count = max(1, len(relevant))
    metrics: dict[str, float] = {}
    for k in (10, 20, 100):
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    dcg = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def average(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in keys
    }


def baseline_metrics(
    rankings: Sequence[dict[str, Any]],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in METHODS:
        rows = []
        for row in rankings:
            query_id = str(row['query_id'])
            relevant = set(qrels.get(query_id) or {})
            if not relevant:
                continue
            rows.append(ranking_metrics(ranking_doc_ids(row, method), relevant))
        if rows:
            output[method] = average(rows)
    return output


def load_rows_by_query(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row['query_id']): row for row in read_jsonl(path)}


def compact_embeddings(
    *,
    source_paths: Sequence[Path],
    wanted_ids: set[str],
    output_path: Path,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    remaining = set(wanted_ids)
    count = 0
    with output_path.open('w', encoding='utf-8') as out:
        for path in source_paths:
            if not remaining:
                break
            for row in read_jsonl(path):
                row_id = str(row['id'])
                if row_id not in remaining:
                    continue
                out.write(json.dumps(row, sort_keys=True) + '\n')
                remaining.remove(row_id)
                count += 1
                if not remaining:
                    break
    if remaining:
        sample = sorted(remaining)[:5]
        raise ValueError(
            f'missing {len(remaining)} embeddings for {output_path}; sample={sample}',
        )
    return count


def build_candidate_rows(
    *,
    rankings: Sequence[dict[str, Any]],
    split: str,
    source_family_prefix: str,
    doc_ids_by_dataset: dict[str, set[str]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rng = random.Random(args.seed + {'train': 1, 'dev': 2, 'test': 3}[split])
    rows: list[dict[str, Any]] = []
    for row in rankings:
        dataset = str(row.get('_dataset'))
        doc_ids = doc_ids_by_dataset[dataset]
        row_copy = dict(row)
        row_copy['relevant'] = [
            str(doc_id)
            for doc_id in row.get('relevant') or []
            if str(doc_id) in doc_ids
        ]
        if not row_copy['relevant']:
            continue
        candidate = build_row(
            row=row_copy,
            candidate_k=args.candidate_k,
            source_top_k=args.source_top_k,
            rng=rng,
            split=split,
            source_family=f'{source_family_prefix}:{dataset}',
            teacher_dense_weight=args.teacher_dense_weight,
            teacher_fusion_rank_weight=args.teacher_fusion_rank_weight,
            teacher_bm25_rank_weight=args.teacher_bm25_rank_weight,
            teacher_bm25_sae_rank_weight=args.teacher_bm25_sae_rank_weight,
            teacher_sae_rank_weight=args.teacher_sae_rank_weight,
            keep_hard_negative_order=args.keep_hard_negative_order,
            row_weight_default=1.0,
            row_weight_bm25_sae_hit=1.0,
            row_weight_dense_miss=1.5,
            row_weight_score_low=1.2,
            row_weight_not_retrieved=2.0,
        )
        if candidate is not None:
            rows.append(candidate)
    return rows


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    source_roots = {
        dataset: args.source_root / dataset
        for dataset in args.datasets
    }
    rankings_paths = {
        dataset: root / 'eval_simple_c6' / 'm110_full_corpus_rankings.jsonl'
        for dataset, root in source_roots.items()
    }
    for dataset, root in source_roots.items():
        for path in (
            root / 'documents.jsonl',
            root / 'queries.jsonl',
            root / 'quality_qrels.json',
            rankings_paths[dataset],
        ):
            if not path.exists():
                raise FileNotFoundError(f'{dataset}: {path}')

    doc_ids_by_dataset = {
        dataset: materialized_doc_ids(root / 'documents.jsonl')
        for dataset, root in source_roots.items()
    }
    split_rankings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_qrels: dict[str, dict[str, dict[str, float]]] = {
        'train': {},
        'dev': {},
        'test': {},
    }
    split_queries: dict[str, set[str]] = {
        'train': set(),
        'dev': set(),
        'test': set(),
    }
    summary: dict[str, Any] = {
        'datasets': list(args.datasets),
        'source_root': str(args.source_root),
        'output_root': str(args.output_root),
        'seed': args.seed,
        'split': {},
        'warning': (
            'Mechanism smoke only: official BEIR test qrels are split into '
            'train/dev/test internally. Do not report this as official BEIR '
            'test generalization.'
        ),
    }

    baseline: dict[str, Any] = {}
    for dataset in args.datasets:
        root = source_roots[dataset]
        qrels = json.loads((root / 'quality_qrels.json').read_text(encoding='utf-8'))
        rankings_by_query = load_rows_by_query(rankings_paths[dataset])
        common = sorted(set(qrels) & set(rankings_by_query))
        splits = split_query_ids(
            common,
            train_frac=args.train_frac,
            dev_frac=args.dev_frac,
            seed=args.seed + sum(ord(ch) for ch in dataset),
        )
        summary['split'][dataset] = {
            name: len(values)
            for name, values in splits.items()
        }

        for split_name, query_ids in splits.items():
            filtered_qrels = filter_qrels(
                qrels,
                query_ids=query_ids,
                doc_ids=doc_ids_by_dataset[dataset],
            )
            split_qrels[split_name].update(filtered_qrels)
            split_queries[split_name].update(filtered_qrels)
            rows = []
            for query_id in sorted(filtered_qrels):
                row = dict(rankings_by_query[query_id])
                row['_dataset'] = dataset
                rows.append(row)
            split_rankings[split_name].extend(rows)

            dataset_split_root = (
                args.output_root / 'full_corpus_splits' / dataset / split_name
            )
            symlink_force(root / 'documents.jsonl', dataset_split_root / 'documents.jsonl')
            query_rows = [
                row for row in read_jsonl(root / 'queries.jsonl')
                if str(row['id']) in filtered_qrels
            ]
            write_jsonl(dataset_split_root / 'queries.jsonl', query_rows)
            write_json(dataset_split_root / 'quality_qrels.json', filtered_qrels)
            write_jsonl(dataset_split_root / 'baseline_rankings.jsonl', rows)
            baseline.setdefault(dataset, {})[split_name] = baseline_metrics(
                rows,
                filtered_qrels,
            )

    source_family_prefix = 'qa_missing_family_mechanism_testqrels_split'
    candidate_rows: dict[str, list[dict[str, Any]]] = {}
    for split_name in ('train', 'dev'):
        rows = build_candidate_rows(
            rankings=split_rankings[split_name],
            split=split_name,
            source_family_prefix=source_family_prefix,
            doc_ids_by_dataset=doc_ids_by_dataset,
            args=args,
        )
        candidate_rows[split_name] = rows
        candidate_root = args.output_root / 'candidate_roots' / split_name
        write_jsonl(candidate_root / 'candidate_rows.jsonl', rows)
        write_json(candidate_root / 'quality_qrels.json', split_qrels[split_name])

        query_sources = [
            source_roots[dataset] / 'queries.jsonl'
            for dataset in args.datasets
        ]
        doc_sources = [
            source_roots[dataset] / 'documents.jsonl'
            for dataset in args.datasets
        ]
        compact_embeddings(
            source_paths=query_sources,
            wanted_ids=set(split_qrels[split_name]),
            output_path=candidate_root / 'queries.jsonl',
        )
        wanted_doc_ids = {
            str(doc_id)
            for row in rows
            for doc_id in row.get('candidate_doc_ids', [])
        }
        compact_embeddings(
            source_paths=doc_sources,
            wanted_ids=wanted_doc_ids,
            output_path=candidate_root / 'documents.jsonl',
        )
        write_json(
            candidate_root / 'candidate_rows_summary.json',
            {
                'candidate_rows': len(rows),
                'candidate_k': args.candidate_k,
                'split': split_name,
                'queries': len(split_qrels[split_name]),
                'source_family_prefix': source_family_prefix,
            },
        )

    baseline['all'] = {
        split_name: baseline_metrics(
            split_rankings[split_name],
            split_qrels[split_name],
        )
        for split_name in ('train', 'dev', 'test')
    }
    write_json(args.output_root / 'baseline_split_metrics.json', baseline)

    summary['candidate_roots'] = {
        split_name: {
            'candidate_rows': len(rows),
            'path': str(args.output_root / 'candidate_roots' / split_name),
            'queries': len(split_qrels[split_name]),
        }
        for split_name, rows in candidate_rows.items()
    }
    summary['full_corpus_splits'] = {
        split_name: {
            'queries': len(split_qrels[split_name]),
            'rankings': len(split_rankings[split_name]),
        }
        for split_name in ('train', 'dev', 'test')
    }
    write_json(args.output_root / 'mechanism_split_summary.json', summary)
    (args.output_root / 'MECHANISM_SMOKE_DO_NOT_DELETE.md').write_text(
        '# Mechanism Smoke Data\n\n'
        'This directory contains BEIR test-qrels internal train/dev/test splits '
        'for a mechanism smoke only. It is training/evaluation evidence for an '
        'intentional leakage probe and must not be deleted while the Qa '
        'missing-family analysis is active. Do not cite it as official BEIR '
        'test generalization.\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
