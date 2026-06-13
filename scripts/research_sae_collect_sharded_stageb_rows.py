#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Iterable


HARD_CATEGORY_PRIORITY = {
    'dense_only_representation_gap': 0,
    'bm25_dense_hit_sae_gap': 1,
    'sae_positive_lost_by_fusion': 2,
    'bm25_positive_lost_by_fusion': 3,
    'bm25_sae_rank_regression': 4,
    'high_bm25_false_positive': 5,
    'not_retrieved_by_controls': 6,
    'bm25_sae_hit': 7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Collect query-sharded Stage-B candidate rows with strict coverage '
            'checks. Missing shards, duplicate query ids, missing embeddings, '
            'or zero BM25/SAE surfaces are fatal.'
        ),
    )
    parser.add_argument('--shard-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--source-prefix', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1609)
    parser.add_argument('--require-bm25-scores', action='store_true')
    parser.add_argument('--require-sae-source', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_query_ids(path: Path) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            query_id = line.strip()
            if not query_id:
                continue
            if query_id in seen:
                raise ValueError(f'duplicate query id in {path}: {query_id}')
            seen.add(query_id)
            output.append(query_id)
    return output


def validate_row(
    row: dict[str, Any],
    *,
    candidate_k: int,
    require_bm25_scores: bool,
    require_sae_source: bool,
) -> None:
    query_id = str(row.get('query_id'))
    docs = row.get('candidate_doc_ids') or []
    labels = row.get('labels') or []
    dense = row.get('dense_scores') or []
    bm25 = row.get('bm25_scores') or []
    sae = row.get('sae_source_scores') or []
    bm25_sae_ranks = row.get('bm25_sae_ranks') or []
    if len(docs) < candidate_k:
        raise ValueError(f'short candidate docs for {query_id}')
    if len(labels) < candidate_k:
        raise ValueError(f'short labels for {query_id}')
    if len(dense) < candidate_k:
        raise ValueError(f'short dense scores for {query_id}')
    if len(bm25) < candidate_k:
        raise ValueError(f'short BM25 scores for {query_id}')
    if require_sae_source and len(sae) < candidate_k:
        raise ValueError(f'short SAE scores for {query_id}')
    if require_sae_source and len(bm25_sae_ranks) < candidate_k:
        raise ValueError(f'short BM25+SAE ranks for {query_id}')
    if not any(float(value) > 0.0 for value in labels[:candidate_k]):
        raise ValueError(f'candidate row has no positive: {query_id}')
    if require_bm25_scores and not any(
        abs(float(value)) > 0.0 for value in bm25[:candidate_k]
    ):
        raise ValueError(f'candidate row has all-zero BM25 scores: {query_id}')
    if require_sae_source and not any(
        abs(float(value)) > 0.0 for value in sae[:candidate_k]
    ):
        raise ValueError(f'candidate row has all-zero SAE scores: {query_id}')
    if require_sae_source and not any(
        int(value) > 0 for value in bm25_sae_ranks[:candidate_k]
    ):
        raise ValueError(f'candidate row has no BM25+SAE ranks: {query_id}')


def keep_hard_rows(
    rows: list[dict[str, Any]],
    *,
    max_rows: int,
    seed: int,
) -> list[dict[str, Any]]:
    if max_rows <= 0 or len(rows) <= max_rows:
        return rows
    rng = random.Random(seed)
    indexed = [(rng.random(), row) for row in rows]
    indexed.sort(
        key=lambda item: (
            HARD_CATEGORY_PRIORITY.get(str(item[1].get('row_category')), 99),
            item[0],
        ),
    )
    return [row for _tie_breaker, row in indexed[:max_rows]]


def load_required_jsonl_rows(
    *,
    shard_roots: list[Path],
    name: str,
    wanted_ids: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for shard_root in shard_roots:
        path = shard_root / name
        if not path.exists():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            row_id = str(row.get('id'))
            if row_id not in wanted_ids or row_id in seen:
                continue
            rows.append(row)
            seen.add(row_id)
            if len(seen) >= len(wanted_ids):
                break
    return rows, wanted_ids - seen


def merge_qrels(
    *,
    shard_roots: list[Path],
    wanted_queries: set[str],
    wanted_docs: set[str],
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for shard_root in shard_roots:
        path = shard_root / 'quality_qrels.json'
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        for query_id, values in payload.items():
            query_id = str(query_id)
            if query_id not in wanted_queries:
                continue
            target = output.setdefault(query_id, {})
            for doc_id, score in values.items():
                doc_id = str(doc_id)
                if doc_id not in wanted_docs:
                    continue
                score_value = float(score)
                current = target.get(doc_id)
                if current is None or score_value > current:
                    target[doc_id] = score_value
    return output


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    shard_entries = manifest.get('shards') or []
    if not shard_entries:
        raise ValueError(f'manifest has no shards: {args.manifest}')

    expected_queries: set[str] = set()
    shard_roots: list[Path] = []
    rows: list[dict[str, Any]] = []
    query_owner: dict[str, Path] = {}
    row_categories: Counter[str] = Counter()
    source_families: Counter[str] = Counter()
    bm25_nonzero = 0
    dense_nonzero = 0
    sae_nonzero = 0
    bm25_sae_ranked = 0

    for entry in shard_entries:
        shard_path = Path(str(entry['path']))
        shard_name = shard_path.name
        shard_root = args.shard_root / shard_name
        query_ids_path = shard_root / 'query_ids.txt'
        selected = read_query_ids(query_ids_path)
        expected_queries.update(selected)
        rows_path = shard_root / 'candidate_rows.jsonl'
        if not rows_path.exists():
            raise FileNotFoundError(rows_path)
        shard_roots.append(shard_root)
        shard_rows = list(read_jsonl(rows_path))
        shard_query_ids = {str(row.get('query_id')) for row in shard_rows}
        selected_set = set(selected)
        missing = selected_set - shard_query_ids
        extra = shard_query_ids - selected_set
        if missing:
            sample = ', '.join(sorted(missing)[:5])
            raise ValueError(f'{shard_name} missing rows for queries: {sample}')
        if extra:
            sample = ', '.join(sorted(extra)[:5])
            raise ValueError(f'{shard_name} has unexpected queries: {sample}')
        for row in shard_rows:
            validate_row(
                row,
                candidate_k=args.candidate_k,
                require_bm25_scores=args.require_bm25_scores,
                require_sae_source=args.require_sae_source,
            )
            query_id = str(row.get('query_id'))
            previous = query_owner.get(query_id)
            if previous is not None:
                raise ValueError(
                    f'duplicate query row {query_id}: {previous} and '
                    f'{shard_root}',
                )
            query_owner[query_id] = shard_root
            row_categories[str(row.get('row_category') or 'unknown')] += 1
            source_families[str(row.get('source_family') or 'unknown')] += 1
            bm25_nonzero += sum(
                1 for value in row['bm25_scores'][:args.candidate_k]
                if abs(float(value)) > 0.0
            )
            dense_nonzero += sum(
                1 for value in row['dense_scores'][:args.candidate_k]
                if abs(float(value)) > 0.0
            )
            if args.require_sae_source:
                sae_nonzero += sum(
                    1 for value in row['sae_source_scores'][:args.candidate_k]
                    if abs(float(value)) > 0.0
                )
                bm25_sae_ranked += sum(
                    1 for value in row['bm25_sae_ranks'][:args.candidate_k]
                    if int(value) > 0
                )
            row['source_family'] = (
                f'{args.source_prefix}:{row.get("source_family")}'
            )
            rows.append(row)

    if set(query_owner) != expected_queries:
        missing = expected_queries - set(query_owner)
        sample = ', '.join(sorted(missing)[:5])
        raise ValueError(f'missing query rows after collection: {sample}')
    if args.require_bm25_scores and bm25_nonzero == 0:
        raise ValueError('merged rows have no nonzero BM25 scores')
    if dense_nonzero == 0:
        raise ValueError('merged rows have no nonzero dense scores')
    if args.require_sae_source and sae_nonzero == 0:
        raise ValueError('merged rows have no nonzero SAE source scores')
    if args.require_sae_source and bm25_sae_ranked == 0:
        raise ValueError('merged rows have no BM25+SAE ranked candidates')

    rows_before_hard_filter = len(rows)
    rows = keep_hard_rows(rows, max_rows=args.max_rows, seed=args.seed)
    kept_queries = {str(row['query_id']) for row in rows}
    kept_docs = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    if not kept_queries:
        raise ValueError('hard selection removed all rows')
    if not kept_docs:
        raise ValueError('merged rows contain no candidate docs')

    documents, missing_docs = load_required_jsonl_rows(
        shard_roots=shard_roots,
        name='documents.jsonl',
        wanted_ids=kept_docs,
    )
    if missing_docs:
        sample = ', '.join(sorted(missing_docs)[:5])
        raise ValueError(f'missing merged document embeddings: {sample}')
    queries, missing_queries = load_required_jsonl_rows(
        shard_roots=shard_roots,
        name='queries.jsonl',
        wanted_ids=kept_queries,
    )
    if missing_queries:
        sample = ', '.join(sorted(missing_queries)[:5])
        raise ValueError(f'missing merged query embeddings: {sample}')
    qrels = merge_qrels(
        shard_roots=shard_roots,
        wanted_queries=kept_queries,
        wanted_docs=kept_docs,
    )
    missing_qrels = [
        query_id
        for query_id in kept_queries
        if not qrels.get(query_id)
    ]
    if missing_qrels:
        sample = ', '.join(sorted(missing_qrels)[:5])
        raise ValueError(f'missing merged qrels: {sample}')

    args.output_root.mkdir(parents=True, exist_ok=True)
    written_rows = write_jsonl(args.output_root / 'candidate_rows.jsonl', rows)
    written_docs = write_jsonl(args.output_root / 'documents.jsonl', documents)
    written_queries = write_jsonl(args.output_root / 'queries.jsonl', queries)
    write_json(args.output_root / 'quality_qrels.json', qrels)
    summary = {
        'bm25_nonzero_scores': bm25_nonzero,
        'bm25_sae_ranked_candidates': bm25_sae_ranked,
        'candidate_k': args.candidate_k,
        'dense_nonzero_scores': dense_nonzero,
        'documents': written_docs,
        'expected_queries': len(expected_queries),
        'label_count': sum(
            sum(1 for value in row.get('labels', ()) if float(value) > 0.0)
            for row in rows
        ),
        'manifest': str(args.manifest),
        'max_rows': args.max_rows,
        'qrels': sum(len(values) for values in qrels.values()),
        'queries': written_queries,
        'row_category_counts': dict(
            sorted(Counter(str(row.get('row_category')) for row in rows).items()),
        ),
        'row_category_counts_before_hard_filter': dict(
            sorted(row_categories.items()),
        ),
        'rows': written_rows,
        'rows_before_hard_filter': rows_before_hard_filter,
        'sae_nonzero_scores': sae_nonzero,
        'shard_root': str(args.shard_root),
        'shards': len(shard_roots),
        'source_families_before_hard_filter': dict(source_families.most_common()),
        'source_prefix': args.source_prefix,
        'split': args.split,
        'writer': 'research_sae_collect_sharded_stageb_rows',
    }
    write_json(args.output_root / 'm130_candidate_rows_summary.json', summary)
    write_json(args.output_root / 'sharded_stageb_rows_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
