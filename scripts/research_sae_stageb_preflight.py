#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Fail-fast checks for BM25+SAE Stage-B data roots. This catches '
            'dimension mismatches, test-split leakage, missing BM25 caches, '
            'and malformed candidate rows before expensive training starts.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--materialized-root', type=Path, required=True)
    parser.add_argument('--beir-root', type=Path, required=True)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--candidate-k', type=int, default=192)
    parser.add_argument('--regular-train-specs', default='')
    parser.add_argument('--regular-eval-specs', default='')
    parser.add_argument('--stream-train-specs', default='')
    parser.add_argument('--stream-eval-specs', default='')
    parser.add_argument('--candidate-root', action='append', type=Path, default=[])
    parser.add_argument(
        '--require-bm25-scores',
        action='store_true',
        help=(
            'Fail candidate-root validation when every candidate BM25 score is '
            'zero. B8 uses this to prevent dense-only streaming rows from '
            'silently entering BM25-aware Stage-B training.'
        ),
    )
    parser.add_argument(
        '--require-sae-source',
        action='store_true',
        help=(
            'Fail candidate-root validation when rows do not include nonzero '
            'SAE source scores and BM25+SAE source ranks. M160 continuation '
            'uses this to prevent BM25+dense-only rows from silently entering '
            'SAE admission/ranking training.'
        ),
    )
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--embedding-sample-rows', type=int, default=8)
    parser.add_argument('--candidate-sample-rows', type=int, default=128)
    parser.add_argument(
        '--allow-train-test',
        action='store_true',
        help='Allow qrels/test.tsv in train specs. Disabled by default.',
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_spec_list(value: str) -> list[tuple[str, list[str], int, int]]:
    if not value:
        return []
    output: list[tuple[str, list[str], int, int]] = []
    for raw_item in value.split(','):
        item = raw_item.strip()
        if not item:
            continue
        parts = item.split(':')
        if len(parts) not in {3, 4}:
            raise ValueError(f'invalid spec item: {item}')
        dataset, split_text, max_queries_text = parts[:3]
        query_pool_text = parts[3] if len(parts) == 4 else '0'
        splits = [split for split in split_text.split('+') if split]
        if not dataset or not splits:
            raise ValueError(f'invalid spec item: {item}')
        output.append(
            (
                dataset,
                splits,
                int(max_queries_text),
                int(query_pool_text),
            ),
        )
    return output


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def sample_embedding_dims(path: Path, *, sample_rows: int) -> Counter[int]:
    dims: Counter[int] = Counter()
    for index, row in enumerate(read_jsonl(path)):
        if index >= sample_rows:
            break
        embedding = row.get('embedding')
        if not isinstance(embedding, list):
            dims[-1] += 1
            continue
        dims[len(embedding)] += 1
    return dims


def infer_checkpoint_dims(checkpoint: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('model') or payload.get('state_dict') or payload
    if not isinstance(state, dict):
        raise ValueError(f'checkpoint has no model state dict: {checkpoint}')

    exact_keys = (
        'query_sae.encoder.weight',
        'doc_sae.encoder.weight',
        'query_sae.encoder.0.weight',
        'doc_sae.encoder.0.weight',
    )
    selected_key = None
    selected_shape: tuple[int, int] | None = None
    for key in exact_keys:
        value = state.get(key)
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            selected_key = key
            selected_shape = (int(value.shape[0]), int(value.shape[1]))
            break
    if selected_shape is None:
        for key, value in state.items():
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                continue
            if 'query_sae' not in key and 'doc_sae' not in key:
                continue
            if 'encoder' not in key or not key.endswith('weight'):
                continue
            selected_key = str(key)
            selected_shape = (int(value.shape[0]), int(value.shape[1]))
            break
    if selected_shape is None:
        raise ValueError(f'could not infer SAE input shape from {checkpoint}')

    config = payload.get('config') if isinstance(payload, dict) else None
    return {
        'checkpoint': str(checkpoint),
        'config': config if isinstance(config, dict) else {},
        'd_model': selected_shape[1],
        'encoder_key': selected_key,
        'n_features': selected_shape[0],
    }


def validate_dataset_specs(
    *,
    beir_root: Path,
    materialized_root: Path,
    specs: Sequence[tuple[str, list[str], int, int]],
    role: str,
    require_bm25_cache: bool,
    allow_train_test: bool,
    expected_dim: int,
    sample_rows: int,
    errors: list[str],
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for dataset, splits, max_queries, query_pool_size in specs:
        dataset_root = materialized_root / dataset
        docs_path = dataset_root / 'documents.jsonl'
        queries_path = dataset_root / 'queries.jsonl'
        cache_path = dataset_root / 'bm25_index_cache.pkl'
        report = {
            'dataset': dataset,
            'max_queries': max_queries,
            'query_pool_size': query_pool_size,
            'qrel_splits': list(splits),
            'require_bm25_cache': require_bm25_cache,
            'role': role,
        }
        if not docs_path.exists():
            fail(errors, f'missing documents.jsonl: {docs_path}')
        else:
            doc_dims = sample_embedding_dims(docs_path, sample_rows=sample_rows)
            report['document_embedding_dims'] = dict(doc_dims)
            if doc_dims and set(doc_dims) != {expected_dim}:
                fail(errors, f'{dataset} document dim mismatch: {dict(doc_dims)}')
        if not queries_path.exists():
            fail(errors, f'missing queries.jsonl: {queries_path}')
        else:
            query_dims = sample_embedding_dims(
                queries_path,
                sample_rows=sample_rows,
            )
            report['query_embedding_dims'] = dict(query_dims)
            if query_dims and set(query_dims) != {expected_dim}:
                fail(errors, f'{dataset} query dim mismatch: {dict(query_dims)}')
        if require_bm25_cache and not cache_path.exists():
            fail(errors, f'missing required BM25 cache: {cache_path}')
        report['bm25_cache_exists'] = cache_path.exists()

        for split in splits:
            if role == 'train' and split == 'test' and not allow_train_test:
                fail(errors, f'train spec uses test qrels: {dataset}:{split}')
            qrels_path = beir_root / dataset / 'qrels' / f'{split}.tsv'
            if not qrels_path.exists():
                fail(errors, f'missing qrels split: {qrels_path}')
            else:
                report.setdefault('qrels_paths', []).append(str(qrels_path))
        reports.append(report)
    return reports


def load_embeddings_for_ids(
    path: Path,
    ids: set[str],
    *,
    expected_dim: int,
    errors: list[str],
) -> int:
    if not path.exists():
        fail(errors, f'missing embedding file: {path}')
        return 0
    seen: set[str] = set()
    found = 0
    for row in read_jsonl(path):
        row_id = str(row.get('id'))
        if row_id not in ids:
            continue
        seen.add(row_id)
        embedding = row.get('embedding')
        if not isinstance(embedding, list):
            fail(errors, f'missing embedding for {row_id} in {path}')
        elif len(embedding) != expected_dim:
            fail(
                errors,
                f'embedding dim mismatch for {row_id} in {path}: '
                f'{len(embedding)}',
            )
        found += 1
        if found >= len(ids):
            break
    missing = ids - seen
    if missing:
        fail(errors, f'missing sampled ids in {path}: {sorted(missing)[:5]}')
    return found


def validate_candidate_root(
    *,
    root: Path,
    expected_dim: int,
    candidate_k: int,
    sample_rows: int,
    require_bm25_scores: bool,
    require_sae_source: bool,
    errors: list[str],
) -> dict[str, Any]:
    rows_path = root / 'candidate_rows.jsonl'
    report: dict[str, Any] = {
        'candidate_root': str(root),
        'exists': root.exists(),
    }
    if not rows_path.exists():
        fail(errors, f'missing candidate rows: {rows_path}')
        return report

    wanted_queries: set[str] = set()
    wanted_docs: set[str] = set()
    categories: Counter[str] = Counter()
    families: Counter[str] = Counter()
    family_samples: Counter[str] = Counter()
    per_family_limit = max(1, min(8, sample_rows // 8))
    sampled = 0
    total = 0
    labels = 0
    bm25_nonzero = 0
    dense_nonzero = 0
    sae_nonzero = 0
    bm25_sae_ranked = 0
    for row in read_jsonl(rows_path):
        total += 1
        labels += sum(1 for value in row.get('labels', ()) if float(value) > 0)
        query_id = str(row.get('query_id'))
        docs = [str(doc_id) for doc_id in row.get('candidate_doc_ids', ())]
        dense = row.get('dense_scores') or []
        bm25 = row.get('bm25_scores') or []
        sae = row.get('sae_source_scores') or []
        bm25_sae_ranks = row.get('bm25_sae_ranks') or []
        row_labels = row.get('labels') or []
        category = str(row.get('row_category') or 'unknown')
        family = str(row.get('source_family') or 'unknown')
        categories[category] += 1
        families[family] += 1
        if len(docs) < candidate_k:
            fail(errors, f'{root} short candidate row: {query_id}')
        if len(dense) < candidate_k or len(bm25) < candidate_k:
            fail(errors, f'{root} score length mismatch: {query_id}')
        if require_sae_source and len(sae) < candidate_k:
            fail(errors, f'{root} SAE score length mismatch: {query_id}')
        if require_sae_source and len(bm25_sae_ranks) < candidate_k:
            fail(errors, f'{root} BM25+SAE rank length mismatch: {query_id}')
        bm25_nonzero += sum(
            1 for value in bm25[:candidate_k] if abs(float(value)) > 0.0
        )
        dense_nonzero += sum(
            1 for value in dense[:candidate_k] if abs(float(value)) > 0.0
        )
        sae_nonzero += sum(
            1 for value in sae[:candidate_k] if abs(float(value)) > 0.0
        )
        bm25_sae_ranked += sum(
            1 for value in bm25_sae_ranks[:candidate_k] if int(value) > 0
        )
        if len(row_labels) < candidate_k:
            fail(errors, f'{root} label length mismatch: {query_id}')
        if not any(float(value) > 0.0 for value in row_labels[:candidate_k]):
            fail(errors, f'{root} sampled row has no positive: {query_id}')
        should_sample = (
            sampled < sample_rows
            or family_samples[family] < per_family_limit
        )
        if should_sample:
            sampled += 1
            family_samples[family] += 1
            wanted_queries.add(query_id)
            wanted_docs.update(docs[:candidate_k])

    report.update(
        {
            'label_count': labels,
            'bm25_nonzero_scores': bm25_nonzero,
            'bm25_sae_ranked_candidates': bm25_sae_ranked,
            'dense_nonzero_scores': dense_nonzero,
            'sae_nonzero_scores': sae_nonzero,
            'sampled_rows': sampled,
            'sampled_row_categories': dict(categories.most_common(20)),
            'sampled_source_families': dict(families.most_common(20)),
            'total_rows': total,
        },
    )
    if total == 0:
        fail(errors, f'candidate root has no rows: {root}')
        return report
    if require_bm25_scores and bm25_nonzero == 0:
        fail(errors, f'candidate root has no nonzero BM25 scores: {root}')
    if require_sae_source and sae_nonzero == 0:
        fail(errors, f'candidate root has no nonzero SAE source scores: {root}')
    if require_sae_source and bm25_sae_ranked == 0:
        fail(errors, f'candidate root has no BM25+SAE source ranks: {root}')
    if wanted_queries:
        load_embeddings_for_ids(
            root / 'queries.jsonl',
            wanted_queries,
            expected_dim=expected_dim,
            errors=errors,
        )
    if wanted_docs:
        load_embeddings_for_ids(
            root / 'documents.jsonl',
            wanted_docs,
            expected_dim=expected_dim,
            errors=errors,
        )
    return report


def main() -> int:
    args = parse_args()
    errors: list[str] = []
    checkpoint_info = infer_checkpoint_dims(args.checkpoint)
    if checkpoint_info['d_model'] != args.expected_dim:
        fail(
            errors,
            'checkpoint d_model mismatch: '
            f'{checkpoint_info["d_model"]} != {args.expected_dim}',
        )
    if checkpoint_info['n_features'] != args.expected_features:
        fail(
            errors,
            'checkpoint n_features mismatch: '
            f'{checkpoint_info["n_features"]} != {args.expected_features}',
        )

    regular_train = parse_spec_list(args.regular_train_specs)
    regular_eval = parse_spec_list(args.regular_eval_specs)
    stream_train = parse_spec_list(args.stream_train_specs)
    stream_eval = parse_spec_list(args.stream_eval_specs)
    specs_report = []
    specs_report.extend(
        validate_dataset_specs(
            beir_root=args.beir_root,
            materialized_root=args.materialized_root,
            specs=regular_train,
            role='train',
            require_bm25_cache=True,
            allow_train_test=args.allow_train_test,
            expected_dim=args.expected_dim,
            sample_rows=args.embedding_sample_rows,
            errors=errors,
        ),
    )
    specs_report.extend(
        validate_dataset_specs(
            beir_root=args.beir_root,
            materialized_root=args.materialized_root,
            specs=regular_eval,
            role='validation',
            require_bm25_cache=True,
            allow_train_test=True,
            expected_dim=args.expected_dim,
            sample_rows=args.embedding_sample_rows,
            errors=errors,
        ),
    )
    specs_report.extend(
        validate_dataset_specs(
            beir_root=args.beir_root,
            materialized_root=args.materialized_root,
            specs=stream_train,
            role='train',
            require_bm25_cache=False,
            allow_train_test=args.allow_train_test,
            expected_dim=args.expected_dim,
            sample_rows=args.embedding_sample_rows,
            errors=errors,
        ),
    )
    specs_report.extend(
        validate_dataset_specs(
            beir_root=args.beir_root,
            materialized_root=args.materialized_root,
            specs=stream_eval,
            role='validation',
            require_bm25_cache=False,
            allow_train_test=True,
            expected_dim=args.expected_dim,
            sample_rows=args.embedding_sample_rows,
            errors=errors,
        ),
    )

    candidate_reports = [
        validate_candidate_root(
            root=root,
            expected_dim=args.expected_dim,
            candidate_k=args.candidate_k,
            sample_rows=args.candidate_sample_rows,
            require_bm25_scores=args.require_bm25_scores,
            require_sae_source=args.require_sae_source,
            errors=errors,
        )
        for root in args.candidate_root
    ]
    report = {
        'candidate_k': args.candidate_k,
        'candidate_roots': candidate_reports,
        'checkpoint': checkpoint_info,
        'errors': errors,
        'expected_dim': args.expected_dim,
        'expected_features': args.expected_features,
        'ok': not errors,
        'specs': specs_report,
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    print(payload)
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
