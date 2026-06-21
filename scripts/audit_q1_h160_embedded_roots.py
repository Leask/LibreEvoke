#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED = {
    'train': {'candidate_rows': 87219, 'documents': 97611, 'queries': 46366},
    'gate_dev': {'candidate_rows': 13081, 'documents': 273701, 'queries': 7303},
    'heldout': {'candidate_rows': 12531, 'documents': 16303, 'queries': 5769},
}

SPLIT_DIRS = {
    'train': 'q1_train_pplx_candidate_root_h160_clean',
    'gate_dev': 'q1_gate_dev_pplx_candidate_root_h160_clean',
    'heldout': 'q1_heldout_pplx_candidate_root_h160_clean',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit Q1 H160 clean embedded candidate roots.',
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/'
            'embedded_candidate_roots_h160_clean'
        ),
    )
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--embedding-dim', type=int, default=1024)
    parser.add_argument('--sample-rows', type=int, default=5)
    return parser.parse_args()


def count_jsonl(path: Path) -> int:
    with path.open('rb') as handle:
        return sum(1 for line in handle if line.strip())


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def audit_candidate_rows(path: Path, candidate_k: int) -> dict[str, Any]:
    rows = 0
    min_len = None
    max_len = None
    bad_len = 0
    no_positive = 0
    for row in read_jsonl(path):
        rows += 1
        doc_ids = row.get('candidate_doc_ids') or row.get('doc_ids') or []
        labels = row.get('labels') or []
        bm25_scores = row.get('bm25_scores') or []
        dense_scores = row.get('dense_scores') or []
        n = len(doc_ids)
        min_len = n if min_len is None else min(min_len, n)
        max_len = n if max_len is None else max(max_len, n)
        if (
            n != candidate_k
            or len(labels) != candidate_k
            or len(bm25_scores) != candidate_k
            or len(dense_scores) != candidate_k
        ):
            bad_len += 1
        if not labels or not any(float(v) > 0 for v in labels):
            no_positive += 1
    return {
        'rows': rows,
        'min_candidate_len': min_len,
        'max_candidate_len': max_len,
        'bad_length_rows': bad_len,
        'no_positive_rows': no_positive,
    }


def audit_embeddings(path: Path, expected_dim: int, sample_rows: int) -> dict[str, Any]:
    rows = count_jsonl(path)
    sampled = 0
    bad_dim = 0
    dims: list[int] = []
    for row in read_jsonl(path):
        embedding = row.get('embedding') or []
        dims.append(len(embedding))
        sampled += 1
        if len(embedding) != expected_dim:
            bad_dim += 1
        if sampled >= sample_rows:
            break
    return {
        'rows': rows,
        'sampled': sampled,
        'sample_embedding_dims': dims,
        'sample_bad_dim_rows': bad_dim,
    }


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {'root': str(args.root), 'splits': {}}
    failures: list[str] = []
    for split, dirname in SPLIT_DIRS.items():
        split_root = args.root / dirname
        if not split_root.is_dir():
            failures.append(f'{split}: missing directory {split_root}')
            continue
        expected = EXPECTED[split]
        candidate_path = split_root / 'candidate_rows.jsonl'
        documents_path = split_root / 'documents.jsonl'
        queries_path = split_root / 'queries.jsonl'
        split_missing = False
        for path in (candidate_path, documents_path, queries_path):
            if not path.is_file() or path.stat().st_size == 0:
                failures.append(f'{split}: missing or empty {path}')
                split_missing = True
        if split_missing:
            continue
        split_report = {
            'candidate_rows': audit_candidate_rows(candidate_path, args.candidate_k),
            'documents': audit_embeddings(
                documents_path,
                args.embedding_dim,
                args.sample_rows,
            ),
            'queries': audit_embeddings(
                queries_path,
                args.embedding_dim,
                args.sample_rows,
            ),
        }
        report['splits'][split] = split_report
        if split_report['candidate_rows']['rows'] != expected['candidate_rows']:
            failures.append(
                f'{split}: candidate_rows count '
                f"{split_report['candidate_rows']['rows']} != {expected['candidate_rows']}"
            )
        if split_report['documents']['rows'] != expected['documents']:
            failures.append(
                f'{split}: documents count '
                f"{split_report['documents']['rows']} != {expected['documents']}"
            )
        if split_report['queries']['rows'] != expected['queries']:
            failures.append(
                f'{split}: queries count '
                f"{split_report['queries']['rows']} != {expected['queries']}"
            )
        if split_report['candidate_rows']['bad_length_rows']:
            failures.append(f'{split}: bad candidate row lengths')
        if split_report['candidate_rows']['no_positive_rows']:
            failures.append(f'{split}: rows without positives')
        if split_report['documents']['sample_bad_dim_rows']:
            failures.append(f'{split}: bad document embedding dims in sample')
        if split_report['queries']['sample_bad_dim_rows']:
            failures.append(f'{split}: bad query embedding dims in sample')
    report['ok'] = not failures
    report['failures'] = failures
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
