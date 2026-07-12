#!/usr/bin/env python3
"""Audit the immutable data and reference recipe for M1690."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


DATA_REVISION = 'e93a36373924962ea09aef0b5e3ae553c042d19b'
TEXT_REVISION = 'a918e0d11a77ed33f42f29d98340b655593b96ad'
EXPECTED_ROWS = 502_939
OPENSEARCH_COMMIT = '7cbe00469c09f3b2e233c28f307f653cdf96ecb0'
SPLADE_COMMIT = '8dcd33a054d790e74aceda25b128c1b188c5d9c1'

REFERENCE_HASHES = {
    'opensearch/prepare_msmarco_hard_negatives.py': (
        '0d5a2128826551404756570831f56e4773077029b5e1a1e70e010b7968c689a8'
    ),
    'opensearch/configs/config_infonce.yaml': (
        '59b45b2c2bb19a2707425bced5ed673979079f632307084affb21c6bb6ffed10'
    ),
    'opensearch/configs/config_kd.yaml': (
        '5c983ec535c17a5b8b7042764dbd980e774cd9d1e952260f11242e4ba0a8f083'
    ),
    'opensearch/scripts/model/sparse_encoders.py': (
        '35d48e6369eaddb85153f10035fff42294bd6ada667f4e2962c7ad469d27f850'
    ),
    'opensearch/scripts/train/bi_encoder_wrapper.py': (
        '6050131b8c2365d2e0fbafe61530a6cf6fe05ab7ec2eaa99f168778b493759b0'
    ),
    'opensearch/scripts/train/loss.py': (
        '51582fcbff26cde1959c154cc9d58613c6e2fc34058b3146131f61dd11d7c7d5'
    ),
    'opensearch/scripts/train/trainer.py': (
        '163c12ef88835d945af2c2ea34e30792aedc0cc20228bb8321c168ddeb8efc21'
    ),
    'splade/conf/config_splade++_cocondenser_selfdistil.yaml': (
        'ecaab46b3f9836b6b1772466acc64262be72e857c5b3ea2c5565252cf516551b'
    ),
    'splade/splade/losses/pairwise.py': (
        '26ae8f570a9631494eca4c8921fbd22607f527f831b635555e42e5eed645eb85'
    ),
    'splade/splade/losses/regularization.py': (
        '078173f9faa4cd6f7947734ff5461973e25615986b9d112f630db71c58d936c3'
    ),
    'splade/splade/models/transformer_rep.py': (
        '4503e3e6a3d5d95b0a8fae220fc71e7a34571c5d81d2af5caab014a6275ae446'
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--opensearch-repo', type=Path, required=True)
    parser.add_argument('--splade-repo', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1690)
    parser.add_argument('--train-rows', type=int, default=100_000)
    parser.add_argument('--validation-rows', type=int, default=5_000)
    parser.add_argument('--smoke-train-rows', type=int, default=8_192)
    parser.add_argument('--smoke-validation-rows', type=int, default=2_048)
    parser.add_argument('--allow-noncanonical-row-count', action='store_true')
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalized_query(query: str) -> str:
    return ' '.join(query.split()).casefold()


def split_key(query_digest: str, seed: int) -> str:
    value = f'{seed}:{query_digest}'.encode('utf-8')
    return hashlib.sha256(value).hexdigest()


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        'min': float(array.min()),
        'p10': float(np.quantile(array, 0.10)),
        'p50': float(np.quantile(array, 0.50)),
        'p90': float(np.quantile(array, 0.90)),
        'p99': float(np.quantile(array, 0.99)),
        'max': float(array.max()),
        'mean': float(array.mean()),
    }


def iter_parquet_rows(paths: list[Path]) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - runtime environment check
        raise RuntimeError('pyarrow is required to audit Parquet data') from exc

    for path in paths:
        parquet_file = parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=2_048,
            columns=['query', 'docs', 'scores'],
        ):
            columns = batch.to_pydict()
            for query, docs, scores in zip(
                columns['query'],
                columns['docs'],
                columns['scores'],
                strict=True,
            ):
                yield {
                    'query': query,
                    'docs': docs,
                    'scores': scores,
                }


def audit_rows(
    rows: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    query_groups: dict[str, list[int]] = defaultdict(list)
    candidate_counts: list[float] = []
    score_ranges: list[float] = []
    malformed = 0
    nonconstant_rows = 0
    identifier_only_rows = 0

    for row_id, row in enumerate(rows):
        query = row.get('query')
        docs = row.get('docs')
        scores = row.get('scores')
        valid = (
            isinstance(query, str)
            and bool(query.strip())
            and isinstance(docs, (list, tuple, np.ndarray))
            and isinstance(scores, (list, tuple, np.ndarray))
            and len(docs) >= 2
            and len(docs) == len(scores)
        )
        if not valid:
            malformed += 1
            continue

        score_array = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(score_array).all():
            malformed += 1
            continue

        score_range = float(score_array.max() - score_array.min())
        if score_range > 0.0:
            nonconstant_rows += 1
        if query.strip().isdigit() and all(str(doc).strip().isdigit() for doc in docs):
            identifier_only_rows += 1
        query_digest = hashlib.sha256(
            normalized_query(query).encode('utf-8')
        ).hexdigest()
        query_groups[query_digest].append(row_id)
        candidate_counts.append(float(len(docs)))
        score_ranges.append(score_range)

    valid_rows = len(candidate_counts)
    duplicate_rows = valid_rows - len(query_groups)
    summary = {
        'rows_seen': valid_rows + malformed,
        'valid_rows': valid_rows,
        'malformed_rows': malformed,
        'nonconstant_score_rows': nonconstant_rows,
        'identifier_only_rows': identifier_only_rows,
        'raw_text_rows': valid_rows - identifier_only_rows,
        'unique_queries': len(query_groups),
        'duplicate_query_rows': duplicate_rows,
        'candidate_count_quantiles': quantiles(candidate_counts),
        'score_range_quantiles': quantiles(score_ranges),
    }
    return summary, dict(query_groups)


def take_query_groups(
    ordered_groups: list[tuple[str, list[int]]],
    start: int,
    target_rows: int,
) -> tuple[list[int], list[str], int]:
    row_ids: list[int] = []
    query_digests: list[str] = []
    cursor = start
    while cursor < len(ordered_groups) and len(row_ids) < target_rows:
        query_digest, group_rows = ordered_groups[cursor]
        query_digests.append(query_digest)
        row_ids.extend(group_rows)
        cursor += 1
    return row_ids, query_digests, cursor


def build_split_manifest(
    query_groups: dict[str, list[int]],
    *,
    seed: int,
    train_rows: int,
    validation_rows: int,
    smoke_train_rows: int,
    smoke_validation_rows: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    ordered_groups = sorted(
        query_groups.items(),
        key=lambda item: split_key(item[0], seed),
    )
    validation, validation_queries, cursor = take_query_groups(
        ordered_groups,
        0,
        validation_rows,
    )
    train, train_queries, _ = take_query_groups(
        ordered_groups,
        cursor,
        train_rows,
    )

    train_query_set = set(train_queries)
    validation_query_set = set(validation_queries)
    checks = {
        'train_size': len(train) >= train_rows,
        'validation_size': len(validation) >= validation_rows,
        'query_disjoint': not train_query_set.intersection(validation_query_set),
        'smoke_train_size': len(train) >= smoke_train_rows,
        'smoke_validation_size': len(validation) >= smoke_validation_rows,
    }
    manifest = {
        'seed': seed,
        'train_rows': train,
        'validation_rows': validation,
        'smoke_train_rows': train[:smoke_train_rows],
        'smoke_validation_rows': validation[:smoke_validation_rows],
        'train_query_digest': hashlib.sha256(
            ''.join(train_queries).encode('ascii')
        ).hexdigest(),
        'validation_query_digest': hashlib.sha256(
            ''.join(validation_queries).encode('ascii')
        ).hexdigest(),
    }
    return manifest, checks


def git_commit(path: Path) -> str:
    result = subprocess.run(
        [
            'git',
            '-c',
            f'safe.directory={path}',
            '-C',
            str(path),
            'rev-parse',
            'HEAD',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_reference_source_texts(
    opensearch_repo: Path,
    splade_repo: Path,
) -> dict[str, str]:
    source_specs = {
        'os_loss': (opensearch_repo, 'scripts/train/loss.py'),
        'os_teacher': (
            opensearch_repo,
            'scripts/train/bi_encoder_wrapper.py',
        ),
        'os_model': (opensearch_repo, 'scripts/model/sparse_encoders.py'),
        'os_trainer': (opensearch_repo, 'scripts/train/trainer.py'),
        'splade_pairwise': (splade_repo, 'splade/losses/pairwise.py'),
    }
    return {
        name: (root / relative_path).read_text(encoding='utf-8')
        for name, (root, relative_path) in source_specs.items()
    }


def audit_reference_sources(
    opensearch_repo: Path,
    splade_repo: Path,
) -> dict[str, Any]:
    roots = {
        'opensearch': opensearch_repo,
        'splade': splade_repo,
    }
    hashes: dict[str, dict[str, Any]] = {}
    for relative_name, expected_hash in REFERENCE_HASHES.items():
        root_name, relative_path = relative_name.split('/', maxsplit=1)
        path = roots[root_name] / relative_path
        actual_hash = sha256_file(path) if path.is_file() else None
        hashes[relative_name] = {
            'actual': actual_hash,
            'expected': expected_hash,
            'pass': actual_hash == expected_hash,
        }

    source_text = load_reference_source_texts(opensearch_repo, splade_repo)
    formula_checks = {
        'candidate_kl': (
            'torch.log_softmax' in source_text['os_loss']
            and 'torch.softmax' in source_text['os_loss']
        ),
        'teacher_minmax_normalization': (
            'score = (score - min_t.unsqueeze(-1))' in source_text['os_teacher']
        ),
        'teacher_arithmetic_mean': (
            'scores = scores / len(self.models)' in source_text['os_teacher']
        ),
        'teacher_scale': (
            'return scores * self.score_scale' in source_text['os_teacher']
        ),
        'splade_pooling': (
            'torch.max' in source_text['os_model']
            and 'torch.log1p(torch.relu(values))' in source_text['os_model']
        ),
        'absolute_quadratic_flops_ramp': (
            'lambda_value * (step / lambda_T) ** 2'
            in source_text['os_trainer']
        ),
    }
    commits = {
        'opensearch': git_commit(opensearch_repo),
        'splade': git_commit(splade_repo),
    }
    checks = {
        'opensearch_commit': commits['opensearch'] == OPENSEARCH_COMMIT,
        'splade_commit': commits['splade'] == SPLADE_COMMIT,
        'all_reference_hashes': all(row['pass'] for row in hashes.values()),
        'all_formula_checks': all(formula_checks.values()),
    }
    return {
        'checks': checks,
        'commits': commits,
        'file_hashes': hashes,
        'formula_checks': formula_checks,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_paths = sorted(args.data_dir.glob('data/*.parquet'))
    if not parquet_paths:
        parquet_paths = sorted(args.data_dir.glob('*.parquet'))
    if len(parquet_paths) != 2:
        raise RuntimeError(f'expected two Parquet shards, found {parquet_paths}')

    files = [
        {
            'path': str(path),
            'size': path.stat().st_size,
            'sha256': sha256_file(path),
        }
        for path in parquet_paths
    ]
    row_audit, query_groups = audit_rows(iter_parquet_rows(parquet_paths))
    manifest, split_checks = build_split_manifest(
        query_groups,
        seed=args.seed,
        train_rows=args.train_rows,
        validation_rows=args.validation_rows,
        smoke_train_rows=args.smoke_train_rows,
        smoke_validation_rows=args.smoke_validation_rows,
    )
    reference = audit_reference_sources(
        args.opensearch_repo,
        args.splade_repo,
    )

    source_checks = {
        'two_shards': len(files) == 2,
        'canonical_row_count': (
            row_audit['rows_seen'] == EXPECTED_ROWS
            or args.allow_noncanonical_row_count
        ),
        'all_rows_valid': row_audit['malformed_rows'] == 0,
        'all_scores_nonconstant': (
            row_audit['nonconstant_score_rows'] == row_audit['valid_rows']
        ),
        **split_checks,
        **reference['checks'],
    }
    teacher_checks = {
        **source_checks,
        'raw_text_materialized': row_audit['identifier_only_rows'] == 0,
    }
    payload = {
        'schema': 'm1690_sparse_foundation_readiness_v1',
        'dataset_revision': DATA_REVISION,
        'files': files,
        'row_audit': row_audit,
        'split_manifest': manifest,
        'reference': reference,
        'gate': {
            'source_checks': source_checks,
            'teacher_checks': teacher_checks,
            'authorize_source_materialization': all(source_checks.values()),
            'authorize_teacher_observability': all(teacher_checks.values()),
        },
    }
    if not math.isfinite(row_audit['score_range_quantiles'].get('mean', 0.0)):
        payload['gate']['authorize_teacher_observability'] = False

    summary_path = args.output_dir / 'summary.json'
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    manifest_path = args.output_dir / 'split_manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    if payload['gate']['authorize_teacher_observability']:
        decision = 'authorize_teacher_observability'
    elif payload['gate']['authorize_source_materialization']:
        decision = 'authorize_source_materialization'
    else:
        decision = 'stop'
    print(f'[m1690] rows={row_audit["rows_seen"]} decision={decision}')
    print(f'[m1690] wrote {summary_path}')


if __name__ == '__main__':
    main()
