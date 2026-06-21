#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable


DATASET_HINTS = (
    'fiqa',
    'nfcorpus',
    'scifact',
    'quora',
    'fever',
    'hotpotqa',
    'msmarco',
    'dbpedia-entity',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='M433 preflight for candidate rows and training loss wiring.',
    )
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--runner', type=Path, default=None)
    parser.add_argument('--train-script', type=Path, default=None)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--expected-dim', type=int, default=1024)
    parser.add_argument('--expected-features', type=int, default=16384)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def infer_dataset(row: dict[str, Any]) -> str:
    haystack = ' '.join(
        str(row.get(key, ''))
        for key in ('source_family', 'row_category', 'id', 'query_id')
    ).lower()
    for dataset in DATASET_HINTS:
        if dataset in haystack:
            return dataset
    return 'unknown'


def summarize_root(root: Path, *, candidate_k: int) -> dict[str, Any]:
    report: dict[str, Any] = {
        'root': str(root),
        'exists': root.exists(),
    }
    rows_path = root / 'candidate_rows.jsonl'
    report['candidate_rows_exists'] = rows_path.exists()
    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        path = root / name
        report[f'{name}_exists'] = path.exists()
        report[f'{name}_is_symlink'] = path.is_symlink()

    summary_path = root / 'm130_candidate_rows_summary.json'
    if summary_path.exists():
        report['summary'] = read_json(summary_path)

    if not rows_path.exists():
        report['errors'] = ['missing candidate_rows.jsonl']
        return report

    rows = 0
    labels = 0
    queries: set[str] = set()
    docs: set[str] = set()
    categories: Counter[str] = Counter()
    families: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    candidate_counts: Counter[int] = Counter()
    score_fields: Counter[str] = Counter()
    rows_with_positive = 0
    rows_with_negative = 0
    rows_with_pairwise_support = 0
    rows_with_candidate_k = 0
    rows_with_bm25_scores = 0
    rows_with_dense_scores = 0
    rows_with_nonzero_bm25 = 0
    rows_with_nonzero_dense = 0
    row_weight_values: Counter[str] = Counter()
    sample_rows: list[dict[str, Any]] = []

    for row in read_jsonl(rows_path):
        rows += 1
        query_id = str(row.get('query_id', ''))
        if query_id:
            queries.add(query_id)
        candidate_doc_ids = row.get('candidate_doc_ids') or []
        docs.update(str(doc_id) for doc_id in candidate_doc_ids)
        labels_list = row.get('labels') or []
        positives = sum(1 for value in labels_list if float(value) > 0.0)
        labels += positives
        negatives = max(0, len(candidate_doc_ids) - positives)
        if positives:
            rows_with_positive += 1
        if negatives:
            rows_with_negative += 1
        if positives and negatives:
            rows_with_pairwise_support += 1
        if len(candidate_doc_ids) == candidate_k:
            rows_with_candidate_k += 1
        candidate_counts[len(candidate_doc_ids)] += 1

        category = str(row.get('row_category') or row.get('category') or 'unknown')
        family = str(row.get('source_family') or 'unknown')
        categories[category] += 1
        families[family] += 1
        datasets[infer_dataset(row)] += 1
        row_weight_values[str(row.get('row_weight', 'missing'))] += 1

        for key, value in row.items():
            if key.endswith('_scores') or 'score' in key:
                score_fields[key] += 1
                if key == 'bm25_scores':
                    rows_with_bm25_scores += 1
                    if any(float(item) != 0.0 for item in value):
                        rows_with_nonzero_bm25 += 1
                elif key == 'dense_scores':
                    rows_with_dense_scores += 1
                    if any(float(item) != 0.0 for item in value):
                        rows_with_nonzero_dense += 1

        if len(sample_rows) < 3:
            sample_rows.append(
                {
                    'id': row.get('id'),
                    'query_id': query_id,
                    'source_family': family,
                    'row_category': category,
                    'candidate_count': len(candidate_doc_ids),
                    'positive_count': positives,
                    'dataset': infer_dataset(row),
                },
            )

    report.update(
        {
            'rows': rows,
            'queries': len(queries),
            'documents': len(docs),
            'positive_labels': labels,
            'rows_with_positive': rows_with_positive,
            'rows_with_negative': rows_with_negative,
            'rows_with_pairwise_support': rows_with_pairwise_support,
            'rows_with_candidate_k': rows_with_candidate_k,
            'rows_with_bm25_scores': rows_with_bm25_scores,
            'rows_with_dense_scores': rows_with_dense_scores,
            'rows_with_nonzero_bm25': rows_with_nonzero_bm25,
            'rows_with_nonzero_dense': rows_with_nonzero_dense,
            'candidate_counts': dict(sorted(candidate_counts.items())),
            'row_categories': categories.most_common(),
            'source_families': families.most_common(),
            'datasets': dict(sorted(datasets.items())),
            'score_fields': dict(sorted(score_fields.items())),
            'row_weights': row_weight_values.most_common(),
            'sample_rows': sample_rows,
            'supports_hard_pairwise': rows_with_pairwise_support > 0,
            'supports_dense_teacher': rows_with_dense_scores == rows
            and rows_with_nonzero_dense > 0,
            'supports_bm25_aware_training': rows_with_bm25_scores == rows
            and rows_with_nonzero_bm25 > 0,
        },
    )
    return report


def inspect_checkpoint(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {'provided': False}
    report: dict[str, Any] = {
        'provided': True,
        'path': str(path),
        'exists': path.exists(),
    }
    if not path.exists():
        return report

    import torch

    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload.get('model') or payload.get('state_dict') or payload
    config = payload.get('config') if isinstance(payload, dict) else {}
    report['config'] = config if isinstance(config, dict) else {}
    for key, value in state.items():
        if (
            isinstance(value, torch.Tensor)
            and value.ndim == 2
            and 'query_sae' in key
            and 'encoder' in key
            and key.endswith('weight')
        ):
            report['encoder_key'] = str(key)
            report['n_features'] = int(value.shape[0])
            report['d_model'] = int(value.shape[1])
            break
    q1_protocol = payload.get('q1_protocol') if isinstance(payload, dict) else None
    if isinstance(q1_protocol, dict):
        report['q1_protocol'] = q1_protocol
    return report


def inspect_loss_wiring(runner: Path | None, train_script: Path | None) -> dict[str, Any]:
    flags = [
        '--loss-recall',
        '--loss-complement',
        '--loss-teacher-kl',
        '--loss-final-hard-pairwise',
        '--loss-sae-hard-pairwise',
    ]
    report: dict[str, Any] = {}
    if runner is not None:
        text = runner.read_text(encoding='utf-8') if runner.exists() else ''
        report['runner'] = {
            'path': str(runner),
            'exists': runner.exists(),
            'flags_present': {flag: flag in text for flag in flags},
            'flags_zeroed': {
                flag: f'{flag} 0.0' in text or f'{flag}=0.0' in text
                for flag in flags
            },
        }
    if train_script is not None:
        text = train_script.read_text(encoding='utf-8') if train_script.exists() else ''
        report['train_script'] = {
            'path': str(train_script),
            'exists': train_script.exists(),
            'flags_present': {flag: flag in text for flag in flags},
        }
    return report


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines: list[str] = ['# M433 Row/Loss Preflight', '']
    checkpoint = payload.get('checkpoint', {})
    if checkpoint:
        lines.extend(
            [
                '## Checkpoint',
                '',
                f"- path: `{checkpoint.get('path')}`",
                f"- exists: `{checkpoint.get('exists')}`",
                f"- d_model: `{checkpoint.get('d_model')}`",
                f"- n_features: `{checkpoint.get('n_features')}`",
                '',
            ],
        )
    lines.extend(['## Candidate Roots', ''])
    lines.append(
        '| Root | Rows | Datasets | Pairwise Rows | BM25 | Dense | Candidate-k Rows |',
    )
    lines.append('| --- | ---: | --- | ---: | ---: | ---: | ---: |')
    for root in payload['candidate_roots']:
        lines.append(
            '| `{}` | {} | `{}` | {} | {} | {} | {} |'.format(
                root['root'],
                root.get('rows'),
                root.get('datasets'),
                root.get('rows_with_pairwise_support'),
                root.get('rows_with_nonzero_bm25'),
                root.get('rows_with_nonzero_dense'),
                root.get('rows_with_candidate_k'),
            ),
        )
    lines.append('')
    for root in payload['candidate_roots']:
        lines.extend(
            [
                f"### {root['root']}",
                '',
                f"- rows: `{root.get('rows')}`",
                f"- queries: `{root.get('queries')}`",
                f"- positive_labels: `{root.get('positive_labels')}`",
                f"- supports_hard_pairwise: `{root.get('supports_hard_pairwise')}`",
                f"- supports_dense_teacher: `{root.get('supports_dense_teacher')}`",
                f"- supports_bm25_aware_training: `{root.get('supports_bm25_aware_training')}`",
                f"- row_categories: `{root.get('row_categories')}`",
                f"- top source_families: `{root.get('source_families', [])[:8]}`",
                '',
            ],
        )
    lines.extend(
        [
            '## Loss Wiring',
            '',
            '```json',
            json.dumps(payload.get('loss_wiring', {}), indent=2, sort_keys=True),
            '```',
            '',
        ],
    )
    lines.extend(['## Recommendation', ''])
    lines.extend(f"- {item}" for item in payload.get('recommendation', []))
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    checkpoint = inspect_checkpoint(args.checkpoint)
    roots = [
        summarize_root(root, candidate_k=int(args.candidate_k))
        for root in args.candidate_root
    ]
    loss_wiring = inspect_loss_wiring(args.runner, args.train_script)
    recommendation: list[str] = []
    train_root = roots[0] if roots else {}
    datasets = train_root.get('datasets', {})
    if datasets.get('scifact', 0) >= 800:
        recommendation.append(
            'M160 train root already contains about the M190 SciFact train row count.',
        )
    if train_root.get('supports_hard_pairwise'):
        recommendation.append(
            'Rows support hard-pairwise training because they contain positives and negatives.',
        )
    if train_root.get('supports_dense_teacher') and train_root.get(
        'supports_bm25_aware_training',
    ):
        recommendation.append(
            'Rows contain both dense_scores and bm25_scores, so dense-teacher and BM25-aware losses can run.',
        )
    runner = loss_wiring.get('runner', {})
    if runner.get('flags_zeroed'):
        recommendation.append(
            'Q1 runner zeroes M190-style losses by default; use Q1_EXTRA_TRAIN_ARGS to enable a conservative probe.',
        )
    recommendation.append(
        'Start with a short b0 clean-CE row-root control before enabling hard-pairwise.',
    )

    payload = {
        'config': {
            'candidate_k': int(args.candidate_k),
            'expected_dim': int(args.expected_dim),
            'expected_features': int(args.expected_features),
        },
        'checkpoint': checkpoint,
        'candidate_roots': roots,
        'loss_wiring': loss_wiring,
        'recommendation': recommendation,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(payload, args.output_md)
    print(json.dumps({'output_json': str(args.output_json), 'output_md': str(args.output_md)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
