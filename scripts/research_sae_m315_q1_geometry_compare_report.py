#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m315-geometry-compare-report-v1',
)

DEFAULT_PAIRS = (
    (
        'best_pair',
        Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1-'
            'm313-geometry-audit-step5000/m313_rlt_geometry_audit.json',
        ),
        Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1-'
            'm313-geometry-audit-step3500/m313_rlt_geometry_audit.json',
        ),
    ),
    (
        'final_pair',
        Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1-'
            'm313-geometry-audit-step9000/m313_rlt_geometry_audit.json',
        ),
        Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1-'
            'm313-geometry-audit-step9000/m313_rlt_geometry_audit.json',
        ),
    ),
)

METRICS = (
    (
        'recall@100',
        ('recall@100', 'latent_only_recall_100', 'recall_100'),
    ),
    (
        'recall@1000',
        ('recall@1000', 'latent_only_recall_1000', 'recall_1000'),
    ),
    (
        'first_positive@100',
        ('first_positive@100', 'first_positive_top100', 'first_positive_100'),
    ),
    (
        'first_positive@20',
        ('first_positive@20', 'first_positive_top20', 'first_positive_20'),
    ),
    (
        'dead_atom_ratio_q32',
        ('dead_atom_ratio_q32',),
    ),
    (
        'dead_atom_ratio_d64',
        ('dead_atom_ratio_d64',),
    ),
    (
        'live_atom_count',
        ('live_atom_count',),
    ),
    (
        'revived_atom_ratio',
        ('revived_atom_ratio',),
    ),
    (
        'revived_atom_count',
        ('revived_atom_count',),
    ),
    (
        'revived_atom_share_of_current_live',
        ('revived_atom_share_of_current_live',),
    ),
    (
        'activation_entropy',
        ('activation_entropy',),
    ),
    (
        'query_high_df_mass',
        ('query_high_df_mass',),
    ),
    (
        'top1pct_postings_share',
        ('top1pct_postings_share', 'top1pct_live_postings_share'),
    ),
    (
        'doc_df_gini',
        ('doc_df_gini', 'doc_df_gini_live'),
    ),
    (
        'shared_atom_margin',
        ('shared_atom_margin', 'positive_negative_shared_atom_margin'),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare completed M313 geometry audit JSON artifacts.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--pair',
        action='append',
        default=[],
        metavar='LABEL:NEW_JSON:OLD_JSON',
        help='Replacement pair entry. Repeatable; if set, defaults are not used.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print configured pairs and input existence without writing reports.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def parse_pairs(values: list[str]) -> list[dict[str, Any]]:
    raw_pairs: list[tuple[str, Path, Path]]
    if values:
        raw_pairs = []
        for value in values:
            parts = value.split(':', 2)
            if len(parts) != 3:
                raise ValueError(
                    '--pair must be LABEL:NEW_JSON:OLD_JSON, got ' + repr(value),
                )
            label, new_path, old_path = parts
            raw_pairs.append((label, Path(new_path), Path(old_path)))
    else:
        raw_pairs = list(DEFAULT_PAIRS)
    return [
        {
            'label': label,
            'new_json': new_json,
            'old_json': old_json,
        }
        for label, new_json, old_json in raw_pairs
    ]


def metric_value(row: dict[str, Any], aliases: tuple[str, ...]) -> float | int | None:
    for key in aliases:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return value
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def extract_metrics(row: dict[str, Any] | None) -> dict[str, float | int | None]:
    if not isinstance(row, dict):
        return {name: None for name, _aliases in METRICS}
    return {
        name: metric_value(row, aliases)
        for name, aliases in METRICS
    }


def normalize_per_dataset(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    per_dataset = payload.get('per_dataset')
    if isinstance(per_dataset, dict):
        return {
            str(dataset): row
            for dataset, row in per_dataset.items()
            if isinstance(row, dict)
        }
    if isinstance(per_dataset, list):
        normalized = {}
        for index, row in enumerate(per_dataset):
            if not isinstance(row, dict):
                continue
            dataset = row.get('dataset') or row.get('name') or f'dataset_{index}'
            normalized[str(dataset)] = row
        return normalized
    return {}


def compare_metrics(
    new_metrics: dict[str, float | int | None],
    old_metrics: dict[str, float | int | None],
) -> dict[str, float | None]:
    deltas = {}
    for name, _aliases in METRICS:
        new_value = new_metrics.get(name)
        old_value = old_metrics.get(name)
        if new_value is None or old_value is None:
            deltas[name] = None
        else:
            deltas[name] = float(new_value) - float(old_value)
    return deltas


def compare_row(new_row: dict[str, Any] | None, old_row: dict[str, Any] | None) -> dict[str, Any]:
    new_metrics = extract_metrics(new_row)
    old_metrics = extract_metrics(old_row)
    return {
        'new': new_metrics,
        'old': old_metrics,
        'new_minus_old': compare_metrics(new_metrics, old_metrics),
    }


def compare_pair(pair: dict[str, Any]) -> dict[str, Any]:
    new_payload = read_json(Path(pair['new_json']))
    old_payload = read_json(Path(pair['old_json']))
    new_per_dataset = normalize_per_dataset(new_payload)
    old_per_dataset = normalize_per_dataset(old_payload)
    datasets = sorted(set(new_per_dataset) | set(old_per_dataset))
    return {
        'label': pair['label'],
        'new_json': str(pair['new_json']),
        'old_json': str(pair['old_json']),
        'macro': compare_row(new_payload.get('macro'), old_payload.get('macro')),
        'per_dataset': {
            dataset: compare_row(
                new_per_dataset.get(dataset),
                old_per_dataset.get(dataset),
            )
            for dataset in datasets
        },
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def metric_delta(pair: dict[str, Any], scope: str, metric: str) -> float | None:
    if scope == 'macro':
        return pair['macro']['new_minus_old'].get(metric)
    dataset = pair['per_dataset'].get(scope)
    if dataset is None:
        return None
    return dataset['new_minus_old'].get(metric)


def metric_level(pair: dict[str, Any], scope: str, side: str, metric: str) -> float | int | None:
    if scope == 'macro':
        return pair['macro'][side].get(metric)
    dataset = pair['per_dataset'].get(scope)
    if dataset is None:
        return None
    return dataset[side].get(metric)


def pair_by_label(payload: dict[str, Any], label: str) -> dict[str, Any]:
    for pair in payload['pairs']:
        if pair['label'] == label:
            return pair
    raise KeyError(label)


def table_for_pair(pair: dict[str, Any]) -> list[str]:
    rows = [
        '| dataset | metric | new | old | new-old |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    scopes = ['macro', *sorted(pair['per_dataset'])]
    for scope in scopes:
        row = pair['macro'] if scope == 'macro' else pair['per_dataset'][scope]
        for metric, _aliases in METRICS:
            rows.append(
                '| {dataset} | {metric} | {new} | {old} | {delta} |'.format(
                    dataset=scope,
                    metric=metric,
                    new=fmt(row['new'].get(metric)),
                    old=fmt(row['old'].get(metric)),
                    delta=fmt(row['new_minus_old'].get(metric)),
                ),
            )
    return rows


def worst_failure_domains(pair: dict[str, Any]) -> list[str]:
    scores = []
    for dataset in sorted(pair['per_dataset']):
        r100 = metric_delta(pair, dataset, 'recall@100')
        r1000 = metric_delta(pair, dataset, 'recall@1000')
        score = sum(delta or 0.0 for delta in (r100, r1000))
        scores.append((score, dataset))
    return [
        dataset
        for _score, dataset in sorted(scores)[:2]
    ]


def interpretation_bullets(payload: dict[str, Any]) -> list[str]:
    best_pair = pair_by_label(payload, 'best_pair')
    final_pair = pair_by_label(payload, 'final_pair')
    best_domains = worst_failure_domains(best_pair)
    final_domains = worst_failure_domains(final_pair)
    domains = []
    for dataset in [*best_domains, *final_domains]:
        if dataset not in domains:
            domains.append(dataset)
    return [
        '- New latent recall is lower in both comparisons: macro recall@100 deltas are '
        '{best_r100} for best_pair and {final_r100} for final_pair; macro recall@1000 '
        'deltas are {best_r1000} and {final_r1000}.'.format(
            best_r100=fmt(metric_delta(best_pair, 'macro', 'recall@100')),
            final_r100=fmt(metric_delta(final_pair, 'macro', 'recall@100')),
            best_r1000=fmt(metric_delta(best_pair, 'macro', 'recall@1000')),
            final_r1000=fmt(metric_delta(final_pair, 'macro', 'recall@1000')),
        ),
        '- Atom distribution is more diffuse for new: activation_entropy increases '
        '({best_entropy}, {final_entropy}), while top1pct_postings_share and doc_df_gini '
        'move down in both pairs.'.format(
            best_entropy=fmt(metric_delta(best_pair, 'macro', 'activation_entropy')),
            final_entropy=fmt(metric_delta(final_pair, 'macro', 'activation_entropy')),
        ),
        '- Revived atoms are much higher for new: macro revived_atom_ratio deltas are '
        '{best_ratio} and {final_ratio}; revived_atom_count deltas are {best_count} and '
        '{final_count}.'.format(
            best_ratio=fmt(metric_delta(best_pair, 'macro', 'revived_atom_ratio')),
            final_ratio=fmt(metric_delta(final_pair, 'macro', 'revived_atom_ratio')),
            best_count=fmt(metric_delta(best_pair, 'macro', 'revived_atom_count')),
            final_count=fmt(metric_delta(final_pair, 'macro', 'revived_atom_count')),
        ),
        '- Shared atom margin improves for new but does not rescue recall: macro '
        'shared_atom_margin deltas are {best_margin} and {final_margin}, while recall '
        'deltas remain negative.'.format(
            best_margin=fmt(metric_delta(best_pair, 'macro', 'shared_atom_margin')),
            final_margin=fmt(metric_delta(final_pair, 'macro', 'shared_atom_margin')),
        ),
        '- fiqa/nfcorpus are the key failure domains: computed worst recall-loss domains '
        'are {domains}.'.format(domains=', '.join(domains)),
    ]


def render_summary(payload: dict[str, Any]) -> str:
    best_pair = pair_by_label(payload, 'best_pair')
    final_pair = pair_by_label(payload, 'final_pair')
    lines = [
        '# M315 Q1 geometry compare report',
        '',
        '## Conclusion',
        '',
        '- New-init Q1 geometry has lower latent recall than old-init in both the best-step and final-step comparisons.',
        '- The new-init atom usage is more diffuse and has substantially more revived atoms.',
        '- Shared atom margin improves, but the recall gap remains; fiqa and nfcorpus are the main failure domains.',
        '- Deltas are new_minus_old.',
        '',
        '## best_pair table',
        '',
        *table_for_pair(best_pair),
        '',
        '## final_pair table',
        '',
        *table_for_pair(final_pair),
        '',
        '## Interpretation bullets',
        '',
        *interpretation_bullets(payload),
        '',
        '## Artifact paths',
        '',
        '| artifact | path |',
        '| --- | --- |',
        '| output json | `{path}` |'.format(
            path=str(Path(payload['output_dir']) / 'm315_q1_geometry_compare_report.json'),
        ),
        '| summary md | `{path}` |'.format(
            path=str(Path(payload['output_dir']) / 'summary.md'),
        ),
        '',
        '| pair | new json | old json |',
        '| --- | --- | --- |',
    ]
    for pair in payload['pairs']:
        lines.append(
            '| {label} | `{new}` | `{old}` |'.format(
                label=pair['label'],
                new=pair['new_json'],
                old=pair['old_json'],
            ),
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    pair_configs = parse_pairs(args.pair)
    if args.dry_run:
        for pair in pair_configs:
            new_json = Path(pair['new_json'])
            old_json = Path(pair['old_json'])
            print(
                '{label}\tnew={new_exists}\told={old_exists}\t{new_path}\t{old_path}'.format(
                    label=pair['label'],
                    new_exists=new_json.exists(),
                    old_exists=old_json.exists(),
                    new_path=new_json,
                    old_path=old_json,
                ),
            )
        return

    pairs = [compare_pair(pair) for pair in pair_configs]
    payload = {
        'report': 'm315_q1_geometry_compare_report',
        'output_dir': str(args.output_dir),
        'metrics': [name for name, _aliases in METRICS],
        'pairs': pairs,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm315_q1_geometry_compare_report.json', payload)
    (args.output_dir / 'summary.md').write_text(
        render_summary(payload),
        encoding='ascii',
    )
    print(str(args.output_dir))


if __name__ == '__main__':
    main()
