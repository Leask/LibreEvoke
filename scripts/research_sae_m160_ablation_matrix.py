#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


EVAL_JSON_NAMES = (
    'm110_full_corpus_index_eval.json',
    'full_corpus_index_eval.json',
    'eval.json',
    'summary.json',
)
DISCOVERY_REQUIRED_EVAL_JSON = 'm110_full_corpus_index_eval.json'

METRIC_PATHS = {
    'bm25_sae_mrr@20': ('metrics', 'bm25_sae_score_fusion', 'mrr@20'),
    'bm25_sae_map@100': ('metrics', 'bm25_sae_score_fusion', 'map@100'),
    'bm25_sae_ndcg@10': ('metrics', 'bm25_sae_score_fusion', 'ndcg@10'),
    'bm25_sae_recall@100': ('metrics', 'bm25_sae_score_fusion', 'recall@100'),
    'sae_mrr@20': ('metrics', 'sae', 'mrr@20'),
    'sae_map@100': ('metrics', 'sae', 'map@100'),
    'sae_ndcg@10': ('metrics', 'sae', 'ndcg@10'),
    'sae_recall@100': ('metrics', 'sae', 'recall@100'),
    'dense_mrr@20': ('metrics', 'dense', 'mrr@20'),
    'dense_map@100': ('metrics', 'dense', 'map@100'),
    'bm25_mrr@20': ('metrics', 'bm25', 'mrr@20'),
    'bm25_map@100': ('metrics', 'bm25', 'map@100'),
    'sae_postings_touched': ('diagnostics', 'sae', 'postings_touched'),
    'sae_accumulator_entries': ('diagnostics', 'sae', 'accumulator_entries'),
    'bm25_postings_touched': ('diagnostics', 'bm25', 'postings_touched'),
    'bm25_accumulator_entries': ('diagnostics', 'bm25', 'accumulator_entries'),
    'doc_active_k': ('config', 'doc_active_k'),
    'query_active_k': ('config', 'query_active_k'),
    'max_df_ratio': ('config', 'max_df_ratio'),
    'score_fusion_sae_weight': ('config', 'score_fusion_sae_weight'),
    'score_fusion_bm25_weight': ('config', 'score_fusion_bm25_weight'),
    'queries': ('data', 'queries_with_embedding_and_relevance'),
    'documents': ('data', 'documents_with_embeddings'),
    'elapsed_seconds': ('elapsed_seconds',),
}

OPTIONAL_ALIAS_PATHS = {
    'bm25_sae_mrr@20': (
        ('metrics', 'bm25_sae_model', 'mrr@20'),
        ('best_event', 'eval', 'all', 'bm25_sae_model', 'mrr@20'),
    ),
    'bm25_sae_map@100': (
        ('metrics', 'bm25_sae_model', 'map@100'),
    ),
    'bm25_sae_recall@100': (
        ('metrics', 'bm25_sae_model', 'recall@100'),
    ),
    'sae_mrr@20': (
        ('metrics', 'sae_model', 'mrr@20'),
        ('best_event', 'eval', 'all', 'sae_model', 'mrr@20'),
    ),
    'dense_mrr@20': (
        ('best_event', 'eval', 'all', 'dense', 'mrr@20'),
    ),
    'bm25_mrr@20': (
        ('best_event', 'eval', 'all', 'bm25', 'mrr@20'),
    ),
}

MD_COLUMNS = (
    'checkpoint',
    'bm25_sae_mrr@20',
    'bm25_sae_map@100',
    'bm25_sae_ndcg@10',
    'bm25_sae_recall@100',
    'sae_mrr@20',
    'sae_map@100',
    'sae_recall@100',
    'sae_postings_touched',
    'sae_accumulator_entries',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a robust M160 ablation matrix from checkpoint eval '
            'directories.'
        ),
    )
    parser.add_argument(
        '--eval-root',
        type=Path,
        required=True,
        help='Root containing per-checkpoint eval directories.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Directory for ablation_matrix.json/md. Defaults to --eval-root.',
    )
    parser.add_argument(
        '--checkpoint',
        action='append',
        default=[],
        metavar='NAME=DIR',
        help=(
            'Add or override a checkpoint eval directory. May be repeated. '
            'DIR may point directly at a JSON file or a directory.'
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def nested_get(payload: Any, path: tuple[str, ...]) -> Any | None:
    current = payload
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def first_value(payload: Any, primary: tuple[str, ...], aliases: tuple[tuple[str, ...], ...]) -> Any | None:
    value = nested_get(payload, primary)
    if value is not None:
        return value
    for alias in aliases:
        value = nested_get(payload, alias)
        if value is not None:
            return value
    return None


def find_eval_json(path: Path) -> Path | None:
    if path.is_file():
        return path
    for name in EVAL_JSON_NAMES:
        candidate = path / name
        if candidate.is_file():
            return candidate
    matches = sorted(path.glob('*.json'))
    if len(matches) == 1:
        return matches[0]
    for candidate in matches:
        if 'eval' in candidate.name or 'summary' in candidate.name:
            return candidate
    return None


def parse_checkpoint_arg(raw: str) -> tuple[str, Path]:
    if '=' not in raw:
        raise SystemExit(f'--checkpoint must be NAME=DIR, got: {raw}')
    name, value = raw.split('=', 1)
    name = name.strip()
    if not name:
        raise SystemExit(f'--checkpoint has empty NAME: {raw}')
    return name, Path(value)


def checkpoint_dirs(eval_root: Path, explicit: list[str]) -> dict[str, Path]:
    items: dict[str, Path] = {}
    if eval_root.exists():
        for child in sorted(eval_root.iterdir()):
            if child.is_dir() and (child / DISCOVERY_REQUIRED_EVAL_JSON).is_file():
                items[child.name] = child
    for raw in explicit:
        name, path = parse_checkpoint_arg(raw)
        items[name] = path
    return items


def summarize_checkpoint(name: str, path: Path) -> dict[str, Any]:
    json_path = find_eval_json(path)
    payload = read_json(json_path) if json_path is not None else None
    row: dict[str, Any] = {
        'checkpoint': name,
        'eval_dir': str(path),
        'eval_json': str(json_path) if json_path is not None else None,
    }

    if payload is None:
        row['status'] = 'missing_eval_json'
        for key in METRIC_PATHS:
            row[key] = None
        return row

    row['status'] = 'ok'
    for key, metric_path in METRIC_PATHS.items():
        aliases = OPTIONAL_ALIAS_PATHS.get(key, ())
        row[key] = first_value(payload, metric_path, aliases)

    checkpoint_path = nested_get(payload, ('config', 'checkpoint'))
    if checkpoint_path is not None:
        row['checkpoint_path'] = checkpoint_path

    return row


def metric_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    order = {
        'broad_stageb': 0,
        'complex_c6': 1,
        'simple_c6': 2,
    }
    return (order.get(str(row['checkpoint']), 100), str(row['checkpoint']))


def write_markdown(rows: list[dict[str, Any]], output_path: Path) -> None:
    lines: list[str] = [
        '# M160A Simple C6 Ablation Matrix',
        '',
        '| ' + ' | '.join(MD_COLUMNS) + ' |',
        '| ' + ' | '.join(['---'] * len(MD_COLUMNS)) + ' |',
    ]
    for row in rows:
        values = [format_md_value(row.get(column)) for column in MD_COLUMNS]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines.append('')
    lines.append('Missing metrics are left blank; see `ablation_matrix.json` for source paths and status.')
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def format_md_value(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f'{value:.1f}'
        return f'{value:.6f}'
    return str(value)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.eval_root
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        summarize_checkpoint(name, path)
        for name, path in checkpoint_dirs(args.eval_root, args.checkpoint).items()
    ]
    rows.sort(key=metric_sort_key)

    payload = {
        'eval_root': str(args.eval_root),
        'checkpoints': rows,
    }
    (output_dir / 'ablation_matrix.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(rows, output_dir / 'ablation_matrix.md')
    print(f'wrote {output_dir / "ablation_matrix.json"}')
    print(f'wrote {output_dir / "ablation_matrix.md"}')


if __name__ == '__main__':
    main()
