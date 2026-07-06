#!/usr/bin/env python3
"""Audit atom-interaction features for scorer recovery separability.

M620 asks whether richer P1 atom/posting interaction features can separate
candidate-present under-ranked positives from current top100 blockers within
the same query.  It is diagnostic only and trains no model.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GAP_ROOT = Path('runs/m608_p1p3_m604_scorer_gap_shared15_v1')
DEFAULT_ATOM_ROOT = Path('runs/m608_p1p3_signed_dot_query_atoms_shared15_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m620_p1p3_atom_interaction_separability_v1')

FEATURES = (
    'atom_overlap_count',
    'atom_dot',
    'atom_positive_dot',
    'atom_negative_dot',
    'atom_abs_dot',
    'atom_top8_abs_dot',
    'atom_max_abs_product',
    'atom_query_l1_coverage',
    'atom_doc_l1_coverage',
    'atom_sign_conflict_rate',
    'p1_score',
    'p1_zscore',
    'bm25_zscore',
    'fused_zscore',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M620 atom-interaction separability.',
    )
    parser.add_argument('--gap-root', type=Path, default=DEFAULT_GAP_ROOT)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--blocker-rank-min', type=int, default=1)
    parser.add_argument('--max-examples-per-class-per-query', type=int, default=32)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.blocker_rank_min <= 0:
        raise ValueError('--blocker-rank-min must be positive')
    if args.blocker_rank_min > args.top_k:
        raise ValueError('--blocker-rank-min cannot exceed --top-k')
    if args.max_examples_per_class_per_query <= 0:
        raise ValueError('--max-examples-per-class-per-query must be positive')
    if not args.gap_root.exists():
        raise FileNotFoundError(args.gap_root)
    if not args.atom_root.exists():
        raise FileNotFoundError(args.atom_root)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def dataset_from_gap_path(path: Path) -> str:
    suffix = '_m604_p1_scorer_gap.jsonl'
    if path.name.endswith(suffix):
        return path.name[:-len(suffix)]
    return path.stem


def gap_paths(gap_root: Path) -> list[Path]:
    return sorted(gap_root.glob('*_m604_p1_scorer_gap.jsonl'))


def rank_value(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def is_positive(row: dict[str, Any]) -> bool:
    label = row.get('label')
    if isinstance(label, bool):
        return False
    if label is not None:
        try:
            return int(label) > 0
        except (TypeError, ValueError):
            return False
    return numeric(row, 'rel_score') > 0.0


def is_under_ranked_positive(row: dict[str, Any], *, top_k: int) -> bool:
    if not is_positive(row):
        return False
    if row.get('candidate_present') is False:
        return False
    rank = rank_value(row, 'fused_rank')
    return rank is not None and rank > top_k


def is_topk_blocker(
    row: dict[str, Any],
    *,
    blocker_rank_min: int,
    top_k: int,
) -> bool:
    if is_positive(row):
        return False
    rank = rank_value(row, 'fused_rank')
    return bool(rank is not None and blocker_rank_min <= rank <= top_k)


def limited_query_examples(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {'positive': [], 'blocker': []},
    )
    for row in rows:
        query_id = str(row['query_id'])
        if is_under_ranked_positive(row, top_k=args.top_k):
            grouped[query_id]['positive'].append(row)
        elif is_topk_blocker(
            row,
            blocker_rank_min=args.blocker_rank_min,
            top_k=args.top_k,
        ):
            grouped[query_id]['blocker'].append(row)

    selected = []
    for bucket in grouped.values():
        positives = sorted(
            bucket['positive'],
            key=lambda row: (rank_value(row, 'fused_rank') or 1_000_000_000),
        )
        blockers = sorted(
            bucket['blocker'],
            key=lambda row: (rank_value(row, 'fused_rank') or 1_000_000_000),
            reverse=True,
        )
        selected.extend(positives[:args.max_examples_per_class_per_query])
        selected.extend(blockers[:args.max_examples_per_class_per_query])
    return selected


def atom_map(row: dict[str, Any]) -> tuple[dict[int, float], float]:
    atom_ids = row.get('atom_ids')
    impacts = row.get('atom_impacts') or row.get('atom_weights')
    if not isinstance(atom_ids, list) or not isinstance(impacts, list):
        return {}, 0.0
    values: dict[int, float] = {}
    for atom_id, impact in zip(atom_ids, impacts, strict=False):
        if isinstance(atom_id, bool):
            continue
        try:
            atom = int(atom_id)
            value = float(impact)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value == 0.0:
            continue
        values[atom] = values.get(atom, 0.0) + value
    l1 = sum(abs(value) for value in values.values())
    return values, l1


def load_atom_maps(
    path: Path,
    *,
    ids: set[str],
) -> dict[str, tuple[dict[int, float], float]]:
    result = {}
    for row in iter_jsonl(path):
        row_id = row.get('id')
        if not isinstance(row_id, str) or row_id not in ids:
            continue
        result[row_id] = atom_map(row)
        if len(result) == len(ids):
            break
    return result


def interaction_features(
    *,
    doc_atoms: dict[int, float],
    doc_l1: float,
    query_atoms: dict[int, float],
    query_l1: float,
) -> dict[str, float]:
    products = []
    query_overlap_l1 = 0.0
    doc_overlap_l1 = 0.0
    conflict_count = 0
    for atom, doc_value in doc_atoms.items():
        query_value = query_atoms.get(atom)
        if query_value is None:
            continue
        product = query_value * doc_value
        products.append(product)
        query_overlap_l1 += abs(query_value)
        doc_overlap_l1 += abs(doc_value)
        if product < 0.0:
            conflict_count += 1
    abs_products = sorted((abs(value) for value in products), reverse=True)
    positive_dot = sum(value for value in products if value > 0.0)
    negative_dot = sum(value for value in products if value < 0.0)
    overlap_count = len(products)
    return {
        'atom_abs_dot': sum(abs_products),
        'atom_doc_l1_coverage': doc_overlap_l1 / doc_l1 if doc_l1 > 0.0 else 0.0,
        'atom_dot': sum(products),
        'atom_max_abs_product': abs_products[0] if abs_products else 0.0,
        'atom_negative_dot': negative_dot,
        'atom_overlap_count': float(overlap_count),
        'atom_positive_dot': positive_dot,
        'atom_query_l1_coverage': (
            query_overlap_l1 / query_l1 if query_l1 > 0.0 else 0.0
        ),
        'atom_sign_conflict_rate': (
            conflict_count / overlap_count if overlap_count else 0.0
        ),
        'atom_top8_abs_dot': sum(abs_products[:8]),
    }


def example_features(
    row: dict[str, Any],
    *,
    doc_maps: dict[str, tuple[dict[int, float], float]],
    query_maps: dict[str, tuple[dict[int, float], float]],
) -> dict[str, float] | None:
    doc_id = str(row['doc_id'])
    query_id = str(row['query_id'])
    doc_entry = doc_maps.get(doc_id)
    query_entry = query_maps.get(query_id)
    if doc_entry is None or query_entry is None:
        return None
    doc_atoms, doc_l1 = doc_entry
    query_atoms, query_l1 = query_entry
    features = interaction_features(
        doc_atoms=doc_atoms,
        doc_l1=doc_l1,
        query_atoms=query_atoms,
        query_l1=query_l1,
    )
    features.update({
        'bm25_zscore': numeric(row, 'bm25_zscore'),
        'fused_zscore': numeric(row, 'fused_zscore'),
        'p1_score': numeric(row, 'p1_score'),
        'p1_zscore': numeric(row, 'p1_zscore'),
    })
    return features


def auc_from_values(positive: list[float], negative: list[float]) -> float | None:
    if not positive or not negative:
        return None
    wins = 0.0
    total = 0
    for pos in positive:
        for neg in negative:
            total += 1
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total if total else None


def feature_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    global_summary = {}
    for feature in FEATURES:
        positive = [
            row['features'][feature]
            for row in examples
            if row['label'] == 1
        ]
        negative = [
            row['features'][feature]
            for row in examples
            if row['label'] == 0
        ]
        global_summary[feature] = {
            'global_auc': auc_from_values(positive, negative),
            'negative_mean': (
                sum(negative) / len(negative) if negative else None
            ),
            'positive_mean': (
                sum(positive) / len(positive) if positive else None
            ),
        }

    by_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in examples:
        by_query[(row['dataset'], row['query_id'])].append(row)

    for feature in FEATURES:
        query_aucs = []
        pair_wins = 0.0
        pair_total = 0
        for rows in by_query.values():
            positive = [
                row['features'][feature]
                for row in rows
                if row['label'] == 1
            ]
            negative = [
                row['features'][feature]
                for row in rows
                if row['label'] == 0
            ]
            auc = auc_from_values(positive, negative)
            if auc is None:
                continue
            query_aucs.append(auc)
            pair_count = len(positive) * len(negative)
            pair_wins += auc * pair_count
            pair_total += pair_count
        global_summary[feature]['query_macro_auc'] = (
            sum(query_aucs) / len(query_aucs) if query_aucs else None
        )
        global_summary[feature]['query_pair_auc'] = (
            pair_wins / pair_total if pair_total else None
        )
        global_summary[feature]['query_count'] = len(query_aucs)
    return global_summary


def process_dataset(
    *,
    args: argparse.Namespace,
    dataset: str,
    gap_path: Path,
) -> dict[str, Any]:
    rows = limited_query_examples(list(iter_jsonl(gap_path)), args=args)
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {str(row['doc_id']) for row in rows}
    dataset_root = args.atom_root / dataset
    query_maps = load_atom_maps(
        dataset_root / 'queries.p1_atoms.jsonl',
        ids=query_ids,
    )
    doc_maps = load_atom_maps(
        dataset_root / 'documents.p1_atoms.jsonl',
        ids=doc_ids,
    )
    examples = []
    missing_atoms = 0
    for row in rows:
        features = example_features(
            row,
            doc_maps=doc_maps,
            query_maps=query_maps,
        )
        if features is None:
            missing_atoms += 1
            continue
        examples.append({
            'dataset': dataset,
            'doc_id': str(row['doc_id']),
            'features': features,
            'label': 1 if is_positive(row) else 0,
            'query_id': str(row['query_id']),
        })
    return {
        'example_count': len(examples),
        'feature_summary': feature_summary(examples),
        'missing_atom_examples': missing_atoms,
        'negative_count': sum(1 for row in examples if row['label'] == 0),
        'positive_count': sum(1 for row in examples if row['label'] == 1),
        'query_count': len({row['query_id'] for row in examples}),
    }


def macro_summary(datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for feature in FEATURES:
        rows = [
            payload['feature_summary'][feature]
            for payload in datasets.values()
            if feature in payload.get('feature_summary', {})
        ]
        summary[feature] = {}
        for key in ('global_auc', 'query_macro_auc', 'query_pair_auc'):
            values = [
                row[key]
                for row in rows
                if row.get(key) is not None
            ]
            summary[feature][key] = (
                sum(values) / len(values) if values else None
            )
    return summary


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M620 / Atom-Interaction Separability Audit',
        '',
        'Status: diagnostic completed; no scorer trained.',
        '',
        '## Macro Feature AUC',
        '',
        '| Feature | Global AUC | Query-pair AUC | Query-macro AUC |',
        '| --- | ---: | ---: | ---: |',
    ]
    macro = payload['macro_feature_summary']
    ordered = sorted(
        FEATURES,
        key=lambda feature: (
            -1.0 if macro[feature]['query_pair_auc'] is None
            else -macro[feature]['query_pair_auc']
        ),
    )
    for feature in ordered:
        row = macro[feature]
        lines.append(
            f"| `{feature}` | {format_float(row['global_auc'])} | "
            f"{format_float(row['query_pair_auc'])} | "
            f"{format_float(row['query_macro_auc'])} |"
        )

    lines.extend([
        '',
        '## Dataset Counts',
        '',
        '| Dataset | Queries | Positives | Blockers | Missing atoms |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in sorted(payload['datasets'].items()):
        lines.append(
            f"| `{dataset}` | {row['query_count']} | "
            f"{row['positive_count']} | {row['negative_count']} | "
            f"{row['missing_atom_examples']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def format_float(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.6f}'


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or output_root / 'm620_atom_interaction_separability.json'
    )
    output_md = (
        args.output_md
        or output_root / 'm620_atom_interaction_separability.md'
    )
    datasets = {}
    for gap_path in gap_paths(args.gap_root):
        dataset = dataset_from_gap_path(gap_path)
        atom_dataset_root = args.atom_root / dataset
        if not atom_dataset_root.exists():
            continue
        datasets[dataset] = process_dataset(
            args=args,
            dataset=dataset,
            gap_path=gap_path,
        )
    payload = {
        'config': {
            'atom_root': str(args.atom_root),
            'blocker_rank_min': args.blocker_rank_min,
            'gap_root': str(args.gap_root),
            'max_examples_per_class_per_query': (
                args.max_examples_per_class_per_query
            ),
            'top_k': args.top_k,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'features': list(FEATURES),
        'macro_feature_summary': macro_summary(datasets),
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'dataset_count': len(payload['datasets']),
        'output_root': str(args.output_root),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
