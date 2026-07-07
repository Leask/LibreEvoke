#!/usr/bin/env python3
"""Distill the M704 oracle atom order into a trainable selector.

M708 showed that simple feature orderings cannot recover M704 target atoms.
M709 changes the supervision: instead of target/non-target classification, it
trains a regressor to predict the safe-fill oracle order score. This tests
whether a listwise/order target is enough before changing the input
representation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m706_budgeted_selector_failure import add_bucket
from audit_m706_budgeted_selector_failure import oracle_rows
from audit_m706_budgeted_selector_failure import summarize_counter
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset
from train_m707_query_conditioned_selector import conditioned_matrix
from train_m707_query_conditioned_selector import raw_matrix


DEFAULT_OUTPUT_ROOT = Path('runs/m709_oracle_order_distiller_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    representation: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M709 oracle-order distiller.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budgets', default='24,48,96,192,384')
    parser.add_argument('--representations', default='raw,conditioned')
    parser.add_argument('--max-atom-train-rows', type=int, default=0)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for representation in parse_csv(args.representations):
        for budget in parse_ints(args.budgets):
            result.append(Variant(
                budget=budget,
                name=f'order_{representation}_b{budget}',
                representation=representation,
            ))
    return result


def matrix_for(entry: QueryEntry, representation: str) -> np.ndarray:
    if representation == 'raw':
        return raw_matrix(entry)
    if representation == 'conditioned':
        return conditioned_matrix(entry)
    raise ValueError(f'unknown representation: {representation}')


def oracle_rank_map(entry: QueryEntry) -> dict[int, int]:
    result = {}
    for rank, row in enumerate(oracle_rows(entry), start=1):
        result[int(row['atom_id'])] = rank
    return result


def labels_for(entry: QueryEntry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rank_by_atom = oracle_rank_map(entry)
    scores = []
    target = []
    weights = []
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    candidate_count = max(1, len(entry.candidate_rows))
    for row in entry.candidate_rows:
        atom_id = int(row['atom_id'])
        is_target = atom_id in target_atoms
        is_risk = atom_id in negative_only
        target.append(1 if is_target else 0)
        if is_target:
            rank = rank_by_atom.get(atom_id, candidate_count)
            impact = abs(float(entry.target_impacts.get(atom_id, 0.0)))
            rank_bonus = 1.0 / math.log2(float(rank) + 2.0)
            score = 1.0 + rank_bonus + min(1.0, impact)
            weight = 8.0
        elif is_risk:
            score = -0.25
            weight = 2.0
        else:
            score = 0.0
            weight = 1.0
        scores.append(score)
        weights.append(weight)
    return (
        np.asarray(scores, dtype=np.float64),
        np.asarray(target, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
    )


def training_arrays(
    entries: list[QueryEntry],
    *,
    max_rows: int,
    representation: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    labels = []
    target_labels = []
    weights = []
    for entry in entries:
        if entry.split != 'train':
            continue
        matrix = matrix_for(entry, representation)
        if matrix.size == 0:
            continue
        score, target, weight = labels_for(entry)
        matrices.append(matrix)
        labels.append(score)
        target_labels.append(target)
        weights.append(weight)
    matrix = np.vstack(matrices)
    label = np.concatenate(labels)
    target = np.concatenate(target_labels)
    weight = np.concatenate(weights)
    if max_rows > 0 and matrix.shape[0] > max_rows:
        rng = np.random.default_rng(7091)
        required = np.flatnonzero((target == 1) | (label < 0.0))
        remaining = np.setdiff1d(
            np.arange(matrix.shape[0], dtype=np.int64),
            required,
            assume_unique=False,
        )
        extra_budget = max(0, max_rows - required.shape[0])
        extra = rng.choice(
            remaining,
            size=min(extra_budget, remaining.shape[0]),
            replace=False,
        )
        selected = np.concatenate([required, extra])
        rng.shuffle(selected)
        matrix = matrix[selected]
        label = label[selected]
        target = target[selected]
        weight = weight[selected]
    return matrix, label, target, weight


def fit_model(
    entries: list[QueryEntry],
    *,
    max_rows: int,
    representation: str,
) -> tuple[Any, dict[str, Any]]:
    matrix, label, target, weight = training_arrays(
        entries,
        max_rows=max_rows,
        representation=representation,
    )
    model = HistGradientBoostingRegressor(
        l2_regularization=0.02,
        learning_rate=0.05,
        max_iter=180,
        max_leaf_nodes=31,
        random_state=7091,
    )
    model.fit(matrix, label, sample_weight=weight)
    prediction = model.predict(matrix)
    return model, {
        'label_mae': float(np.mean(np.abs(prediction - label))),
        'row_count': int(matrix.shape[0]),
        'target_auc': safe_auc(target, prediction),
        'target_positive_rows': int((target == 1).sum()),
        'target_positive_share': share(int((target == 1).sum()), target.shape[0]),
    }


def collect_entries(args: argparse.Namespace) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
    return entries


def rank_rows(
    *,
    entry: QueryEntry,
    model: Any,
    representation: str,
) -> list[dict[str, Any]]:
    matrix = matrix_for(entry, representation)
    if matrix.size == 0:
        return []
    predictions = model.predict(matrix)
    rows = []
    for row, prediction in zip(entry.candidate_rows, predictions, strict=False):
        current = dict(row)
        current['oracle_order_prediction'] = float(prediction)
        rows.append(current)
    rows.sort(key=lambda row: (
        -float(row['oracle_order_prediction']),
        int(row['atom_id']),
    ))
    return rows


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    models = {}
    model_stats = {}
    for representation in parse_csv(args.representations):
        model, stats = fit_model(
            entries,
            max_rows=args.max_atom_train_rows,
            representation=representation,
        )
        models[representation] = model
        model_stats[representation] = stats
    variant_rows = variants(args)
    counters = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    for entry in entries:
        oracle = oracle_rows(entry)
        split_bucket = 'train' if entry.split == 'train' else 'eval'
        ranked_by_representation = {
            representation: rank_rows(
                entry=entry,
                model=models[representation],
                representation=representation,
            )
            for representation in parse_csv(args.representations)
        }
        for variant in variant_rows:
            ranked = ranked_by_representation[variant.representation]
            selected = ranked[:variant.budget]
            oracle_selected = oracle[:variant.budget]
            for bucket in ('all', split_bucket):
                add_bucket(
                    counters[bucket],
                    budget=variant.budget,
                    entry=entry,
                    learned_rows=selected,
                    oracle_selected=oracle_selected,
                    scored_rows=ranked,
                )
    surfaces = {
        surface: {
            variant.name: summarize_counter(counter, variant.budget)
            for variant in variant_rows
        }
        for surface, counter in counters.items()
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_atom_train_rows': args.max_atom_train_rows,
            'representations': parse_csv(args.representations),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm709_oracle_order_distiller_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def best_rows(rows: dict[str, Any], limit: int = 14) -> list[tuple[str, Any]]:
    return sorted(
        rows.items(),
        key=lambda item: (
            -float(item[1]['learned_target_recall']),
            float(item[1]['learned_negative_only_share']),
            -float(item[1]['learned_oracle_overlap_share']),
            item[0],
        ),
    )[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    gap = row['oracle_target_recall'] - row['learned_target_recall']
    if row['learned_target_recall'] >= 0.85 and gap <= 0.15:
        return (
            f'M709 order distillation recovers enough target coverage for '
            f"native canary: {name} target recall "
            f"{row['learned_target_recall']:.6f}, oracle "
            f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
            f"negative-only {row['learned_negative_only_share']:.6f}."
        )
    return (
        f'M709 order distillation does not recover M704 target coverage. '
        f"Best {name} has target recall "
        f"{row['learned_target_recall']:.6f} vs oracle "
        f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
        f"negative-only {row['learned_negative_only_share']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M709 Oracle-Order Distiller',
        '',
        (
            'M709 trains regressors to reproduce the M704 safe-fill oracle '
            'order. This tests listwise/order supervision before native '
            'reranking.'
        ),
        '',
        '## Model Stats',
        '',
        '| Representation | Rows | Target positives | Positive share | Target AUC | Label MAE |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for representation, stats in payload['model_stats'].items():
        lines.append(
            f"| `{representation}` | {stats['row_count']} | "
            f"{stats['target_positive_rows']} | "
            f"{stats['target_positive_share']:.6f} | "
            f"{stats['target_auc']:.6f} | "
            f"{stats['label_mae']:.6f} |"
        )
    lines.append('')
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Variant | Budget | Target visibility | Target recall | '
            'Oracle target recall | Negative-only | Oracle overlap |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_rows(payload['surfaces'][surface], limit=16):
            lines.append(
                f"| `{name}` | {row['budget']} | "
                f"{row['target_visibility_share']:.6f} | "
                f"{row['learned_target_recall']:.6f} | "
                f"{row['oracle_target_recall']:.6f} | "
                f"{row['learned_negative_only_share']:.6f} | "
                f"{row['learned_oracle_overlap_share']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    payload = evaluate(args)
    output_json = args.output_json or args.output_root / 'm709_summary.json'
    output_md = args.output_md or args.output_root / 'm709_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'model_stats': payload['model_stats'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
