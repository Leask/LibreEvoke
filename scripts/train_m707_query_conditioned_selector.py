#!/usr/bin/env python3
"""Train a query-conditioned selector for M704 target recovery.

M706 showed that the M705 pointwise selector fails because it does not recover
enough visible target atoms inside the budget. M707 keeps the same first-stage
constraints, but changes the selector interface:

* features are normalized within each query candidate set;
* a target model is trained separately from a negative-only risk model;
* selection ranks atoms by target probability minus risk probability.

This script audits target coverage before any expensive native reranking.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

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
from train_m705_budgeted_set_selector import atom_feature_vector
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m707_query_conditioned_selector_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    risk_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M707 query-conditioned selector.',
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
    parser.add_argument('--risk-weights', default='0,0.25,0.5,1')
    parser.add_argument('--max-atom-train-rows', type=int, default=0)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for budget in parse_ints(args.budgets):
        for risk_weight in parse_floats(args.risk_weights):
            result.append(Variant(
                budget=budget,
                name=f'qcond_b{budget}_rw{risk_weight:g}',
                risk_weight=risk_weight,
            ))
    return result


def raw_matrix(entry: QueryEntry) -> np.ndarray:
    if not entry.candidate_rows:
        return np.empty((0, 0), dtype=np.float64)
    matrix = np.asarray([
        atom_feature_vector(row, rank)
        for rank, row in enumerate(entry.candidate_rows, start=1)
    ], dtype=np.float64)
    return np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)


def descending_percentiles(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    rows, cols = matrix.shape
    if rows == 1:
        return np.ones_like(matrix)
    result = np.empty_like(matrix)
    for col in range(cols):
        order = np.argsort(-matrix[:, col], kind='mergesort')
        ranks = np.empty(rows, dtype=np.float64)
        ranks[order] = np.arange(rows, dtype=np.float64)
        result[:, col] = 1.0 - ranks / float(rows - 1)
    return result


def conditioned_matrix(entry: QueryEntry) -> np.ndarray:
    matrix = raw_matrix(entry)
    if matrix.size == 0:
        return matrix
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std = np.where(std < 1.0e-9, 1.0, std)
    z_score = (matrix - mean) / std
    percentiles = descending_percentiles(matrix)
    query_stats = np.repeat(
        np.asarray([[
            float(len(entry.query.atom_ids)),
            float(np.linalg.norm(entry.query.atom_impacts)),
            float(matrix.shape[0]),
        ]], dtype=np.float64),
        matrix.shape[0],
        axis=0,
    )
    return np.hstack([matrix, z_score, percentiles, query_stats])


def entry_labels(entry: QueryEntry) -> tuple[np.ndarray, np.ndarray]:
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    target = []
    risk = []
    for row in entry.candidate_rows:
        atom_id = int(row['atom_id'])
        target.append(1 if atom_id in target_atoms else 0)
        risk.append(1 if atom_id in negative_only else 0)
    return (
        np.asarray(target, dtype=np.int64),
        np.asarray(risk, dtype=np.int64),
    )


def training_arrays(
    entries: list[QueryEntry],
    *,
    max_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    target_labels = []
    risk_labels = []
    for entry in entries:
        if entry.split != 'train':
            continue
        matrix = conditioned_matrix(entry)
        if matrix.size == 0:
            continue
        target, risk = entry_labels(entry)
        matrices.append(matrix)
        target_labels.append(target)
        risk_labels.append(risk)
    matrix = np.vstack(matrices)
    target = np.concatenate(target_labels)
    risk = np.concatenate(risk_labels)
    if max_rows > 0 and matrix.shape[0] > max_rows:
        rng = np.random.default_rng(7071)
        keep = set(np.flatnonzero(target == 1))
        keep.update(int(idx) for idx in np.flatnonzero(risk == 1))
        required = np.asarray(sorted(keep), dtype=np.int64)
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
        target = target[selected]
        risk = risk[selected]
    return matrix, target, risk


def fit_classifier(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
) -> tuple[HistGradientBoostingClassifier, np.ndarray]:
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    positive_weight = share(negatives, max(1, positives))
    sample_weight = np.where(labels == 1, positive_weight, 1.0)
    model = HistGradientBoostingClassifier(
        l2_regularization=0.02,
        learning_rate=0.05,
        max_iter=240,
        max_leaf_nodes=31,
        random_state=seed,
    )
    model.fit(matrix, labels, sample_weight=sample_weight)
    scores = model.predict_proba(matrix)[:, 1]
    return model, scores


def train_models(
    entries: list[QueryEntry],
    *,
    max_rows: int,
) -> tuple[Any, Any, dict[str, Any]]:
    matrix, target, risk = training_arrays(entries, max_rows=max_rows)
    target_model, target_scores = fit_classifier(matrix, target, seed=7071)
    risk_model, risk_scores = fit_classifier(matrix, risk, seed=7072)
    return target_model, risk_model, {
        'negative_rows': int((target == 0).sum()),
        'positive_rows': int((target == 1).sum()),
        'positive_share': share(int((target == 1).sum()), target.shape[0]),
        'risk_positive_rows': int((risk == 1).sum()),
        'risk_positive_share': share(int((risk == 1).sum()), risk.shape[0]),
        'risk_auc': safe_auc(risk, risk_scores),
        'row_count': int(matrix.shape[0]),
        'target_auc': safe_auc(target, target_scores),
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


def predict_rows(
    *,
    entry: QueryEntry,
    risk_model: Any,
    target_model: Any,
) -> list[dict[str, Any]]:
    matrix = conditioned_matrix(entry)
    if matrix.size == 0:
        return []
    target_scores = target_model.predict_proba(matrix)[:, 1]
    risk_scores = risk_model.predict_proba(matrix)[:, 1]
    scored = []
    for row, target_score, risk_score in zip(
        entry.candidate_rows,
        target_scores,
        risk_scores,
        strict=False,
    ):
        current = dict(row)
        current['learned_probability'] = float(target_score)
        current['risk_probability'] = float(risk_score)
        scored.append(current)
    return scored


def rank_rows(
    *,
    predicted_rows: list[dict[str, Any]],
    variant: Variant,
) -> list[dict[str, Any]]:
    scored = []
    for row in predicted_rows:
        current = dict(row)
        score = (
            float(current['learned_probability'])
            - variant.risk_weight * float(current['risk_probability'])
        )
        current['selection_score'] = score
        scored.append(current)
    scored.sort(key=lambda row: (
        -float(row['selection_score']),
        -float(row['learned_probability']),
        float(row['risk_probability']),
        int(row['atom_id']),
    ))
    return scored


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    target_model, risk_model, model_stats = train_models(
        entries,
        max_rows=args.max_atom_train_rows,
    )
    variant_rows = variants(args)
    counters = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    for entry in entries:
        oracle = oracle_rows(entry)
        split_bucket = 'train' if entry.split == 'train' else 'eval'
        predicted_rows = predict_rows(
            entry=entry,
            risk_model=risk_model,
            target_model=target_model,
        )
        for variant in variant_rows:
            scored = rank_rows(
                predicted_rows=predicted_rows,
                variant=variant,
            )
            selected = scored[:variant.budget]
            oracle_selected = oracle[:variant.budget]
            for bucket in ('all', split_bucket):
                add_bucket(
                    counters[bucket],
                    budget=variant.budget,
                    entry=entry,
                    learned_rows=selected,
                    oracle_selected=oracle_selected,
                    scored_rows=scored,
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
            'risk_weights': list(parse_floats(args.risk_weights)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm707_query_conditioned_selector_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def best_rows(rows: dict[str, Any], limit: int = 12) -> list[tuple[str, Any]]:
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
            f'M707 recovers enough target coverage for native canary: {name} '
            f"learned target recall {row['learned_target_recall']:.6f}, "
            f"oracle {row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
            f"negative-only {row['learned_negative_only_share']:.6f}."
        )
    return (
        f'M707 does not yet recover the M704 target set. Best {name} has '
        f"learned target recall {row['learned_target_recall']:.6f} vs oracle "
        f"{row['oracle_target_recall']:.6f}, gap {gap:.6f}, "
        f"negative-only {row['learned_negative_only_share']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M707 Query-Conditioned Selector',
        '',
        (
            'M707 adds per-query normalization and a separate negative-only '
            'risk model to the M705 selector. This report audits target '
            'coverage before native reranking.'
        ),
        '',
        '## Model Stats',
        '',
        '| Rows | Positives | Positive share | Target AUC | Risk positives | Risk share | Risk AUC |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {payload['model_stats']['row_count']} | "
            f"{payload['model_stats']['positive_rows']} | "
            f"{payload['model_stats']['positive_share']:.6f} | "
            f"{payload['model_stats']['target_auc']:.6f} | "
            f"{payload['model_stats']['risk_positive_rows']} | "
            f"{payload['model_stats']['risk_positive_share']:.6f} | "
            f"{payload['model_stats']['risk_auc']:.6f} |"
        ),
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
            '| Variant | Budget | Target visibility | Learned target recall | '
            'Oracle target recall | Learned negative-only | Oracle overlap |',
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
    output_json = args.output_json or args.output_root / 'm707_summary.json'
    output_md = args.output_md or args.output_root / 'm707_report.md'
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
