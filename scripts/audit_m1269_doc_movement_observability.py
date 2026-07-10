#!/usr/bin/env python3
"""M1269 doc/rank movement observability for safe-mix false positives.

M1268 showed that source-geometry features over-select nonraw mixes on hard
rows.  M1269 inspects the native document movements caused by predicted or
oracle nonraw mixes to see whether false-positive nonraw choices are separable
from useful nonraw choices.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1265_uniform_blend_observability import auc_score
from audit_m1265_uniform_blend_observability import selected_geometry
from audit_m1267_anchor_oracle_capacity import choose_safe_if_better_than_raw
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from replay_m1225_cub_specific_atom_native import generated_query
from replay_m1250_low_action_reserve_native import all_ranked_predictions
from replay_m1266_raw_uniform_interpolation import blend_predictions
from replay_m1266_raw_uniform_interpolation import parse_mixes
from replay_m1266_raw_uniform_interpolation import variant_name
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from train_m1268_safe_mix_calibrator_smoke import lodo_predictions

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1269_doc_movement_observability_v1')
DEFAULT_DATASETS = 'cqadupstack,scidocs,webis-touche2020'
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit doc/rank movement observability for safe-mix choices.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--mixes', default='0,0.25,0.5,0.75,1.0')
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def maybe_mean(values: list[float], default: float = 1001.0) -> float:
    return mean(values) if values else default


def top_docs(rows: list[dict[str, Any]], k: int) -> list[str]:
    return [str(row['doc_id']) for row in baseline_order(rows)[:k]]


def row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row['doc_id']): row for row in baseline_order(rows)}


def rank_value(row: dict[str, Any] | None, key: str, default: float = 1001.0) -> float:
    if row is None:
        return default
    value = row.get(key)
    if value is None:
        return default
    return float(value)


def numeric_value(row: dict[str, Any] | None, key: str) -> float:
    if row is None:
        return 0.0
    value = row.get(key)
    if value is None:
        return 0.0
    return float(value)


def movement_features(
    *,
    candidate_rows: list[dict[str, Any]],
    qrels: dict[str, Any],
    raw_rows: list[dict[str, Any]],
) -> dict[str, float]:
    raw_top100 = top_docs(raw_rows, 100)
    candidate_top100 = top_docs(candidate_rows, 100)
    raw_top20 = set(raw_top100[:20])
    candidate_top20 = set(candidate_top100[:20])
    raw_set = set(raw_top100)
    candidate_set = set(candidate_top100)
    entrants = sorted(candidate_set - raw_set)
    exits = sorted(raw_set - candidate_set)
    shared = sorted(raw_set & candidate_set)
    raw_by_doc = row_map(raw_rows)
    candidate_by_doc = row_map(candidate_rows)
    rel_docs = {str(doc_id) for doc_id in qrels}
    entrant_rows = [candidate_by_doc[doc_id] for doc_id in entrants]
    exit_rows = [raw_by_doc[doc_id] for doc_id in exits]
    shared_rank_delta = [
        rank_value(raw_by_doc.get(doc_id), 'fused_rank')
        - rank_value(candidate_by_doc.get(doc_id), 'fused_rank')
        for doc_id in shared
    ]
    entrant_bm25_present = [
        1.0 if row.get('bm25_rank') is not None else 0.0
        for row in entrant_rows
    ]
    entrant_p1_present = [
        1.0 if row.get('p1_rank') is not None else 0.0
        for row in entrant_rows
    ]
    exit_bm25_present = [
        1.0 if row.get('bm25_rank') is not None else 0.0
        for row in exit_rows
    ]
    exit_p1_present = [
        1.0 if row.get('p1_rank') is not None else 0.0
        for row in exit_rows
    ]
    rel_entrants = len(rel_docs & set(entrants))
    rel_exits = len(rel_docs & set(exits))
    return {
        'candidate_top20_changed': float(len(raw_top20 ^ candidate_top20)),
        'entrant_bm25_present_rate': mean(entrant_bm25_present),
        'entrant_bm25_rank_mean': maybe_mean([
            rank_value(row, 'bm25_rank') for row in entrant_rows
            if row.get('bm25_rank') is not None
        ]),
        'entrant_count': float(len(entrants)),
        'entrant_fused_rank_mean': maybe_mean([
            rank_value(row, 'fused_rank') for row in entrant_rows
        ]),
        'entrant_fused_score_mean': mean([
            numeric_value(row, 'fused_score') for row in entrant_rows
        ]),
        'entrant_p1_present_rate': mean(entrant_p1_present),
        'entrant_p1_rank_mean': maybe_mean([
            rank_value(row, 'p1_rank') for row in entrant_rows
            if row.get('p1_rank') is not None
        ]),
        'entrant_source_count_mean': mean([
            numeric_value(row, 'source_count') for row in entrant_rows
        ]),
        'exit_bm25_present_rate': mean(exit_bm25_present),
        'exit_bm25_rank_mean': maybe_mean([
            rank_value(row, 'bm25_rank') for row in exit_rows
            if row.get('bm25_rank') is not None
        ]),
        'exit_count': float(len(exits)),
        'exit_fused_rank_mean': maybe_mean([
            rank_value(row, 'fused_rank') for row in exit_rows
        ]),
        'exit_fused_score_mean': mean([
            numeric_value(row, 'fused_score') for row in exit_rows
        ]),
        'exit_p1_present_rate': mean(exit_p1_present),
        'exit_p1_rank_mean': maybe_mean([
            rank_value(row, 'p1_rank') for row in exit_rows
            if row.get('p1_rank') is not None
        ]),
        'exit_source_count_mean': mean([
            numeric_value(row, 'source_count') for row in exit_rows
        ]),
        'net_relevant_top100': float(rel_entrants - rel_exits),
        'rank_down_count': float(sum(1 for delta in shared_rank_delta if delta < 0)),
        'rank_up_count': float(sum(1 for delta in shared_rank_delta if delta > 0)),
        'relevant_entrant_count': float(rel_entrants),
        'relevant_exit_count': float(rel_exits),
        'shared_abs_rank_delta_mean': mean([
            abs(delta) for delta in shared_rank_delta
        ]),
        'shared_count': float(len(shared)),
    }


def docs_and_metrics(
    conn: psycopg.Connection[Any],
    *,
    example: dict[str, Any],
    selected: list[tuple[int, float, float]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if not selected:
        rows = query_native_hybrid_feature_rows(
            conn,
            args=example['context']['eval_args'],
            doc_ord_map_table=example['doc_ord_map_table'],
            query=example['context']['query'],
        )
    else:
        query = generated_query(
            example['context']['query'],
            selected,
            scale=1.0,
        )
        rows = query_native_hybrid_feature_rows(
            conn,
            args=example['context']['eval_args'],
            doc_ord_map_table=example['doc_ord_map_table'],
            query=query,
        )
    docs = [str(row['doc_id']) for row in baseline_order(rows)]
    return rows, metrics_for_query(
        docs,
        example['context']['qrels'],
        candidate_k=1000,
    )


def build_records(
    args: argparse.Namespace,
    mixes: list[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    records = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        for heldout in datasets:
            train_atoms = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] != heldout
                for row in dataset_row['atom_rows']
            ]
            test_examples = [
                row
                for dataset_row in dataset_rows
                if dataset_row['dataset'] == heldout
                for row in dataset_row['examples']
            ]
            contrast = atom_contrast(train_atoms)
            allowed = allowed_atoms(contrast)
            for example in test_examples:
                key = f'{example["dataset"]}:{example["query_id"]}'
                selected = all_ranked_predictions(example, allowed)[:8]
                raw_rows, raw_metrics = docs_and_metrics(
                    conn,
                    example=example,
                    selected=blend_predictions(selected, mix=0.0),
                )
                variants = {
                    variant_name(0.0): {
                        'metrics': raw_metrics,
                        'movement_features': {},
                    },
                }
                for mix in mixes:
                    if mix == 0.0:
                        continue
                    rows, metrics = docs_and_metrics(
                        conn,
                        example=example,
                        selected=blend_predictions(selected, mix=mix),
                    )
                    variants[variant_name(mix)] = {
                        'metrics': metrics,
                        'movement_features': movement_features(
                            candidate_rows=rows,
                            qrels=example['context']['qrels'],
                            raw_rows=raw_rows,
                        ),
                    }
                records.append({
                    'baseline_metrics': example['baseline_metrics'],
                    'dataset': example['dataset'],
                    'features': selected_geometry(selected, contrast),
                    'query_id': key,
                    'variants': variants,
                })
    return dataset_rows, records


def metric_score(
    reference: dict[str, float],
    metrics: dict[str, float],
) -> float:
    return sum(float(metrics[key]) - float(reference[key]) for key in METRIC_KEYS)


def class_rows(
    records: list[dict[str, Any]],
    labels: dict[str, str],
    predictions: dict[str, str],
    raw_variant: str,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        label = labels[record['query_id']]
        prediction = predictions[record['query_id']]
        if label == raw_variant and prediction == raw_variant:
            group = 'true_raw'
            variant = raw_variant
        elif label != raw_variant and prediction == label:
            group = 'true_nonraw'
            variant = label
        elif label == raw_variant and prediction != raw_variant:
            group = 'false_positive_nonraw'
            variant = prediction
        elif label != raw_variant and prediction == raw_variant:
            group = 'missed_nonraw'
            variant = label
        else:
            group = 'wrong_nonraw'
            variant = prediction
        if variant == raw_variant:
            movement = {}
        else:
            movement = record['variants'][variant]['movement_features']
        raw_metrics = record['variants'][raw_variant]['metrics']
        chosen_metrics = record['variants'][variant]['metrics']
        rows.append({
            'dataset': record['dataset'],
            'group': group,
            'label': label,
            'movement_features': movement,
            'prediction': prediction,
            'query_id': record['query_id'],
            'score_delta_vs_raw': metric_score(raw_metrics, chosen_metrics),
        })
    return rows


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'count': 0}
    feature_names = sorted({
        feature
        for row in rows
        for feature in row['movement_features']
        if not feature.startswith('relevant_')
        and feature != 'net_relevant_top100'
    })
    qrels_names = (
        'net_relevant_top100',
        'relevant_entrant_count',
        'relevant_exit_count',
    )
    return {
        'count': len(rows),
        'feature_means': {
            feature: mean([
                float(row['movement_features'].get(feature, 0.0))
                for row in rows
            ])
            for feature in feature_names
        },
        'mean_score_delta_vs_raw': mean([
            float(row['score_delta_vs_raw']) for row in rows
        ]),
        'qrels_only_means': {
            feature: mean([
                float(row['movement_features'].get(feature, 0.0))
                for row in rows
            ])
            for feature in qrels_names
        },
    }


def separability(
    rows: list[dict[str, Any]],
    *,
    negative_group: str,
    positive_group: str,
) -> list[dict[str, Any]]:
    selected = [
        row for row in rows
        if row['group'] in (negative_group, positive_group)
    ]
    feature_names = sorted({
        feature
        for row in selected
        for feature in row['movement_features']
        if not feature.startswith('relevant_')
        and feature != 'net_relevant_top100'
    })
    out = []
    for feature in feature_names:
        values = []
        positives = []
        negatives = []
        for row in selected:
            label = int(row['group'] == positive_group)
            value = float(row['movement_features'].get(feature, 0.0))
            values.append((value, label))
            if label:
                positives.append(value)
            else:
                negatives.append(value)
        auc = auc_score(values)
        out.append({
            'auc': auc,
            'feature': feature,
            'negative_mean': mean(negatives),
            'oriented_auc': max(auc, 1.0 - auc),
            'positive_mean': mean(positives),
        })
    return sorted(out, key=lambda row: row['oriented_auc'], reverse=True)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1269 Doc Movement Observability',
        '',
        'M1269 audits whether native doc/rank movement features separate',
        'safe-oracle nonraw choices from learned false-positive nonraw choices.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        '',
        '## Group Summary',
        '',
        '| Group | Count | MeanScoreVsRaw | RelevantEntrants | RelevantExits | NetRelevant | Entrants | Exits | Top20Changed |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for group, row in payload['groups'].items():
        if not row.get('count'):
            continue
        qrels = row['qrels_only_means']
        features = row['feature_means']
        lines.append(
            f'| `{group}` | {row["count"]} | '
            f'{row["mean_score_delta_vs_raw"]:.6f} | '
            f'{qrels["relevant_entrant_count"]:.3f} | '
            f'{qrels["relevant_exit_count"]:.3f} | '
            f'{qrels["net_relevant_top100"]:.3f} | '
            f'{features.get("entrant_count", 0.0):.3f} | '
            f'{features.get("exit_count", 0.0):.3f} | '
            f'{features.get("candidate_top20_changed", 0.0):.3f} |'
        )
    lines.extend([
        '',
        '## False Positive vs True Nonraw Separability',
        '',
        '| Feature | OrientedAUC | AUC | TrueNonrawMean | FalsePositiveMean |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['true_nonraw_vs_false_positive'][:12]:
        lines.append(
            f'| `{row["feature"]}` | {row["oriented_auc"]:.4f} | '
            f'{row["auc"]:.4f} | {row["positive_mean"]:.6f} | '
            f'{row["negative_mean"]:.6f} |'
        )
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['true_nonraw_vs_false_positive']
    best_auc = rows[0]['oriented_auc'] if rows else 0.5
    groups = payload['groups']
    false_count = groups.get('false_positive_nonraw', {}).get('count', 0)
    true_count = groups.get('true_nonraw', {}).get('count', 0)
    if false_count == 0 or true_count == 0:
        return (
            'The smoke did not produce enough true/false nonraw examples for a '
            'stable movement audit.'
        )
    if best_auc < 0.70:
        return (
            'Doc/rank movement features still do not clearly separate useful '
            'nonraw choices from false positives.  Do not train another '
            'selector on this feature family.'
        )
    return (
        'Doc/rank movement has a visible separation signal.  The next step can '
        'train an abstain-first nonraw detector using these movement features.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    mixes = parse_mixes(args.mixes)
    raw_variant = variant_name(0.0)
    _dataset_rows, records = build_records(args, mixes)
    variants = [variant_name(mix) for mix in mixes]
    labels = {
        record['query_id']: choose_safe_if_better_than_raw(
            record,
            variants,
            raw_variant,
        )
        for record in records
    }
    feature_names = sorted(records[0]['features'])
    predictions, folds = lodo_predictions(records, labels, feature_names)
    classified = class_rows(records, labels, predictions, raw_variant)
    groups = {
        group: summarize_group([
            row for row in classified if row['group'] == group
        ])
        for group in sorted({row['group'] for row in classified})
    }
    output_json = args.output_json or (
        args.output_root / 'm1269_doc_movement_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1269_doc_movement_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': parse_csv(args.datasets),
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'groups': groups,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': len(records),
        'schema': 'm1269_doc_movement_observability_v1',
        'true_nonraw_vs_false_positive': separability(
            classified,
            negative_group='false_positive_nonraw',
            positive_group='true_nonraw',
        ),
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
        'groups': payload['groups'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'top_separability': payload['true_nonraw_vs_false_positive'][:8],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
