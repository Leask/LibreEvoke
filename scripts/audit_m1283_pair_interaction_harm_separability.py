#!/usr/bin/env python3
"""Audit M721b pair-interaction harm separability.

M721b/M722 showed real support-safe movement on the correct P1.3 native
surface, but M722 also introduced small NDCG/MAP/MRR losses.  M1283 asks the
route-control question before any more training:

Can the M721b safe-gain queries be separated from tradeoff/harm queries using
query-time source features from the selected pair-interaction atoms?
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m720_pair_interaction_native_replay as m720
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m719_pair_interaction_features import PAIR_FEATURE_NAMES
from run_m674_native_bm25_rescue_sweep import DATASETS


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1283_pair_interaction_harm_separability_v1',
)
DEFAULT_M722_ROOT = Path(
    'runs/m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1',
)
DEFAULT_QUERY_ATOMS_ROOT = Path(
    'runs/m608_p1p3_signed_dot_query_atoms_shared15_v1',
)
DEFAULT_TRAINING_ROWS = Path(
    'runs/m721_dense_boundary_training_rows_shared15_v1/'
    'm653_dense_boundary_training_rows.jsonl',
)

RANK_METRICS = ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
GAIN_METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M721b selected-source harm separability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_TRAINING_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--m722-root', type=Path, default=DEFAULT_M722_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--semantic-backend', choices=('model', 'postings', 'table'),
                        default='postings')
    parser.add_argument('--doc-atom-table-template',
                        default='ii42_p1p3.{suffix}_p1_a000_atoms')
    parser.add_argument('--index-regclass-template',
                        default='{base_schema}.docs_{suffix}_p1_a000_idx')
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument('--score-name', default='pair_hgb_rp1')
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--scale', type=float, default=0.02)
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
    parser.add_argument('--max-atom-candidates-per-query', type=int,
                        default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def stdev(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    keys = set(candidate) | set(baseline)
    return {
        key: finite(candidate.get(key)) - finite(baseline.get(key))
        for key in keys
    }


def classify_delta(delta: dict[str, float], eps: float = 1.0e-12) -> str:
    rank_harm = any(delta.get(name, 0.0) < -eps for name in RANK_METRICS)
    retrieval_gain = any(delta.get(name, 0.0) > eps for name in GAIN_METRICS)
    if retrieval_gain and not rank_harm:
        return 'safe_gain'
    if retrieval_gain and rank_harm:
        return 'tradeoff'
    if rank_harm:
        return 'rank_harm'
    return 'neutral'


def load_m722_outcomes(
    *,
    datasets: list[str],
    root: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    outcomes = {}
    for dataset in datasets:
        path = root / 'datasets' / f'{dataset}.json'
        payload = json.loads(path.read_text(encoding='utf-8'))
        baseline = {
            row['query_id']: row['metrics']
            for row in payload['query_rows']['P1.3']
        }
        candidate = {
            row['query_id']: row['metrics']
            for row in payload['query_rows']['M721b']
        }
        for query_id, base_metrics in baseline.items():
            if query_id not in candidate:
                continue
            delta = metric_delta(candidate[query_id], base_metrics)
            outcomes[(dataset, query_id)] = {
                'class': classify_delta(delta),
                'delta': delta,
            }
    return outcomes


def selected_records(
    *,
    entry: Any,
    records: list[dict[str, Any]],
    variant: m720.Variant,
) -> list[dict[str, Any]]:
    candidates = m720.candidate_by_atom(entry)
    ordered = sorted(
        records,
        key=lambda row: (
            -finite(row['scores'][variant.score_name]),
            int(row['rank']),
            int(row['atom_id']),
        ),
    )
    selected = []
    seen = set()
    for row in ordered:
        atom_id = int(row['atom_id'])
        if atom_id in seen or atom_id not in candidates:
            continue
        enriched = dict(row)
        enriched['candidate'] = candidates[atom_id]
        selected.append(enriched)
        seen.add(atom_id)
        if len(selected) >= variant.budget:
            break
    return selected


def add_basic_stats(
    features: dict[str, float],
    prefix: str,
    values: list[float],
) -> None:
    if not values:
        features[f'{prefix}_mean'] = 0.0
        features[f'{prefix}_max'] = 0.0
        features[f'{prefix}_min'] = 0.0
        features[f'{prefix}_sum'] = 0.0
        features[f'{prefix}_std'] = 0.0
        return
    features[f'{prefix}_mean'] = mean(values)
    features[f'{prefix}_max'] = max(values)
    features[f'{prefix}_min'] = min(values)
    features[f'{prefix}_sum'] = sum(values)
    features[f'{prefix}_std'] = stdev(values)


def query_feature_row(
    *,
    entry: Any,
    outcome: dict[str, Any],
    selected: list[dict[str, Any]],
) -> dict[str, Any]:
    features: dict[str, float] = {
        'selected_count': float(len(selected)),
        'target_atom_count': float(len(entry.target_atoms)),
    }
    selected_atoms = {int(row['atom_id']) for row in selected}
    target_hits = selected_atoms & set(entry.target_atoms)
    risk_hits = selected_atoms & set(entry.negative_only_atoms)
    features['diagnostic_target_selected_count'] = float(len(target_hits))
    features['diagnostic_target_visibility'] = (
        len(target_hits) / float(len(entry.target_atoms))
        if entry.target_atoms else 0.0
    )
    features['diagnostic_negative_selected_count'] = float(len(risk_hits))
    features['diagnostic_negative_share'] = (
        len(risk_hits) / float(len(selected))
        if selected else 0.0
    )

    ranks = [float(row['rank']) for row in selected]
    selector = [finite(row['scores'].get('pair_hgb_rp1')) for row in selected]
    target_scores = [
        finite(row['scores'].get('pair_hgb_rp0'))
        for row in selected
    ]
    risk_scores = [
        finite(row['scores'].get('pair_hgb_rp0'))
        - finite(row['scores'].get('pair_hgb_rp1'))
        for row in selected
    ]
    impacts = [
        finite(row['candidate'].get('impact'))
        for row in selected
    ]
    abs_impacts = [abs(value) for value in impacts]
    add_basic_stats(features, 'rank', ranks)
    add_basic_stats(features, 'selector_score', selector)
    add_basic_stats(features, 'target_score', target_scores)
    add_basic_stats(features, 'risk_score', risk_scores)
    add_basic_stats(features, 'impact', impacts)
    add_basic_stats(features, 'abs_impact', abs_impacts)

    for name in PAIR_FEATURE_NAMES:
        values = [finite(row['features'].get(name)) for row in selected]
        add_basic_stats(features, f'pair_{name}', values)

    delta = outcome['delta']
    return {
        'class': outcome['class'],
        'dataset': entry.dataset,
        'delta': {name: finite(value) for name, value in delta.items()},
        'features': features,
        'query_id': entry.query.query_id,
    }


def build_query_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    datasets = parse_csv(args.datasets)
    outcomes = load_m722_outcomes(datasets=datasets, root=args.m722_root)
    variant = m720.Variant(
        budget=args.budget,
        name=f'{args.score_name}_b{args.budget}_s{args.scale:g}',
        scale=args.scale,
        score_name=args.score_name,
    )
    m720.patch_imported_eval_helpers()
    rows = []
    with psycopg.connect(args.dsn) as conn:
        entries = m720.collect_entries(conn, args)
        doc_atoms = m720.load_pair_doc_atoms(conn, args=args, entries=entries)
        records = m720.build_atom_records(
            args=args,
            doc_atoms_by_dataset=doc_atoms,
            entries=entries,
        )
        target_model, risk_model, training = m720.train_pair_models(records)
        m720.score_records(
            records=records,
            risk_model=risk_model,
            target_model=target_model,
        )
        by_entry, _entry_by_id = m720.group_records_by_entry(records)
        for entry in entries:
            key = (entry.dataset, entry.query.query_id)
            if key not in outcomes:
                continue
            selected = selected_records(
                entry=entry,
                records=by_entry[id(entry)],
                variant=variant,
            )
            rows.append(query_feature_row(
                entry=entry,
                outcome=outcomes[key],
                selected=selected,
            ))
    metadata = {
        'outcome_query_count': len(outcomes),
        'selected_query_count': len(rows),
        'training': training,
        'variant': variant.name,
    }
    return rows, metadata


def feature_names(rows: list[dict[str, Any]], *, diagnostic: bool) -> list[str]:
    names = sorted({name for row in rows for name in row['features']})
    if diagnostic:
        return names
    return [
        name for name in names
        if not name.startswith('diagnostic_')
    ]


def label_for(row: dict[str, Any], label: str) -> int:
    cls = row['class']
    if label == 'rank_harm':
        return int(cls in {'rank_harm', 'tradeoff'})
    if label == 'tradeoff_among_gain':
        return int(cls == 'tradeoff')
    if label == 'safe_gain':
        return int(cls == 'safe_gain')
    raise ValueError(f'unknown label: {label}')


def rows_for_label(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    if label == 'tradeoff_among_gain':
        return [
            row for row in rows
            if row['class'] in {'safe_gain', 'tradeoff'}
        ]
    return rows


def matrix_for_rows(
    rows: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.asarray([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def lodo_auc(
    rows: list[dict[str, Any]],
    *,
    diagnostic: bool,
    label: str,
) -> dict[str, Any]:
    selected = rows_for_label(rows, label)
    names = feature_names(selected, diagnostic=diagnostic)
    if not names:
        return {'auc': 0.5, 'folds': [], 'query_count': len(selected)}
    scores = []
    labels = []
    folds = []
    datasets = sorted({row['dataset'] for row in selected})
    for heldout in datasets:
        train = [row for row in selected if row['dataset'] != heldout]
        test = [row for row in selected if row['dataset'] == heldout]
        y_train = np.asarray([label_for(row, label) for row in train])
        y_test = np.asarray([label_for(row, label) for row in test])
        if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
            folds.append({
                'auc': None,
                'heldout': heldout,
                'positive_share': mean([float(v) for v in y_test.tolist()]),
                'query_count': len(test),
                'skipped': True,
            })
            continue
        model = HistGradientBoostingClassifier(
            l2_regularization=0.05,
            learning_rate=0.04,
            max_iter=120,
            max_leaf_nodes=15,
            random_state=1283,
        )
        model.fit(matrix_for_rows(train, names), y_train)
        fold_scores = model.predict_proba(matrix_for_rows(test, names))[:, 1]
        fold_auc = safe_auc(y_test, fold_scores)
        folds.append({
            'auc': fold_auc,
            'heldout': heldout,
            'positive_share': mean([float(v) for v in y_test.tolist()]),
            'query_count': len(test),
            'skipped': False,
        })
        scores.extend(float(value) for value in fold_scores)
        labels.extend(int(value) for value in y_test.tolist())
    return {
        'auc': safe_auc(np.asarray(labels), np.asarray(scores)) if labels else 0.5,
        'feature_count': len(names),
        'folds': folds,
        'positive_share': mean([float(label_for(row, label)) for row in selected]),
        'query_count': len(selected),
    }


def individual_feature_auc(
    rows: list[dict[str, Any]],
    *,
    diagnostic: bool,
    label: str,
    limit: int = 16,
) -> list[dict[str, Any]]:
    selected = rows_for_label(rows, label)
    labels = np.asarray([label_for(row, label) for row in selected])
    result = []
    for name in feature_names(selected, diagnostic=diagnostic):
        values = np.asarray([
            finite(row['features'].get(name))
            for row in selected
        ])
        auc = safe_auc(labels, values)
        inverse = safe_auc(labels, -values)
        result.append({
            'auc': max(auc, inverse),
            'direction': '+' if auc >= inverse else '-',
            'feature': name,
            'raw_auc': auc,
        })
    result.sort(key=lambda row: (-float(row['auc']), row['feature']))
    return result[:limit]


def bucket_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[row['class']].append(row)
    result = {}
    for name, members in sorted(buckets.items()):
        result[name] = {
            'count': len(members),
            'mean_abs_impact_sum': mean([
                finite(row['features'].get('abs_impact_sum'))
                for row in members
            ]),
            'mean_d_cub': mean([
                finite(row['delta'].get('candidate_upper_bound'))
                for row in members
            ]),
            'mean_d_map': mean([
                finite(row['delta'].get('map_at_100'))
                for row in members
            ]),
            'mean_d_ndcg': mean([
                finite(row['delta'].get('ndcg_at_10'))
                for row in members
            ]),
            'mean_d_recall': mean([
                finite(row['delta'].get('recall_at_100'))
                for row in members
            ]),
            'mean_negative_share': mean([
                finite(row['features'].get('diagnostic_negative_share'))
                for row in members
            ]),
            'mean_selected_count': mean([
                finite(row['features'].get('selected_count'))
                for row in members
            ]),
            'mean_selector_score': mean([
                finite(row['features'].get('selector_score_mean'))
                for row in members
            ]),
            'mean_target_visibility': mean([
                finite(row['features'].get('diagnostic_target_visibility'))
                for row in members
            ]),
        }
    return result


def interpret(payload: dict[str, Any]) -> str:
    observable = payload['lodo']['observable']['rank_harm']['auc']
    tradeoff = payload['lodo']['observable']['tradeoff_among_gain']['auc']
    diagnostic = payload['lodo']['diagnostic']['rank_harm']['auc']
    if observable >= 0.70 or tradeoff >= 0.70:
        return (
            'M1283 finds a potentially deployable separability signal for '
            'M721b harm.  The next step can train a bounded source or gate, '
            'but it must replay only after preserving the M722 dense-equivalence '
            'guard and removing ranking harm.'
        )
    if diagnostic >= 0.70:
        return (
            'M1283 finds harm separability only with diagnostic teacher labels, '
            'not with deployable query-time source features.  Keep the route '
            'alive as a source-construction problem, but do not build another '
            'gate from current observable features.'
        )
    return (
        'M1283 does not find enough harm separability for M721b from the '
        'current selected-source features.  Do not continue with gate/filter '
        'micro-tuning on this exact pair-interaction candidate; the next step '
        'must change the source/interface or compiler architecture.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1283 Pair-Interaction Harm Separability Audit',
        '',
        'M1283 audits whether M721b safe gains and ranking tradeoffs can be',
        'separated before doing more pair-interaction training.',
        '',
        '## Configuration',
        '',
        f"- Variant: `{payload['metadata']['variant']}`",
        f"- Query rows: `{payload['metadata']['selected_query_count']}`",
        f"- M722 root: `{payload['config']['m722_root']}`",
        '',
        '## Outcome Buckets',
        '',
        '| Bucket | Count | Mean dNDCG | Mean dMAP | Mean dRecall | '
        'Mean dCUB | TargetVis | NegShare | SelectorScore |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['buckets'].items():
        lines.append(
            f"| `{name}` | {row['count']} | "
            f"{row['mean_d_ndcg']:+.6f} | "
            f"{row['mean_d_map']:+.6f} | "
            f"{row['mean_d_recall']:+.6f} | "
            f"{row['mean_d_cub']:+.6f} | "
            f"{row['mean_target_visibility']:.4f} | "
            f"{row['mean_negative_share']:.4f} | "
            f"{row['mean_selector_score']:.4f} |"
        )
    lines.extend([
        '',
        '## LODO Separability',
        '',
        '| Feature group | Label | Queries | PositiveShare | AUC | Features |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for group_name, group_rows in payload['lodo'].items():
        for label, row in group_rows.items():
            lines.append(
                f"| `{group_name}` | `{label}` | {row['query_count']} | "
                f"{row['positive_share']:.4f} | {row['auc']:.4f} | "
                f"{row['feature_count']} |"
            )
    lines.extend([
        '',
        '## Best Observable Feature AUC',
        '',
        '| Label | Feature | Direction | AUC | RawAUC |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for label, rows in payload['feature_auc']['observable'].items():
        for row in rows[:8]:
            lines.append(
                f"| `{label}` | `{row['feature']}` | {row['direction']} | "
                f"{row['auc']:.4f} | {row['raw_auc']:.4f} |"
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows, metadata = build_query_rows(args)
    payload = {
        'buckets': bucket_summary(rows),
        'config': {
            'datasets': parse_csv(args.datasets),
            'm722_root': str(args.m722_root),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_auc': {
            'diagnostic': {
                label: individual_feature_auc(
                    rows,
                    diagnostic=True,
                    label=label,
                )
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
            'observable': {
                label: individual_feature_auc(
                    rows,
                    diagnostic=False,
                    label=label,
                )
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
        },
        'lodo': {
            'diagnostic': {
                label: lodo_auc(rows, diagnostic=True, label=label)
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
            'observable': {
                label: lodo_auc(rows, diagnostic=False, label=label)
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
        },
        'metadata': metadata,
        'query_rows': rows,
        'schema': 'm1283_pair_interaction_harm_separability_v1',
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm1283_pair_interaction_harm_separability.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm1283_pair_interaction_harm_separability.md'
    )
    payload = evaluate(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'lodo_observable_rank_harm_auc': (
            payload['lodo']['observable']['rank_harm']['auc']
        ),
        'lodo_observable_tradeoff_auc': (
            payload['lodo']['observable']['tradeoff_among_gain']['auc']
        ),
        'output_json': str(output_json),
        'output_md': str(output_md),
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
