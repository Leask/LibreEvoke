#!/usr/bin/env python3
"""Audit qrels-free observability of P1 lexical boundary actions.

M1553 showed that replacing semantic rank 100 with a lexical-tail document is
strongly macro-positive, but not row-safe.  This script asks the prerequisite
question before training another guard: can gain and harm actions be separated
from features available at query time?  Qrels-derived metric deltas are labels
only and never enter the feature matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_m1553_p1_single_index_protected_tail import (
    feature_args,
    fixed_union_rows,
    parse_csv,
    protected_order,
    ranked_source,
)
from evaluate_m673_native_bm25_rescue_pg import (
    query_native_hybrid_feature_rows,
)
from evaluate_p1_native_atoms_pg import (
    parse_query_atoms,
    prepare_hybrid_doc_ord_map,
)
from ii42_plain_query import plain_text_to_raw_terms


SCHEMA = 'm1556_boundary_action_observability_v1'
MODELS = ('linear', 'shallow_nonlinear')
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_beir15')
    parser.add_argument('--p1-schema', default='ii42_p1')
    parser.add_argument(
        '--source-summary',
        type=Path,
        default=Path(
            'runs/m1553e-p1-single-index-protected-official9-v1/'
            'summary.json'
        ),
    )
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=Path('runs/m603_p1_product_atoms_official_beir8_v1'),
    )
    parser.add_argument('--datasets', default='')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--semantic-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-candidate-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--max-gains-per-dataset', type=int, default=200)
    parser.add_argument('--progress-every', type=int, default=100)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    result = float(value)
    return result if math.isfinite(result) else math.nan


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def stddev(values: Sequence[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def score_stats(
    rows: Sequence[dict[str, Any]],
    *,
    prefix: str,
    score_key: str,
) -> dict[str, float]:
    scores = [
        float(row[score_key])
        for row in rows
        if row.get(score_key) is not None
    ]
    if not scores:
        return {
            f'{prefix}_score_max': math.nan,
            f'{prefix}_score_mean': math.nan,
            f'{prefix}_score_std': math.nan,
        }
    return {
        f'{prefix}_score_max': max(scores),
        f'{prefix}_score_mean': mean(scores),
        f'{prefix}_score_std': stddev(scores),
    }


def row_score(row: dict[str, Any], key: str) -> float:
    return finite(row.get(key))


def safe_gap(left: float, right: float) -> float:
    if not math.isfinite(left) or not math.isfinite(right):
        return math.nan
    return left - right


def overlap_rate(
    semantic: Sequence[dict[str, Any]],
    lexical: Sequence[dict[str, Any]],
    k: int,
) -> float:
    left = {str(row['doc_id']) for row in semantic[:k]}
    right = {str(row['doc_id']) for row in lexical[:k]}
    return len(left & right) / float(k)


def selected_zscore(
    selected: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    key: str,
) -> float:
    values = [
        float(row[key]) for row in rows if row.get(key) is not None
    ]
    value = selected.get(key)
    if value is None or not values:
        return math.nan
    sigma = stddev(values)
    if sigma <= 1.0e-12:
        return 0.0
    return (float(value) - mean(values)) / sigma


def query_features(
    query: Any,
    semantic: Sequence[dict[str, Any]],
    lexical: Sequence[dict[str, Any]],
    selected: dict[str, Any],
    displaced: dict[str, Any],
    *,
    preserve_top_k: int,
) -> dict[str, float]:
    impacts = [float(value) for value in query.atom_impacts]
    abs_impacts = [abs(value) for value in impacts]
    terms = plain_text_to_raw_terms(query.text).split()
    semantic_99 = semantic[preserve_top_k - 1]
    semantic_100 = semantic[preserve_top_k]
    semantic_101 = semantic[preserve_top_k + 1]
    semantic_256 = semantic[-1]
    lexical_1 = lexical[0]
    lexical_2 = lexical[1]
    p1_99 = row_score(semantic_99, 'p1_score')
    p1_100 = row_score(semantic_100, 'p1_score')
    p1_101 = row_score(semantic_101, 'p1_score')
    p1_256 = row_score(semantic_256, 'p1_score')
    bm25_1 = row_score(lexical_1, 'bm25_score')
    bm25_2 = row_score(lexical_2, 'bm25_score')
    features = {
        'action_selected_bm25_rank': finite(selected.get('bm25_rank')),
        'action_selected_bm25_score': row_score(selected, 'bm25_score'),
        'action_selected_bm25_zscore': selected_zscore(
            selected, lexical, 'bm25_score'
        ),
        'action_selected_is_lexical_unique': float(
            selected.get('p1_rank') is None
        ),
        'action_selected_p1_rank': finite(selected.get('p1_rank')),
        'action_selected_p1_score': row_score(selected, 'p1_score'),
        'action_selected_source_count': float(selected['source_count']),
        'bm25_rank1_score': bm25_1,
        'bm25_rank1_rank2_gap': safe_gap(bm25_1, bm25_2),
        'displaced_bm25_rank': finite(displaced.get('bm25_rank')),
        'displaced_bm25_score': row_score(displaced, 'bm25_score'),
        'displaced_p1_score': row_score(displaced, 'p1_score'),
        'lexical_semantic_overlap_10': overlap_rate(
            semantic, lexical, 10
        ),
        'lexical_semantic_overlap_50': overlap_rate(
            semantic, lexical, 50
        ),
        'lexical_semantic_overlap_100': overlap_rate(
            semantic, lexical, 100
        ),
        'lexical_semantic_overlap_256': overlap_rate(
            semantic, lexical, 256
        ),
        'p1_rank100_rank101_gap': safe_gap(p1_100, p1_101),
        'p1_rank100_rank256_gap': safe_gap(p1_100, p1_256),
        'p1_rank99_rank100_gap': safe_gap(p1_99, p1_100),
        'query_atom_abs_max': max(abs_impacts) if abs_impacts else 0.0,
        'query_atom_abs_mean': mean(abs_impacts),
        'query_atom_abs_sum': sum(abs_impacts),
        'query_atom_count': float(len(impacts)),
        'query_atom_l2': math.sqrt(sum(value * value for value in impacts)),
        'query_atom_negative_count': float(sum(value < 0.0 for value in impacts)),
        'query_atom_positive_count': float(sum(value > 0.0 for value in impacts)),
        'query_char_count': float(len(query.text)),
        'query_term_count': float(len(terms)),
        'selected_minus_displaced_bm25': safe_gap(
            row_score(selected, 'bm25_score'),
            row_score(displaced, 'bm25_score'),
        ),
        'selected_minus_displaced_p1': safe_gap(
            row_score(selected, 'p1_score'),
            row_score(displaced, 'p1_score'),
        ),
    }
    features.update(score_stats(semantic, prefix='p1', score_key='p1_score'))
    features.update(
        score_stats(lexical, prefix='bm25', score_key='bm25_score')
    )
    return features


def metric_delta(row: dict[str, Any], key: str) -> float:
    variants = row['variants']
    return (
        float(variants['unified_protected99'][key])
        - float(variants['p1_semantic'][key])
    )


def action_label(row: dict[str, Any]) -> str:
    recall = metric_delta(row, 'recall_at_100')
    map_delta = metric_delta(row, 'map_at_100')
    if recall < -EPSILON or map_delta < -EPSILON:
        return 'harm'
    if recall > EPSILON or map_delta > EPSILON:
        return 'gain'
    return 'neutral'


def stable_order(query_id: str) -> str:
    return hashlib.sha256(query_id.encode('utf-8')).hexdigest()


def selected_outcomes(
    dataset: dict[str, Any],
    *,
    max_gains: int,
) -> list[dict[str, Any]]:
    active = [
        {**row, 'label': action_label(row)}
        for row in dataset['query_rows']
        if action_label(row) != 'neutral'
    ]
    harms = [row for row in active if row['label'] == 'harm']
    gains = sorted(
        (row for row in active if row['label'] == 'gain'),
        key=lambda row: stable_order(str(row['query_id'])),
    )
    if max_gains > 0:
        gains = gains[:max_gains]
    return harms + gains


def collect_features(
    args: argparse.Namespace,
    source: dict[str, Any],
    datasets: Sequence[str],
) -> list[dict[str, Any]]:
    source_by_dataset = {
        str(row['dataset']): row for row in source['datasets']
    }
    collected = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            source_dataset = source_by_dataset[dataset]
            outcomes = selected_outcomes(
                source_dataset,
                max_gains=args.max_gains_per_dataset,
            )
            outcome_by_id = {
                str(row['query_id']): row for row in outcomes
            }
            queries = parse_query_atoms(
                args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl',
                id_field='id',
            )
            query_by_id = {query.query_id: query for query in queries}
            native_args = feature_args(args, dataset)
            doc_ord_map = prepare_hybrid_doc_ord_map(conn, args=native_args)
            started = time.monotonic()
            for index, query_id in enumerate(sorted(outcome_by_id), start=1):
                query = query_by_id[query_id]
                rows = query_native_hybrid_feature_rows(
                    conn,
                    args=native_args,
                    doc_ord_map_table=doc_ord_map,
                    query=query,
                )
                semantic = ranked_source(
                    rows,
                    rank_key='p1_rank',
                    k=args.semantic_candidate_k,
                )
                lexical = ranked_source(
                    rows,
                    rank_key='bm25_rank',
                    k=args.lexical_candidate_k,
                )
                candidates = fixed_union_rows(
                    semantic,
                    lexical,
                    lexical_reserve=args.lexical_reserve,
                )
                protected = protected_order(
                    candidates,
                    semantic,
                    preserve_top_k=args.preserve_top_k,
                )
                if len(semantic) <= args.preserve_top_k + 1:
                    continue
                if len(protected) <= args.preserve_top_k:
                    continue
                outcome = outcome_by_id[query_id]
                collected.append({
                    'dataset': dataset,
                    'features': query_features(
                        query,
                        semantic,
                        lexical,
                        protected[args.preserve_top_k],
                        semantic[args.preserve_top_k],
                        preserve_top_k=args.preserve_top_k,
                    ),
                    'label': outcome['label'],
                    'map_delta': metric_delta(outcome, 'map_at_100'),
                    'query_id': query_id,
                    'recall_delta': metric_delta(outcome, 'recall_at_100'),
                })
                if args.progress_every > 0 and index % args.progress_every == 0:
                    print(
                        f'[m1556] {dataset} {index}/{len(outcomes)} '
                        f'elapsed_s={time.monotonic() - started:.1f}',
                        flush=True,
                    )
    return collected


def feature_names(rows: Sequence[dict[str, Any]]) -> list[str]:
    return sorted({name for row in rows for name in row['features']})


def feature_matrix(
    rows: Sequence[dict[str, Any]],
    names: Sequence[str],
) -> np.ndarray:
    return np.asarray([
        [finite(row['features'].get(name)) for name in names]
        for row in rows
    ], dtype=np.float64)


def model_for(name: str) -> Any:
    if name == 'linear':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1556,
            ),
        )
    if name == 'shallow_nonlinear':
        return make_pipeline(
            SimpleImputer(strategy='median'),
            HistGradientBoostingClassifier(
                class_weight='balanced',
                l2_regularization=1.0,
                max_depth=3,
                max_iter=100,
                min_samples_leaf=10,
                random_state=1556,
            ),
        )
    raise ValueError(name)


def safe_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def safe_ap(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(average_precision_score(labels, scores))


def evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    harm_scores: Sequence[float],
) -> dict[str, Any]:
    labels = [int(row['label'] == 'harm') for row in rows]
    accepted = [score < 0.5 for score in harm_scores]
    gain_total = sum(label == 0 for label in labels)
    harm_total = sum(label == 1 for label in labels)
    accepted_gains = sum(
        keep and label == 0 for keep, label in zip(accepted, labels, strict=True)
    )
    accepted_harms = sum(
        keep and label == 1 for keep, label in zip(accepted, labels, strict=True)
    )
    return {
        'accepted_gain_count': accepted_gains,
        'accepted_gain_rate': accepted_gains / float(max(gain_total, 1)),
        'accepted_harm_count': accepted_harms,
        'accepted_harm_rate': accepted_harms / float(max(harm_total, 1)),
        'average_precision': safe_ap(labels, harm_scores),
        'gain_count': gain_total,
        'harm_count': harm_total,
        'roc_auc': safe_auc(labels, harm_scores),
    }


def lodo(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = feature_names(rows)
    datasets = sorted({str(row['dataset']) for row in rows})
    result: dict[str, Any] = {}
    for model_name in MODELS:
        folds = []
        oof_rows = []
        oof_scores = []
        for heldout in datasets:
            train = [row for row in rows if row['dataset'] != heldout]
            test = [row for row in rows if row['dataset'] == heldout]
            y_train = np.asarray([
                int(row['label'] == 'harm') for row in train
            ])
            if not test or len(set(y_train.tolist())) < 2:
                continue
            model = model_for(model_name)
            model.fit(feature_matrix(train, names), y_train)
            scores = model.predict_proba(feature_matrix(test, names))[:, 1]
            metrics = evaluate_predictions(test, scores.tolist())
            folds.append({'heldout_dataset': heldout, **metrics})
            oof_rows.extend(test)
            oof_scores.extend(scores.tolist())
        result[model_name] = {
            'feature_count': len(names),
            'feature_names': names,
            'folds': folds,
            'oof': evaluate_predictions(oof_rows, oof_scores),
        }
    return result


def decision(models: dict[str, Any]) -> str:
    for result in models.values():
        oof = result['oof']
        arguana = next(
            (
                fold for fold in result['folds']
                if fold['heldout_dataset'] == 'arguana'
            ),
            None,
        )
        if (
            float(oof.get('roc_auc') or 0.0) >= 0.70
            and float(oof['accepted_gain_rate']) >= 0.50
            and float(oof['accepted_harm_rate']) <= 0.25
            and arguana is not None
            and int(arguana['accepted_harm_count']) == 0
        ):
            return 'authorize_full_boundary_observability'
    return 'stop_boundary_guard_training'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1556 Boundary Action Observability',
        '',
        f'Decision: **{payload["decision"]}**.',
        '',
        'Qrels-derived deltas define gain/harm labels only.  All model inputs',
        'are available from the native query, semantic boundary, and lexical',
        'candidate surface before relevance is known.',
        '',
        f'- Rows: `{payload["row_count"]}`',
        f'- Labels: `{payload["label_counts"]}`',
        '',
        '| Model | OOF AUC | OOF AP | Gain kept | Harm kept |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, result in payload['models'].items():
        row = result['oof']
        lines.append(
            f'| `{name}` | {float(row.get("roc_auc") or 0.0):.4f} | '
            f'{float(row.get("average_precision") or 0.0):.4f} | '
            f'{float(row["accepted_gain_rate"]):.4f} | '
            f'{float(row["accepted_harm_rate"]):.4f} |'
        )
    lines.extend([
        '',
        '## LODO folds',
        '',
        '| Model | Held out | AUC | Gain kept | Harm kept | Harm count |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for name, result in payload['models'].items():
        for fold in result['folds']:
            lines.append(
                f'| `{name}` | `{fold["heldout_dataset"]}` | '
                f'{float(fold.get("roc_auc") or 0.0):.4f} | '
                f'{float(fold["accepted_gain_rate"]):.4f} | '
                f'{float(fold["accepted_harm_rate"]):.4f} | '
                f'{int(fold["harm_count"])} |'
            )
    lines.extend([
        '',
        '## Gate',
        '',
        'A full observability audit is allowed only when held-out AUC is at',
        'least 0.70,',
        'at least half of gains survive, no more than 25% of harms survive,',
        'and the arguana holdout accepts zero harmful actions.',
        'This qrels-labeled classifier is diagnostic only and cannot be',
        'promoted.  A passing result may authorize a separate qrels-free',
        'teacher/source experiment.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = json.loads(args.source_summary.read_text(encoding='utf-8'))
    available = [str(row['dataset']) for row in source['datasets']]
    datasets = parse_csv(args.datasets) if args.datasets else available
    unknown = sorted(set(datasets) - set(available))
    if unknown:
        raise ValueError(f'datasets absent from source summary: {unknown}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = collect_features(args, source, datasets)
    row_path = args.output_dir / 'feature_rows.jsonl'
    with row_path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    models = lodo(rows)
    payload = {
        'arguments': vars(args) | {
            'output_dir': str(args.output_dir),
            'query_atoms_root': str(args.query_atoms_root),
            'source_summary': str(args.source_summary),
        },
        'datasets': datasets,
        'decision': decision(models),
        'label_counts': dict(Counter(row['label'] for row in rows)),
        'models': models,
        'qrels_usage': 'labels and post-hoc metric deltas only',
        'row_count': len(rows),
        'schema': SCHEMA,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_dir / 'summary.md', payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['decision'],
        'label_counts': payload['label_counts'],
        'row_count': payload['row_count'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
