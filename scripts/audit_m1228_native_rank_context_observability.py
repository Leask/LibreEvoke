#!/usr/bin/env python3
"""M1228 native rank-context observability.

M1227 showed that current source/delta features do not separate safe
CUB-specific movement from harm.  M1228 adds only qrels-free native retrieval
context features, then audits separability before any training or policy sweep.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1216_contrastive_atom_teacher_replay import summarize_baseline
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1227_cub_specific_failure_mechanics import BASE_SELECTOR
from audit_m1227_cub_specific_failure_mechanics import compact_record
from audit_m1227_cub_specific_failure_mechanics import delta_flags
from audit_m1227_cub_specific_failure_mechanics import failure_class
from audit_m1227_cub_specific_failure_mechanics import summarize_records
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from replay_m1226_guarded_cub_specific_native import collect_lodo_records
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1228_native_rank_context_observability_v1')
LABELS = ('all_safe', 'cub_safe', 'rank_safe', 'recall_safe')
GROUPS = ('source_only', 'native_only', 'combined')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit native rank-context separability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--records-jsonl', type=Path)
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
    parser.add_argument('--scale', type=float, default=1.0)
    return parser.parse_args()


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return 0.0
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))


def quantile(values: list[float], q: float) -> float:
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[index]


def value_at(rows: list[dict[str, Any]], index: int, key: str) -> float:
    if index < 0 or index >= len(rows):
        return 0.0
    return finite(rows[index].get(key))


def gap_at(rows: list[dict[str, Any]], left: int, right: int) -> float:
    return value_at(rows, left, 'fused_score') - value_at(
        rows,
        right,
        'fused_score',
    )


def present(value: Any) -> bool:
    return value is not None and not (
        isinstance(value, float) and math.isnan(value)
    )


def window_features(
    rows: list[dict[str, Any]],
    *,
    prefix: str,
) -> dict[str, float]:
    if not rows:
        return {
            f'{prefix}_count': 0.0,
            f'{prefix}_fused_mean': 0.0,
            f'{prefix}_fused_std': 0.0,
        }
    fused = [finite(row.get('fused_score')) for row in rows]
    p1_scores = [finite(row.get('p1_score')) for row in rows]
    bm25_scores = [finite(row.get('bm25_score')) for row in rows]
    source_counts = [finite(row.get('source_count')) for row in rows]
    p1_present = [present(row.get('p1_rank')) for row in rows]
    bm25_present = [present(row.get('bm25_rank')) for row in rows]
    both_present = [
        p1 and bm25 for p1, bm25 in zip(p1_present, bm25_present)
    ]
    return {
        f'{prefix}_bm25_present_share': mean([float(x) for x in bm25_present]),
        f'{prefix}_both_present_share': mean([float(x) for x in both_present]),
        f'{prefix}_count': float(len(rows)),
        f'{prefix}_fused_mean': mean(fused),
        f'{prefix}_fused_p10': quantile(fused, 0.10),
        f'{prefix}_fused_p90': quantile(fused, 0.90),
        f'{prefix}_fused_std': std(fused),
        f'{prefix}_p1_present_share': mean([float(x) for x in p1_present]),
        f'{prefix}_p1_score_mean': mean(p1_scores),
        f'{prefix}_p1_score_std': std(p1_scores),
        f'{prefix}_bm25_score_mean': mean(bm25_scores),
        f'{prefix}_bm25_score_std': std(bm25_scores),
        f'{prefix}_source_count_mean': mean(source_counts),
    }


def native_rank_features(rows: list[dict[str, Any]]) -> dict[str, float]:
    ranked = baseline_order(rows)
    top10 = ranked[:10]
    top50 = ranked[:50]
    top100 = ranked[:100]
    top256 = ranked[:256]
    tail100_256 = ranked[100:256]
    all_rows = ranked[:1000]
    features = {
        'native_candidate_count': float(len(ranked)),
        'native_gap_1_2': gap_at(ranked, 0, 1),
        'native_gap_10_11': gap_at(ranked, 9, 10),
        'native_gap_50_51': gap_at(ranked, 49, 50),
        'native_gap_95_96': gap_at(ranked, 94, 95),
        'native_gap_100_101': gap_at(ranked, 99, 100),
        'native_gap_256_257': gap_at(ranked, 255, 256),
        'native_top1_fused_score': value_at(ranked, 0, 'fused_score'),
        'native_top100_fused_score': value_at(ranked, 99, 'fused_score'),
        'native_top256_fused_score': value_at(ranked, 255, 'fused_score'),
    }
    for name, window in (
        ('native_top10', top10),
        ('native_top50', top50),
        ('native_top100', top100),
        ('native_top256', top256),
        ('native_tail100_256', tail100_256),
        ('native_all', all_rows),
    ):
        features.update(window_features(window, prefix=name))
    top100_mean = features.get('native_top100_fused_mean', 0.0)
    tail_mean = features.get('native_tail100_256_fused_mean', 0.0)
    features['native_top100_tail_mean_gap'] = top100_mean - tail_mean
    return features


def build_native_feature_map(
    conn: psycopg.Connection[Any],
    dataset_rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    out = {}
    for dataset_row in dataset_rows:
        for example in dataset_row['examples']:
            rows = query_native_hybrid_feature_rows(
                conn,
                args=example['context']['eval_args'],
                doc_ord_map_table=example['doc_ord_map_table'],
                query=example['context']['query'],
            )
            key = f'{example["dataset"]}:{example["query_id"]}'
            out[key] = native_rank_features(rows)
    return out


def enrich_records(
    records: list[dict[str, Any]],
    native_features: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    out = []
    for record in records:
        features = {
            **record.get('features', {}),
            **native_features.get(record['query_id'], {}),
        }
        out.append({**record, 'features': features})
    return out


def keep_features(
    records: list[dict[str, Any]],
    predicate: Callable[[str], bool],
) -> list[dict[str, Any]]:
    out = []
    for record in records:
        out.append({
            **record,
            'features': {
                key: value
                for key, value in record.get('features', {}).items()
                if predicate(key)
            },
        })
    return out


def grouped_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        'combined': records,
        'native_only': keep_features(
            records,
            lambda name: name.startswith('native_'),
        ),
        'source_only': keep_features(
            records,
            lambda name: not name.startswith('native_'),
        ),
    }


def feature_names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({
        name
        for record in records
        for name in record.get('features', {})
    })


def feature_matrix(
    records: list[dict[str, Any]],
    names: list[str],
) -> np.ndarray:
    return np.array([
        [finite(record.get('features', {}).get(name)) for name in names]
        for record in records
    ], dtype=np.float64)


def directionless_auc(values: list[float], labels: list[int]) -> float | None:
    if len(set(labels)) < 2:
        return None
    arr = np.array(values, dtype=np.float64)
    mask = np.isfinite(arr)
    if int(mask.sum()) < 2:
        return None
    label_arr = np.array(labels, dtype=np.int64)[mask]
    if len(set(label_arr.tolist())) < 2:
        return None
    try:
        auc = float(roc_auc_score(label_arr, arr[mask]))
    except ValueError:
        return None
    return max(auc, 1.0 - auc)


def feature_separation(
    records: list[dict[str, Any]],
    *,
    labels: tuple[str, ...] = LABELS,
) -> dict[str, Any]:
    selected = [record for record in records if record['selected_count']]
    names = feature_names(selected)
    out = {}
    for label in labels:
        label_values = [
            int(delta_flags(record['delta'])[label])
            for record in selected
        ]
        rows = []
        for name in names:
            values = [
                finite(record.get('features', {}).get(name))
                for record in selected
            ]
            auc = directionless_auc(values, label_values)
            if auc is None:
                continue
            safe_values = [
                value for value, target in zip(values, label_values)
                if target == 1 and math.isfinite(value)
            ]
            harm_values = [
                value for value, target in zip(values, label_values)
                if target == 0 and math.isfinite(value)
            ]
            rows.append({
                'auc_directionless': auc,
                'feature': name,
                'harm_mean': mean(harm_values),
                'safe_mean': mean(safe_values),
            })
        out[label] = {
            'class_share': mean(label_values),
            'record_count': len(selected),
            'top_features': sorted(
                rows,
                key=lambda row: row['auc_directionless'],
                reverse=True,
            )[:12],
        }
    return out


def lodo_model_auc(
    records: list[dict[str, Any]],
    datasets: list[str],
    *,
    label: str,
) -> dict[str, Any]:
    predictions = []
    labels = []
    fold_info = []
    for heldout in datasets:
        train = [
            row for row in records
            if row['dataset'] != heldout and row['selected_count']
        ]
        test = [
            row for row in records
            if row['dataset'] == heldout and row['selected_count']
        ]
        names = feature_names(train)
        train_y = np.array([
            int(delta_flags(row['delta'])[label])
            for row in train
        ], dtype=np.int64)
        if len(test) == 0 or len(names) == 0 or len(set(train_y.tolist())) < 2:
            fold_info.append({
                'heldout_dataset': heldout,
                'reason': 'insufficient_train_or_test',
                'test_count': len(test),
            })
            continue
        model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1228,
            ),
        )
        model.fit(feature_matrix(train, names), train_y)
        scores = model.predict_proba(feature_matrix(test, names))[:, 1]
        for row, score in zip(test, scores, strict=True):
            labels.append(int(delta_flags(row['delta'])[label]))
            predictions.append(float(score))
        fold_info.append({
            'feature_count': len(names),
            'heldout_dataset': heldout,
            'test_count': len(test),
            'train_count': len(train),
            'train_positive_share': float(train_y.mean()),
        })
    auc = None
    if len(set(labels)) >= 2:
        try:
            auc = float(roc_auc_score(labels, predictions))
        except ValueError:
            auc = None
    return {
        'auc': auc,
        'folds': fold_info,
        'label': label,
        'positive_share': mean(labels),
        'record_count': len(labels),
    }


def all_group_separation(
    records: list[dict[str, Any]],
    datasets: list[str],
) -> dict[str, Any]:
    out = {}
    for group, rows in grouped_records(records).items():
        out[group] = {
            'feature_separation': feature_separation(rows),
            'lodo_model_auc': {
                label: lodo_model_auc(rows, datasets, label=label)
                for label in LABELS
            },
        }
    return out


def build_sources(
    *,
    baseline: dict[str, Any],
    variant_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, records in variant_records.items():
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_records(records),
        )
    return sources


def row_failure_summary(
    records: list[dict[str, Any]],
    datasets: list[str],
    variant_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    out = {}
    for dataset in datasets:
        row = {
            'query_count': sum(1 for record in records
                               if record['dataset'] == dataset),
            'variants': {},
        }
        for name, variant in variant_records.items():
            dataset_records = [
                record for record in variant
                if record['dataset'] == dataset
            ]
            if not dataset_records:
                continue
            baseline = {
                key: mean([
                    float(record['baseline_metrics'][key])
                    for record in dataset_records
                ])
                for key in METRIC_KEYS
            } | {
                'mean_selected_count': 0.0,
                'query_count': len(dataset_records),
            }
            summary = summarize_records(dataset_records)
            source = source_row(
                baseline=baseline,
                name=name,
                summary=summary,
            )
            source['failure_class'] = failure_class(
                source['delta_vs_baseline'],
            )
            row['variants'][name] = source
        out[dataset] = row
    return out


def write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(
                compact_record(record),
                sort_keys=True,
            ) + '\n')


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1228 Native Rank-Context Observability',
        '',
        'M1228 adds qrels-free native rank/score context features to the',
        'M1225/M1226 replay labels.  It does not train or deploy a policy.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        '',
        '## Macro Replay Anchor',
        '',
        '| Variant | Selected | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Separability by Feature Group',
        '',
        '| Group | Label | BestFeature | BestAUC | LODOAUC |',
        '| --- | --- | --- | ---: | ---: |',
    ])
    for group in GROUPS:
        sep = payload['separability'][group]['feature_separation']
        model = payload['separability'][group]['lodo_model_auc']
        for label in LABELS:
            top = sep[label]['top_features'][0] if sep[label]['top_features'] else {}
            model_auc = model[label]['auc']
            model_auc_text = 'n/a' if model_auc is None else f'{model_auc:.4f}'
            lines.append(
                f'| `{group}` | `{label}` | '
                f'`{top.get("feature", "n/a")}` | '
                f'{top.get("auc_directionless", 0.0):.4f} | '
                f'{model_auc_text} |'
            )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    combined = payload['separability']['combined']['lodo_model_auc']
    all_auc = combined['all_safe']['auc'] or 0.0
    rank_auc = combined['rank_safe']['auc'] or 0.0
    source = payload['separability']['source_only']['lodo_model_auc']
    source_all = source['all_safe']['auc'] or 0.0
    source_rank = source['rank_safe']['auc'] or 0.0
    improved = (all_auc - source_all) >= 0.05 or (rank_auc - source_rank) >= 0.05
    if all_auc >= 0.70 and rank_auc >= 0.70:
        return (
            'Native rank-context features make the safe/harm boundary '
            'separable enough to justify a narrow trained objective.'
        )
    if improved:
        return (
            'Native rank-context features improve observability, but not enough '
            'for training yet.  Add atom-doc overlap/fanout features before '
            'any replay policy.'
        )
    return (
        'Native rank-context features do not materially improve safe/harm '
        'observability.  The bottleneck is likely candidate/source '
        'construction, not query-level gating.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
        all_examples = [
            example
            for dataset_row in dataset_rows
            for example in dataset_row['examples']
        ]
        baseline = summarize_baseline(all_examples)
        records, folds = collect_lodo_records(
            conn,
            args=args,
            dataset_rows=dataset_rows,
        )
        native_features = build_native_feature_map(conn, dataset_rows)
    enriched = enrich_records(records, native_features)
    variant_records = {BASE_SELECTOR: enriched}
    output_json = args.output_json or (
        args.output_root / 'm1228_native_rank_context_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1228_native_rank_context_observability.md'
    )
    records_jsonl = args.records_jsonl or (
        args.output_root / 'm1228_query_records.jsonl'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'records_jsonl': str(records_jsonl),
        },
        'row_failure_summary': row_failure_summary(
            enriched,
            datasets,
            variant_records,
        ),
        'scale': args.scale,
        'schema': 'm1228_native_rank_context_observability_v1',
        'separability': all_group_separation(enriched, datasets),
        'surface': {
            'baseline': baseline,
            'sources': build_sources(
                baseline=baseline,
                variant_records=variant_records,
            ),
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_records(records_jsonl, enriched)
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'records_jsonl': payload['outputs']['records_jsonl'],
        'separability': {
            group: {
                label: payload['separability'][group]['lodo_model_auc'][label]['auc']
                for label in LABELS
            }
            for group in GROUPS
        },
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
