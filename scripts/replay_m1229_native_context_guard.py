#!/usr/bin/env python3
"""M1229 native-context guarded replay.

M1228 showed native rank-context features make safe/harm visible.  M1229 tests
one bounded conversion: a LODO native-only guard with a fixed 0.5 threshold.
No threshold sweep and no dataset-specific tuning are performed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1216_contrastive_atom_teacher_replay import source_row
from audit_m1227_cub_specific_failure_mechanics import BASE_SELECTOR
from audit_m1227_cub_specific_failure_mechanics import delta_flags
from audit_m1227_cub_specific_failure_mechanics import failure_class
from audit_m1227_cub_specific_failure_mechanics import summarize_records
from audit_m1228_native_rank_context_observability import feature_matrix
from audit_m1228_native_rank_context_observability import feature_names
from run_m674_native_bm25_rescue_sweep import DATASETS


DEFAULT_RECORDS_JSONL = Path(
    'runs/m1228_native_rank_context_observability_v1/m1228_query_records.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1229_native_context_guard_v1')
LABELS = ('all_safe', 'rank_safe')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay fixed native-context guards from M1228 records.',
    )
    parser.add_argument('--records-jsonl', type=Path,
                        default=DEFAULT_RECORDS_JSONL)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--threshold', type=float, default=0.5)
    return parser.parse_args()


def read_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object')
            records.append(row)
    return records


def native_only(record: dict[str, Any]) -> dict[str, Any]:
    return {
        **record,
        'features': {
            key: value
            for key, value in record.get('features', {}).items()
            if key.startswith('native_')
        },
    }


def datasets_for(records: list[dict[str, Any]]) -> list[str]:
    present = {str(record['dataset']) for record in records}
    ordered = [dataset for dataset in DATASETS if dataset in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def baseline_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(record['baseline_metrics'][key])
                 for record in records) / len(records)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': 0.0,
        'query_count': len(records),
    }


def train_scores(
    records: list[dict[str, Any]],
    datasets: list[str],
    *,
    label: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    scores = {}
    folds = []
    rows = [native_only(record) for record in records]
    for heldout in datasets:
        train = [
            record for record in rows
            if record['dataset'] != heldout and record['selected_count']
        ]
        test = [
            record for record in rows
            if record['dataset'] == heldout and record['selected_count']
        ]
        names = feature_names(train)
        y = np.array([
            int(delta_flags(record['delta'])[label])
            for record in train
        ], dtype=np.int64)
        if not test or not names or len(set(y.tolist())) < 2:
            folds.append({
                'heldout_dataset': heldout,
                'reason': 'insufficient_train_or_test',
                'test_count': len(test),
                'train_count': len(train),
            })
            for record in test:
                scores[record['query_id']] = 0.0
            continue
        model = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=1229,
            ),
        )
        model.fit(feature_matrix(train, names), y)
        probabilities = model.predict_proba(feature_matrix(test, names))[:, 1]
        for record, probability in zip(test, probabilities, strict=True):
            scores[record['query_id']] = float(probability)
        folds.append({
            'feature_count': len(names),
            'heldout_dataset': heldout,
            'positive_share': float(y.mean()),
            'reason': 'fit',
            'test_count': len(test),
            'train_count': len(train),
        })
    return scores, folds


def gated_records(
    records: list[dict[str, Any]],
    scores: dict[str, float],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    out = []
    for record in records:
        score = float(scores.get(record['query_id'], 0.0))
        if record['selected_count'] and score >= threshold:
            out.append({
                **record,
                'guard_score': score,
            })
        else:
            out.append({
                **record,
                'guard_score': score,
                'metrics': record['baseline_metrics'],
                'selected_count': 0,
            })
    return out


def build_sources(
    baseline: dict[str, Any],
    variants: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    sources = {
        'baseline': source_row(
            baseline=baseline,
            name='baseline',
            summary=baseline,
        ),
    }
    for name, records in variants.items():
        sources[name] = source_row(
            baseline=baseline,
            name=name,
            summary=summarize_records(records),
        )
    return sources


def row_summary(
    records: list[dict[str, Any]],
    variants: dict[str, list[dict[str, Any]]],
    datasets: list[str],
) -> dict[str, Any]:
    out = {}
    for dataset in datasets:
        base_records = [
            record for record in records
            if record['dataset'] == dataset
        ]
        if not base_records:
            continue
        baseline = baseline_summary(base_records)
        row_variants = {}
        for name, variant_records in variants.items():
            dataset_records = [
                record for record in variant_records
                if record['dataset'] == dataset
            ]
            source = source_row(
                baseline=baseline,
                name=name,
                summary=summarize_records(dataset_records),
            )
            source['failure_class'] = failure_class(
                source['delta_vs_baseline'],
            )
            row_variants[name] = source
        out[dataset] = {
            'query_count': len(base_records),
            'variants': row_variants,
        }
    return out


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1229 Native-Context Guarded Replay',
        '',
        'M1229 converts the M1228 observability signal into one fixed guard.',
        'It uses native-only rank-context features, LODO training, and a fixed',
        f'threshold `{payload["threshold"]}`.',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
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
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Row Failures',
        '',
        '| Dataset | BaseClass | all_safe | rank_safe |',
        '| --- | --- | --- | --- |',
    ])
    for dataset, row in payload['row_summary'].items():
        base = row['variants'][BASE_SELECTOR]['failure_class']
        all_safe = row['variants']['m1229_native_all_safe_p05'][
            'failure_class'
        ]
        rank_safe = row['variants']['m1229_native_rank_safe_p05'][
            'failure_class'
        ]
        if base == all_safe == rank_safe == 'none':
            continue
        lines.append(
            f'| `{dataset}` | `{base}` | `{all_safe}` | `{rank_safe}` |',
        )
    lines.extend(['', '## Interpretation', '', interpretation(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    sources = payload['surface']['sources']
    base = sources[BASE_SELECTOR]
    candidates = [
        sources['m1229_native_all_safe_p05'],
        sources['m1229_native_rank_safe_p05'],
    ]
    best = max(candidates, key=lambda row: row['score'])
    if (
        best['score'] > 0.0
        and best['score'] >= 0.5 * base['score']
        and row_negative_count(payload, best['variant'])
        < row_negative_count(payload, BASE_SELECTOR)
    ):
        return (
            'The native-context guard reduces row fragility while preserving a '
            'material fraction of M1225 macro gain.  This supports expanding '
            'the route into a real atom-level objective.'
        )
    if best['score'] > 0.0:
        return (
            'The native-context guard remains macro-positive but does not '
            'solve row fragility enough.  Use this as a diagnostic signal, not '
            'a deployment policy.'
        )
    return (
        'The native-context guard discards or harms too much movement.  Do not '
        'continue query-level gating without changing features or source.'
    )


def row_negative_count(payload: dict[str, Any], variant: str) -> int:
    return sum(
        1
        for row in payload['row_summary'].values()
        if row['variants'][variant]['failure_class'] != 'none'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    records = read_records(args.records_jsonl)
    datasets = datasets_for(records)
    baseline = baseline_summary(records)
    variants = {BASE_SELECTOR: records}
    folds = {}
    for label, name in (
        ('all_safe', 'm1229_native_all_safe_p05'),
        ('rank_safe', 'm1229_native_rank_safe_p05'),
    ):
        scores, label_folds = train_scores(records, datasets, label=label)
        variants[name] = gated_records(
            records,
            scores,
            threshold=args.threshold,
        )
        folds[name] = label_folds
    output_json = args.output_json or (
        args.output_root / 'm1229_native_context_guard.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1229_native_context_guard.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'records_jsonl': str(args.records_jsonl),
        'row_summary': row_summary(records, variants, datasets),
        'schema': 'm1229_native_context_guard_v1',
        'surface': {
            'baseline': baseline,
            'sources': build_sources(baseline, variants),
        },
        'threshold': args.threshold,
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
