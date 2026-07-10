#!/usr/bin/env python3
"""M1195 row-specific failure mechanics for M1191 damage-veto."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1191_damage_veto_gate import harm_label
from audit_m1191_damage_veto_gate import load_examples
from audit_m1192_damage_veto_row_audit import cv_predictions


DEFAULT_INPUT_JSON = Path(
    'runs/m1190_qrels_free_risk_feature_gate_v1/'
    'm1190_qrels_free_risk_feature_gate.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1195_veto_failure_mechanics_v1')
FOCUS_DATASETS = ('cqadupstack', 'scidocs', 'webis-touche2020')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze M1191 veto failure mechanics.',
    )
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--harm-mode', default='utility_or_cub')
    parser.add_argument('--model', default='logistic')
    parser.add_argument('--focus-datasets', default=','.join(FOCUS_DATASETS))
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def confusion_bucket(*, actual_harm: bool, veto: bool) -> str:
    if veto and actual_harm:
        return 'tp'
    if veto and not actual_harm:
        return 'fp'
    if not veto and actual_harm:
        return 'fn'
    return 'tn'


def metric_delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(left[key]) - float(right[key])
        for key in METRIC_KEYS
    }


def build_rows(
    examples: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    harm_mode: str,
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        key = f'{example["dataset"]}:{example["query_id"]}'
        prediction = predictions[key]
        actual_harm = bool(harm_label(example, harm_mode))
        veto = bool(prediction['veto'])
        bucket = confusion_bucket(actual_harm=actual_harm, veto=veto)
        rows.append({
            'aggressive_minus_baseline': metric_delta(
                example['aggressive_metrics'],
                example['baseline_metrics'],
            ),
            'aggressive_minus_conservative': metric_delta(
                example['aggressive_metrics'],
                example['conservative_metrics'],
            ),
            'bucket': bucket,
            'dataset': example['dataset'],
            'features': example['features'],
            'harm_probability': float(prediction['harm_probability']),
            'query_id': example['query_id'],
            'threshold': float(prediction['threshold']),
        })
    return rows


def summarize_confusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row['bucket'] for row in rows)
    total = sum(counts.values())
    harm_total = counts['tp'] + counts['fn']
    veto_total = counts['tp'] + counts['fp']
    return {
        'counts': dict(counts),
        'harm_recall': counts['tp'] / harm_total if harm_total else 0.0,
        'query_count': total,
        'veto_precision': counts['tp'] / veto_total if veto_total else 0.0,
        'veto_rate': veto_total / total if total else 0.0,
    }


def feature_bucket_means(
    rows: list[dict[str, Any]],
    feature_names: list[str],
) -> dict[str, dict[str, float]]:
    out = {}
    for bucket in ('tp', 'fp', 'fn', 'tn'):
        subset = [row for row in rows if row['bucket'] == bucket]
        means = {}
        for feature in feature_names:
            values = [
                finite(row['features'].get(feature))
                for row in subset
            ]
            numeric = [value for value in values if value is not None]
            means[feature] = mean(numeric)
        out[bucket] = means
    return out


def top_feature_gaps(
    rows: list[dict[str, Any]],
    feature_names: list[str],
    *,
    left_bucket: str,
    right_bucket: str,
    limit: int = 12,
) -> list[dict[str, Any]]:
    means = feature_bucket_means(rows, feature_names)
    gaps = []
    for feature in feature_names:
        left = means[left_bucket].get(feature, 0.0)
        right = means[right_bucket].get(feature, 0.0)
        gaps.append({
            'feature': feature,
            'gap': left - right,
            'left_mean': left,
            'right_mean': right,
        })
    gaps.sort(key=lambda row: abs(row['gap']), reverse=True)
    return gaps[:limit]


def metric_bucket_means(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for bucket in ('tp', 'fp', 'fn', 'tn'):
        subset = [row for row in rows if row['bucket'] == bucket]
        out[bucket] = {
            f'aggressive_minus_baseline_{key}': mean([
                row['aggressive_minus_baseline'][key] for row in subset
            ])
            for key in METRIC_KEYS
        }
        out[bucket].update({
            f'aggressive_minus_conservative_{key}': mean([
                row['aggressive_minus_conservative'][key] for row in subset
            ])
            for key in METRIC_KEYS
        })
        out[bucket]['harm_probability_mean'] = mean([
            row['harm_probability'] for row in subset
        ])
    return out


def dataset_audit(
    rows: list[dict[str, Any]],
    feature_names: list[str],
    *,
    focus_datasets: list[str],
) -> list[dict[str, Any]]:
    datasets = sorted({row['dataset'] for row in rows})
    audits = []
    for dataset in datasets:
        subset = [row for row in rows if row['dataset'] == dataset]
        entry = {
            'confusion': summarize_confusion(subset),
            'dataset': dataset,
            'metric_bucket_means': metric_bucket_means(subset),
        }
        if dataset in focus_datasets:
            entry['fn_vs_tp_feature_gaps'] = top_feature_gaps(
                subset,
                feature_names,
                left_bucket='fn',
                right_bucket='tp',
            )
            entry['fn_vs_tn_feature_gaps'] = top_feature_gaps(
                subset,
                feature_names,
                left_bucket='fn',
                right_bucket='tn',
            )
        audits.append(entry)
    return audits


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1195 Veto Failure Mechanics',
        '',
        'M1195 analyzes why the M1191 damage-veto policy still misses harmful',
        'queries on rows such as cqadupstack, scidocs, and webis-touche2020.',
        '',
        f'- Input: `{payload["input_json"]}`',
        f'- Harm mode: `{payload["harm_mode"]}`',
        f'- Model: `{payload["model"]}`',
        '',
        '## Confusion By Dataset',
        '',
        '| Dataset | Queries | Veto rate | Veto precision | Harm recall | TP | FP | FN | TN |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['dataset_audit']:
        c = row['confusion']
        counts = c['counts']
        lines.append(
            f'| `{row["dataset"]}` | {c["query_count"]} | '
            f'{c["veto_rate"]:.3f} | {c["veto_precision"]:.3f} | '
            f'{c["harm_recall"]:.3f} | '
            f'{int(counts.get("tp", 0))} | '
            f'{int(counts.get("fp", 0))} | '
            f'{int(counts.get("fn", 0))} | '
            f'{int(counts.get("tn", 0))} |'
        )
    lines.extend([
        '',
        '## Focus Feature Gaps',
        '',
    ])
    for row in payload['dataset_audit']:
        if 'fn_vs_tp_feature_gaps' not in row:
            continue
        lines.extend([
            f'### {row["dataset"]}',
            '',
            'Largest FN vs TP feature gaps.  Positive means missed-harm queries',
            'have higher feature values than correctly vetoed harmful queries.',
            '',
            '| Feature | FN mean | TP mean | Gap |',
            '| --- | ---: | ---: | ---: |',
        ])
        for gap in row['fn_vs_tp_feature_gaps']:
            lines.append(
                f'| `{gap["feature"]}` | {gap["left_mean"]:.6f} | '
                f'{gap["right_mean"]:.6f} | {gap["gap"]:+.6f} |'
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    by_dataset = {
        row['dataset']: row['confusion']
        for row in payload['dataset_audit']
    }
    cq = by_dataset.get('cqadupstack', {})
    sc = by_dataset.get('scidocs', {})
    if (
        cq.get('harm_recall', 0.0) < 0.5
        or sc.get('harm_recall', 0.0) < 0.5
    ):
        return (
            'The main failure is harm observability.  The veto misses too many '
            'harmful queries on the hard rows, so another proposal should not '
            'be scaled until the risk signal is improved or row-specific '
            'candidate mechanics are better exposed through qrels-free '
            'features.'
        )
    return (
        'The veto detects most harmful queries on focus rows.  Next step is to '
        'test a new proposal family under the same damage-veto contract.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    examples, feature_names = load_examples(args.input_json)
    cv = cv_predictions(
        examples,
        feature_names=feature_names,
        harm_mode=args.harm_mode,
        model_name=args.model,
    )
    rows = build_rows(
        examples,
        cv['predictions'],
        harm_mode=args.harm_mode,
    )
    output_json = args.output_json or (
        args.output_root / 'm1195_veto_failure_mechanics.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1195_veto_failure_mechanics.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_audit': dataset_audit(
            rows,
            feature_names,
            focus_datasets=parse_csv(args.focus_datasets),
        ),
        'elapsed_seconds': time.monotonic() - started,
        'harm_mode': args.harm_mode,
        'input_json': str(args.input_json),
        'model': args.model,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1195_veto_failure_mechanics_v1',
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
