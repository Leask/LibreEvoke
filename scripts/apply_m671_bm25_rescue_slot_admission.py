#!/usr/bin/env python3
"""Apply the fixed M670 BM25 rescue slot-admission rule.

M671 freezes the M670-selected rule (`preserve_top_k=98`,
`admission_feature=bm25_score`) and emits eval-style outputs that can be
consumed by the native matrix compiler.  It does not tune parameters and does
not use qrels for admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from probe_m670_bm25_rescue_slot_admission import evaluate_variant
from probe_m670_bm25_rescue_slot_admission import guard_variant
from probe_m670_bm25_rescue_slot_admission import iter_jsonl
from probe_m670_bm25_rescue_slot_admission import json_safe
from probe_m670_bm25_rescue_slot_admission import metric_deltas


DEFAULT_OUTPUT_ROOT = Path('runs/m671_bm25_rescue_fixed_replay_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply fixed M671 BM25 rescue slot admission.',
    )
    parser.add_argument('--input-jsonl', type=Path, action='append', required=True)
    parser.add_argument('--preserve-top-k', type=int, default=98)
    parser.add_argument('--admission-feature', default='bm25_score')
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--surface', default='m671_bm25_rescue_fixed_replay')
    parser.add_argument('--source-label', default='P1-a0125+M670')
    parser.add_argument(
        '--baseline-source-label',
        default='P1-a0125-fixed-union',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path('docs/research-reports/m0600-m0699/ii42-m671-bm25-rescue-fixed-replay-report.md'),
    )
    return parser.parse_args()


def dataset_query_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    grouped: dict[str, set[str]] = {}
    for row in rows:
        grouped.setdefault(str(row['dataset']), set()).add(str(row['query_id']))
    return {
        dataset: len(query_ids)
        for dataset, query_ids in sorted(grouped.items())
    }


def dataset_query_sets(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, set[str]] = {}
    for row in rows:
        grouped.setdefault(str(row['dataset']), set()).add(str(row['query_id']))
    result = {}
    for dataset, query_ids in sorted(grouped.items()):
        digest = hashlib.sha256()
        for query_id in sorted(query_ids):
            digest.update(query_id.encode('utf-8'))
            digest.update(b'\0')
        result[dataset] = {
            'query_count': len(query_ids),
            'query_ids_sha256': digest.hexdigest(),
        }
    return result


def write_eval_style_outputs(
    *,
    eval_root: Path,
    payload: dict[str, Any],
    source_label: str,
    metrics_key: str,
    surface: str,
) -> list[str]:
    written = []
    query_counts = payload['dataset_query_counts']
    query_sets = payload['dataset_query_sets']
    for dataset, summary in payload[metrics_key]['dataset_macro'].items():
        output_path = eval_root / surface / dataset / source_label / 'eval.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        eval_summary = dict(summary)
        eval_summary['query_count'] = int(query_counts.get(dataset, 0))
        query_set = query_sets.get(dataset)
        if query_set:
            eval_summary['query_ids_sha256'] = query_set['query_ids_sha256']
        output_path.write_text(
            json.dumps({
                'admission_feature': payload['admission_feature'],
                'input_jsonl': payload['input_jsonl'],
                'preserve_top_k': payload['preserve_top_k'],
                'query_set': query_set,
                'schema': 'm671_eval_style_summary_v1',
                'source': source_label,
                'summary': eval_summary,
                'surface': surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output_path))
    return written


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = list(iter_jsonl(args.input_jsonl))
    baseline = evaluate_variant(
        rows,
        admission_feature=None,
        preserve_top_k=0,
    )
    candidate = evaluate_variant(
        rows,
        admission_feature=args.admission_feature,
        preserve_top_k=args.preserve_top_k,
    )
    guard = guard_variant(baseline=baseline, candidate=candidate)
    payload = {
        'admission_feature': args.admission_feature,
        'baseline': baseline,
        'baseline_source_label': args.baseline_source_label,
        'candidate': candidate,
        'created_at_unix': time.time(),
        'dataset_query_counts': dataset_query_counts(rows),
        'dataset_query_sets': dataset_query_sets(rows),
        'elapsed_seconds': time.monotonic() - started,
        'guard': guard,
        'input_jsonl': [str(path) for path in args.input_jsonl],
        'preserve_top_k': args.preserve_top_k,
        'schema': 'm671_bm25_rescue_fixed_replay_v1',
        'source_label': args.source_label,
        'surface': args.surface,
    }
    if args.eval_root is not None:
        payload['eval_style_outputs'] = write_eval_style_outputs(
            eval_root=args.eval_root,
            metrics_key='candidate',
            payload=payload,
            source_label=args.source_label,
            surface=args.surface,
        )
        payload['baseline_eval_style_outputs'] = write_eval_style_outputs(
            eval_root=args.eval_root,
            metrics_key='baseline',
            payload=payload,
            source_label=args.baseline_source_label,
            surface=args.surface,
        )
    output_json = args.output_json or args.output_root / 'm671_fixed_replay.json'
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    return payload


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M671 BM25 Rescue Fixed Replay',
        '',
        f"- Source label: `{payload['source_label']}`",
        f"- Baseline label: `{payload['baseline_source_label']}`",
        f"- preserve_top_k: `{payload['preserve_top_k']}`",
        f"- admission_feature: `{payload['admission_feature']}`",
        f"- guard status: `{payload['guard']['status']}`",
        f"- failed checks: `{payload['guard']['failed_checks']}`",
        f"- harmed datasets: `{payload['guard']['harmed_datasets']}`",
        '',
        '## Macro',
        '',
        '| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        metric_row(payload['baseline_source_label'], payload['baseline']['macro']),
        metric_row(payload['source_label'], payload['candidate']['macro']),
        '',
        'Macro deltas:',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for metric, value in payload['guard']['macro_delta'].items():
        lines.append(f'| `{metric}` | {value:+.6f} |')
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Queries | dRecall@100 | dMAP@100 | dNDCG@10 | dMRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, delta in payload['guard']['dataset_deltas'].items():
        lines.append(
            f"| `{dataset}` | {payload['dataset_query_counts'].get(dataset, 0)} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} |"
        )
    if payload.get('eval_style_outputs'):
        lines.extend([
            '',
            '## Eval-Style Outputs',
            '',
        ])
        for output_path in payload['baseline_eval_style_outputs']:
            lines.append(f"- `{output_path}`")
        for output_path in payload['eval_style_outputs']:
            lines.append(f"- `{output_path}`")
    lines.extend(['', '## Conclusion', '', conclusion_text(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(label: str, row: dict[str, float]) -> str:
    return (
        f"| `{label}` | {row['candidate_upper_bound']:.6f} | "
        f"{row['recall_at_100']:.6f} | {row['map_at_100']:.6f} | "
        f"{row['ndcg_at_10']:.6f} | {row['mrr_at_20']:.6f} |"
    )


def conclusion_text(payload: dict[str, Any]) -> str:
    guard = payload['guard']
    if guard['status'] == 'accepted':
        return (
            'The fixed M670 rule remains accepted when replayed as an '
            'eval-style native source.  This is the candidate rule to scale '
            'next through the native DB/plugin path; do not train a richer '
            'scorer until this deterministic rule is validated more broadly.'
        )
    if guard['macro_delta']['recall_at_100'] > 0.0:
        return (
            'The fixed rule still moves Recall but fails a guard.  Scale is '
            'not justified until the harmed dataset is explained.'
        )
    return (
        'The fixed rule does not preserve the M670 signal on this replay.  '
        'Return to first-stage or richer native-feature analysis.'
    )


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'guard_status': payload['guard']['status'],
        'macro_delta': payload['guard']['macro_delta'],
        'output_source': payload['source_label'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
