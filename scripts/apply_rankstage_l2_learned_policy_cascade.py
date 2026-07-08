#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from apply_rankstage_l_local20_cascade import (
    indexed_order,
    metric_row,
    noharm_summary,
    paired_group_deltas,
    reorder_aligned_lists,
)
from rankstage_l_common import (
    METRIC_KEYS,
    paired_bootstrap,
    read_jsonl,
    split_for_query,
    summarize_metric_rows,
    write_json,
    write_jsonl,
)


DEFAULT_MANIFEST = Path(
    '/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/'
    'rankstage_l_eval_manifest.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply learned RankStage-L2 query-level policy actions to candidate rows.'
    )
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--primary-candidate-scores', type=Path, required=True)
    parser.add_argument('--fallback-candidate-scores', type=Path, required=True)
    parser.add_argument('--policy-predictions', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='validation')
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--primary-rerank-depth', type=int, default=100)
    parser.add_argument('--fallback-rerank-depth', type=int, default=20)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    return parser.parse_args()


def should_include(row: dict[str, Any], split: str) -> bool:
    if split == 'all':
        return True
    return split_for_query(str(row.get('query_id') or '')) == split


def load_score_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        surface = str(row.get('surface') or '')
        query_id = str(row.get('query_id') or '')
        if surface and query_id:
            rows[(surface, query_id)] = row
    return rows


def normalize_action(value: Any) -> str:
    text = str(value or '').strip()
    if text == 'depth100' or text.startswith('depth100'):
        return 'depth100'
    if text == 'local20' or text.startswith('local20'):
        return 'local20'
    return 'fallback'


def load_predictions(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    if path.suffix == '.jsonl':
        rows: Iterable[dict[str, Any]] = read_jsonl(path)
    else:
        handle = path.open(encoding='utf-8', newline='')
        rows = csv.DictReader(handle)
    try:
        for row in rows:
            surface = str(row.get('surface') or '')
            query_id = str(row.get('query_id') or '')
            if not surface or not query_id:
                continue
            action = normalize_action(row.get('predicted_action') or row.get('action'))
            output[(surface, query_id)] = {
                **dict(row),
                'predicted_action': action,
            }
    finally:
        close = getattr(locals().get('handle', None), 'close', None)
        if close is not None:
            close()
    return output


def labels(row: dict[str, Any]) -> list[float]:
    return [float(value) for value in row.get('labels') or []]


def score_order(
    *,
    source_row: dict[str, Any],
    score_row: dict[str, Any] | None,
    depth: int,
) -> list[int]:
    doc_count = len(source_row.get('candidate_doc_ids') or [])
    if score_row is None:
        return list(range(doc_count))
    scores = [float(value) for value in score_row.get('scores') or []]
    return indexed_order(scores, rerank_depth=depth, total_docs=doc_count)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L2 Learned Policy Cascade: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- split: `{summary['split']}`",
        f"- output_root: `{summary['output_root']}`",
        '',
        '## Counts',
        '',
        '```json',
        json.dumps(summary['counts'], indent=2, sort_keys=True),
        '```',
        '',
        '## Deltas vs B800',
        '',
        '| metric | delta | bootstrap 95% CI |',
        '|---|---:|---|',
    ]
    for key in METRIC_KEYS:
        boot = summary.get('bootstrap', {}).get(key, {})
        lines.append(
            f"| {key} | {summary['deltas'].get(key, 0.0):.6f} | "
            f"[{boot.get('ci95_low', 0.0):.6f}, {boot.get('ci95_high', 0.0):.6f}] |"
        )
    lines.extend([
        '',
        '## No-Harm',
        '',
        '| cohort | queries | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@20 | lost hit@50 | lost hit@100 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for cohort, row in summary.get('noharm', {}).items():
        lines.append(
            f"| {cohort} | {row['queries']} | {row['delta_hit@20']:.6f} | "
            f"{row['delta_hit@50']:.6f} | {row['delta_hit@100']:.6f} | "
            f"{row['lost_hit@20']} | {row['lost_hit@50']} | {row['lost_hit@100']} |"
        )
    lines.append('')
    return '\n'.join(lines)


def apply_policy(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    primary_scores = load_score_rows(args.primary_candidate_scores)
    fallback_scores = load_score_rows(args.fallback_candidate_scores)
    predictions = load_predictions(args.policy_predictions)

    output_rows: list[dict[str, Any]] = []
    baseline_metric_rows: list[dict[str, Any]] = []
    candidate_metric_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)
    missing_prediction_samples: list[dict[str, str]] = []
    missing_score_samples: list[dict[str, str]] = []

    for surface, info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for source_row in read_jsonl(Path(info['candidate_rows'])):
            if not should_include(source_row, args.split):
                continue
            query_id = str(source_row.get('query_id') or '')
            key = (surface, query_id)
            counts['input_rows'] += 1
            by_surface[surface]['input_rows'] += 1
            prediction = predictions.get(key)
            if prediction is None:
                counts['missing_prediction_rows'] += 1
                by_surface[surface]['missing_prediction_rows'] += 1
                if len(missing_prediction_samples) < 20:
                    missing_prediction_samples.append({'surface': surface, 'query_id': query_id})
                action = 'fallback'
            else:
                action = normalize_action(prediction.get('predicted_action'))

            score_row: dict[str, Any] | None = None
            depth = 0
            cascade_action = 'b800_gate_fallback'
            if action == 'depth100':
                score_row = primary_scores.get(key)
                depth = args.primary_rerank_depth
                cascade_action = 'depth100'
            elif action == 'local20':
                score_row = fallback_scores.get(key)
                depth = args.fallback_rerank_depth
                cascade_action = 'local20'

            if action in {'depth100', 'local20'} and score_row is None:
                counts['missing_score_rows'] += 1
                by_surface[surface]['missing_score_rows'] += 1
                if len(missing_score_samples) < 20:
                    missing_score_samples.append({
                        'surface': surface,
                        'query_id': query_id,
                        'action': action,
                    })
                cascade_action = 'b800_missing_score'
                depth = 0

            order = score_order(source_row=source_row, score_row=score_row, depth=depth)
            output = reorder_aligned_lists(
                source_row,
                order,
                doc_count=len(source_row.get('candidate_doc_ids') or []),
            )
            output['surface'] = surface
            output['rankstage_l_cascade'] = {
                'label': args.label,
                'policy': 'learned_action_policy',
                'surface': surface,
                'action': cascade_action,
                'predicted_action': action,
                'source_score_model_id': score_row.get('model_id') if score_row is not None else None,
                'primary_rerank_depth': args.primary_rerank_depth,
                'fallback_rerank_depth': args.fallback_rerank_depth,
                'rerank_depth': depth if score_row is not None else 0,
                'top20_membership_preserved': cascade_action == 'local20',
                'rerank_scope_membership_preserved': True,
            }
            output['rankstage_l_original_ranks'] = [index + 1 for index in order]
            output_rows.append(output)

            counts['emitted_rows'] += 1
            counts[f'action_{cascade_action}'] += 1
            counts[f'predicted_{action}'] += 1
            by_surface[surface]['emitted_rows'] += 1
            by_surface[surface][f'action_{cascade_action}'] += 1
            by_surface[surface][f'predicted_{action}'] += 1

            base_labels = labels(source_row)
            candidate_labels = [base_labels[index] for index in order]
            baseline = metric_row(
                surface=surface,
                source_row=source_row,
                labels=base_labels,
                label='b800_rrf',
            )
            candidate = metric_row(
                surface=surface,
                source_row=source_row,
                labels=candidate_labels,
                label=args.label,
                baseline_metrics=baseline,
            )
            baseline_metric_rows.append(baseline)
            candidate_metric_rows.append(candidate)

    args.output_root.mkdir(parents=True, exist_ok=True)
    candidate_rows_path = args.output_root / f'{args.label}_candidate_rows.jsonl'
    summary_path = args.output_root / f'{args.label}_summary.json'
    report_path = args.output_root / f'{args.label}_report.zh.md'
    write_jsonl(candidate_rows_path, output_rows)

    metrics = summarize_metric_rows(candidate_metric_rows)
    baseline_metrics = summarize_metric_rows(baseline_metric_rows)
    summary = {
        'schema_version': 1,
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'split': args.split,
        'manifest': str(args.manifest),
        'output_root': str(args.output_root),
        'inputs': {
            'primary_candidate_scores': str(args.primary_candidate_scores),
            'fallback_candidate_scores': str(args.fallback_candidate_scores),
            'policy_predictions': str(args.policy_predictions),
            'selected_surfaces': sorted(selected_surfaces),
        },
        'counts': dict(sorted(counts.items())),
        'by_surface': {
            surface: dict(sorted(counter.items()))
            for surface, counter in sorted(by_surface.items())
        },
        'missing_prediction_samples': missing_prediction_samples,
        'missing_score_samples': missing_score_samples,
        'query_count': len(candidate_metric_rows),
        'baseline_metrics': baseline_metrics,
        'metrics': metrics,
        'deltas': {
            key: metrics[key] - baseline_metrics[key]
            for key in METRIC_KEYS
        },
        'bootstrap': paired_bootstrap(
            baseline_metric_rows,
            candidate_metric_rows,
            metrics=METRIC_KEYS,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        ),
        'noharm': noharm_summary(baseline_metric_rows, candidate_metric_rows),
        'paired_by_surface': paired_group_deltas(
            baseline_metric_rows,
            candidate_metric_rows,
            'surface',
        ),
        'outputs': {
            'candidate_rows': str(candidate_rows_path),
            'summary_json': str(summary_path),
            'report': str(report_path),
        },
    }
    write_json(summary_path, summary)
    report_path.write_text(render_report(summary), encoding='utf-8')
    return summary


def main() -> int:
    args = parse_args()
    summary = apply_policy(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
