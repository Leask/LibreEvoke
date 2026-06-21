#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1e2e5-b2000-compare-v1',
)

DEFAULT_BASELINE = (
    'clean_d1_b2000',
    Path('/home/huoju/leask/runs/ii42-rlt-sae-q1data-d1-old_init-b2000-clean-ce-v1'),
)

DEFAULT_RUNS = (
    (
        'e1_weighted_v1',
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1data-e1-old_init-b2000-weighted-v1'),
    ),
    (
        'e2_weighted_noharm_v1',
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1data-e2-old_init-b2000-weighted-noharm-v1'),
    ),
    (
        'e5_weighted_v2_v1',
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1data-e5-old_init-b2000-weighted-v2-v1'),
    ),
)

METRIC_KEYS = (
    'selection_metric',
    'bm25_sae_model_mrr@20',
    'bm25_sae_model_hit@20',
    'sae_model_mrr@20',
    'sae_model_hit@20',
    'loss',
    'elapsed_seconds',
)

SHORT_GATE_TOLERANCES = {
    'selection_metric': -0.005,
    'bm25_sae_model_mrr@20': -0.005,
    'sae_model_mrr@20': -0.015,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize Q1-DATA sampling / hard-negative Stage-B runs.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--budget', type=int, default=2000)
    parser.add_argument(
        '--baseline',
        default=f'{DEFAULT_BASELINE[0]}:{DEFAULT_BASELINE[1]}',
        metavar='LABEL:PATH',
    )
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        metavar='LABEL:PATH',
        help='Experiment run. Repeatable; defaults to E1/E2/E5 if unset.',
    )
    return parser.parse_args()


def parse_label_path(value: str) -> tuple[str, Path]:
    label, sep, path = value.partition(':')
    if not sep or not label or not path:
        raise ValueError('expected LABEL:PATH, got ' + repr(value))
    return label, Path(path)


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        event = json.loads(line)
        event['_line_number'] = line_number
        events.append(event)
    return events


def metric_value(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def nested_metric(event: dict[str, Any], model: str, metric: str) -> float | None:
    eval_payload = event.get('eval')
    if not isinstance(eval_payload, dict):
        return None
    all_payload = eval_payload.get('all') or eval_payload.get('split:validation')
    if not isinstance(all_payload, dict):
        return None
    model_payload = all_payload.get(model)
    if not isinstance(model_payload, dict):
        return None
    return metric_value(model_payload.get(metric))


def extract_metrics(event: dict[str, Any] | None) -> dict[str, Any]:
    if not event:
        return {
            'step': None,
            **{key: None for key in METRIC_KEYS},
        }
    return {
        'step': event.get('step'),
        'selection_metric': metric_value(event.get('selection_metric')),
        'bm25_sae_model_mrr@20': nested_metric(event, 'bm25_sae_model', 'mrr@20'),
        'bm25_sae_model_hit@20': nested_metric(event, 'bm25_sae_model', 'hit@20'),
        'sae_model_mrr@20': nested_metric(event, 'sae_model', 'mrr@20'),
        'sae_model_hit@20': nested_metric(event, 'sae_model', 'hit@20'),
        'loss': metric_value(event.get('loss')),
        'elapsed_seconds': metric_value(event.get('elapsed_seconds')),
    }


def select_best_event(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        event
        for event in events
        if metric_value(event.get('selection_metric')) is not None
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda event: (
            metric_value(event.get('selection_metric')) or float('-inf'),
            int(event.get('step') or -1),
            int(event.get('_line_number') or -1),
        ),
    )


def select_final_event(
    events: list[dict[str, Any]],
    *,
    budget: int,
) -> tuple[dict[str, Any] | None, str]:
    if not events:
        return None, 'missing'
    exact = [event for event in events if event.get('step') == budget]
    if exact:
        return exact[-1], 'budget_step'
    return events[-1], 'last_event'


def summarize_run(label: str, run_dir: Path, *, budget: int) -> dict[str, Any]:
    events_path = run_dir / 'events.jsonl'
    events = read_events(events_path)
    best_event = select_best_event(events)
    final_event, final_source = select_final_event(events, budget=budget)
    return {
        'label': label,
        'run_dir': str(run_dir),
        'events_path': str(events_path),
        'event_count': len(events),
        'complete': final_event is not None and final_event.get('step') == budget,
        'best': extract_metrics(best_event),
        'final': extract_metrics(final_event),
        'final_source': final_source,
    }


def metric_delta(value: Any, baseline: Any) -> float | None:
    left = metric_value(value)
    right = metric_value(baseline)
    if left is None or right is None:
        return None
    return left - right


def add_deltas(run: dict[str, Any], baseline: dict[str, Any]) -> None:
    for stage in ('best', 'final'):
        run[stage + '_delta_vs_baseline'] = {
            key: metric_delta(run[stage].get(key), baseline[stage].get(key))
            for key in METRIC_KEYS
        }


def short_gate(run: dict[str, Any]) -> dict[str, Any]:
    deltas = run['final_delta_vs_baseline']
    checks = {
        key: {
            'delta': deltas.get(key),
            'min_delta': min_delta,
            'passed': deltas.get(key) is not None and deltas[key] >= min_delta,
        }
        for key, min_delta in SHORT_GATE_TOLERANCES.items()
    }
    complete = bool(run.get('complete'))
    return {
        'status': 'pass' if complete and all(c['passed'] for c in checks.values()) else 'fail',
        'complete': complete,
        'checks': checks,
    }


def clean_beat(run: dict[str, Any]) -> dict[str, Any]:
    deltas = run['final_delta_vs_baseline']
    primary = {
        'selection_metric': deltas.get('selection_metric'),
        'bm25_sae_model_mrr@20': deltas.get('bm25_sae_model_mrr@20'),
        'sae_model_mrr@20': deltas.get('sae_model_mrr@20'),
    }
    passed = (
        bool(run.get('complete'))
        and primary['selection_metric'] is not None
        and primary['selection_metric'] > 0.0
        and primary['bm25_sae_model_mrr@20'] is not None
        and primary['bm25_sae_model_mrr@20'] >= 0.0
        and primary['sae_model_mrr@20'] is not None
        and primary['sae_model_mrr@20'] >= SHORT_GATE_TOLERANCES['sae_model_mrr@20']
    )
    return {
        'status': 'pass' if passed else 'fail',
        'rule': 'selection > clean, BM25+SAE MRR@20 >= clean, SAE MRR@20 within short-gate tolerance',
        'deltas': primary,
    }


def build_payload(
    baseline: dict[str, Any],
    runs: list[dict[str, Any]],
    *,
    output_dir: Path,
    budget: int,
) -> dict[str, Any]:
    for run in runs:
        add_deltas(run, baseline)
        run['short_gate'] = short_gate(run)
        run['clean_beat'] = clean_beat(run)

    complete_runs = [run for run in runs if run.get('complete')]
    ranked = sorted(
        complete_runs,
        key=lambda run: (
            metric_value(run['final'].get('selection_metric')) or float('-inf'),
            metric_value(run['final'].get('bm25_sae_model_mrr@20')) or float('-inf'),
        ),
        reverse=True,
    )
    best = ranked[0]['label'] if ranked else None
    clean_beaters = [run['label'] for run in ranked if run['clean_beat']['status'] == 'pass']
    if len(complete_runs) < len(runs):
        recommendation = 'wait_for_all_runs'
    elif clean_beaters:
        recommendation = 'expand_best_clean_beater_to_5k_full_corpus'
    else:
        recommendation = 'do_not_expand_current_e1_e2_e5; try mined full-corpus hard negatives'
    return {
        'report': 'q1data_sampling_report',
        'budget': budget,
        'output_dir': str(output_dir),
        'baseline': baseline,
        'runs': runs,
        'best_complete_final_selection': best,
        'clean_beaters': clean_beaters,
        'recommendation': recommendation,
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def result_table(payload: dict[str, Any], stage: str) -> list[str]:
    rows = [
        '| label | complete | step | selection | d_sel | bm25+sae mrr@20 | d_bm25+sae | '
        'bm25+sae hit@20 | sae mrr@20 | d_sae | sae hit@20 | short gate | clean beat |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for run in [payload['baseline'], *payload['runs']]:
        deltas = run.get(stage + '_delta_vs_baseline') or {}
        rows.append(
            '| {label} | {complete} | {step} | {sel} | {d_sel} | {bm25_mrr} | {d_bm25_mrr} | '
            '{bm25_hit} | {sae_mrr} | {d_sae_mrr} | {sae_hit} | {short_gate} | {clean_beat} |'.format(
                label=run['label'],
                complete=run.get('complete'),
                step=fmt(run[stage].get('step')),
                sel=fmt(run[stage].get('selection_metric')),
                d_sel=fmt(deltas.get('selection_metric')),
                bm25_mrr=fmt(run[stage].get('bm25_sae_model_mrr@20')),
                d_bm25_mrr=fmt(deltas.get('bm25_sae_model_mrr@20')),
                bm25_hit=fmt(run[stage].get('bm25_sae_model_hit@20')),
                sae_mrr=fmt(run[stage].get('sae_model_mrr@20')),
                d_sae_mrr=fmt(deltas.get('sae_model_mrr@20')),
                sae_hit=fmt(run[stage].get('sae_model_hit@20')),
                short_gate=run.get('short_gate', {}).get('status', 'baseline'),
                clean_beat=run.get('clean_beat', {}).get('status', 'baseline'),
            ),
        )
    return rows


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        '# Q1-DATA sampling / hard-negative short-gate report',
        '',
        '## Conclusion',
        '',
        f"- Budget: {payload['budget']}",
        f"- Recommendation: `{payload['recommendation']}`.",
        f"- Best complete final selection: `{payload['best_complete_final_selection']}`.",
        '- Clean beaters: `{}`.'.format(', '.join(payload['clean_beaters']) or 'none'),
        '',
        '## Final metrics',
        '',
        *result_table(payload, 'final'),
        '',
        '## Best metrics',
        '',
        *result_table(payload, 'best'),
        '',
        '## Gate rules',
        '',
        '- Short gate: selection delta >= -0.005; BM25+SAE MRR@20 delta >= -0.005; SAE MRR@20 delta >= -0.015.',
        '- Clean beat: selection > clean, BM25+SAE MRR@20 >= clean, SAE MRR@20 within short-gate tolerance.',
        '',
        '## Artifact paths',
        '',
        '| label | events.jsonl |',
        '| --- | --- |',
    ]
    for run in [payload['baseline'], *payload['runs']]:
        lines.append(f"| {run['label']} | `{run['events_path']}` |")
    return '\n'.join(lines) + '\n'


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> None:
    args = parse_args()
    baseline_label, baseline_dir = parse_label_path(args.baseline)
    run_items = [parse_label_path(value) for value in args.run]
    if not run_items:
        run_items = list(DEFAULT_RUNS)

    baseline = summarize_run(baseline_label, baseline_dir, budget=args.budget)
    baseline['final_delta_vs_baseline'] = {key: 0.0 for key in METRIC_KEYS}
    baseline['best_delta_vs_baseline'] = {key: 0.0 for key in METRIC_KEYS}

    runs = [
        summarize_run(label, path, budget=args.budget)
        for label, path in run_items
    ]
    payload = build_payload(
        baseline,
        runs,
        output_dir=args.output_dir,
        budget=args.budget,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'q1data_sampling_report.json', payload)
    (args.output_dir / 'summary.md').write_text(
        render_summary(payload),
        encoding='utf-8',
    )
    print(str(args.output_dir))


if __name__ == '__main__':
    main()
