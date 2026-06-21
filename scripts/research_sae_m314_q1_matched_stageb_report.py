#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-m314-matched-stageb-report-v1',
)

DEFAULT_RUNS = (
    (
        'new_b2000',
        'new',
        2000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b2000-clean-ce-v1'),
    ),
    (
        'old_b2000',
        'old',
        2000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b2000-clean-ce-v1'),
    ),
    (
        'new_b5000',
        'new',
        5000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b5000-clean-ce-v1'),
    ),
    (
        'old_b5000',
        'old',
        5000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b5000-clean-ce-v1'),
    ),
    (
        'new_b9000',
        'new',
        9000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1'),
    ),
    (
        'old_b9000',
        'old',
        9000,
        Path('/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1'),
    ),
)

INIT_ORDER = ('new', 'old')
METRIC_KEYS = (
    'selection_metric',
    'bm25_sae_model_mrr@20',
    'bm25_sae_model_hit@20',
    'sae_model_mrr@20',
    'sae_model_hit@20',
    'loss',
    'elapsed_seconds',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize Q1 matched Stage-B clean CE runs.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        metavar='LABEL:INIT:BUDGET:PATH',
        help='Replacement run list entry. Repeatable; if set, defaults are not used.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print configured runs and artifact existence without writing reports.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        event = json.loads(line)
        event['_line_number'] = line_number
        events.append(event)
    return events


def parse_runs(values: list[str]) -> list[dict[str, Any]]:
    raw_runs: list[tuple[str, str, int, Path]]
    if values:
        raw_runs = []
        for value in values:
            parts = value.split(':', 3)
            if len(parts) != 4:
                raise ValueError(
                    '--run must be LABEL:INIT:BUDGET:PATH, got ' + repr(value),
                )
            label, init, budget_text, path_text = parts
            if init not in INIT_ORDER:
                raise ValueError('INIT must be one of new, old, got ' + repr(init))
            raw_runs.append((label, init, int(budget_text), Path(path_text)))
    else:
        raw_runs = list(DEFAULT_RUNS)
    return [
        {
            'label': label,
            'init': init,
            'budget': budget,
            'path': path,
        }
        for label, init, budget, path in raw_runs
    ]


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


def extract_event_metrics(event: dict[str, Any] | None) -> dict[str, Any]:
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


def summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(run['path'])
    events_path = run_dir / 'events.jsonl'
    summary_path = run_dir / 'bm25sae_stageb_summary.json'
    events = read_events(events_path)
    summary = read_json(summary_path) if summary_path.exists() else {}
    best_event = select_best_event(events)
    final_event, final_source = select_final_event(events, budget=int(run['budget']))
    return {
        'label': run['label'],
        'init': run['init'],
        'budget': run['budget'],
        'run_dir': str(run_dir),
        'events_path': str(events_path),
        'summary_path': str(summary_path) if summary_path.exists() else None,
        'event_count': len(events),
        'summary_best_step': (summary.get('best_event') or {}).get('step')
        if isinstance(summary.get('best_event'), dict)
        else None,
        'summary_best_metric': summary.get('best_metric'),
        'best_step': best_event.get('step') if best_event else None,
        'final_step': final_event.get('step') if final_event else None,
        'final_source': final_source,
        'best': extract_event_metrics(best_event),
        'final': extract_event_metrics(final_event),
    }


def compare_metric(old: dict[str, Any], new: dict[str, Any], key: str) -> float | None:
    old_value = old.get(key)
    new_value = new.get(key)
    if old_value is None or new_value is None:
        return None
    return float(old_value) - float(new_value)


def build_comparisons(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_budget_init = {
        (int(run['budget']), str(run['init'])): run
        for run in runs
    }
    comparisons = []
    for budget in sorted({int(run['budget']) for run in runs}):
        new = by_budget_init.get((budget, 'new'))
        old = by_budget_init.get((budget, 'old'))
        if not new or not old:
            comparisons.append({
                'budget': budget,
                'missing': [
                    init
                    for init, run in (('new', new), ('old', old))
                    if run is None
                ],
            })
            continue
        entry: dict[str, Any] = {
            'budget': budget,
            'new_label': new['label'],
            'old_label': old['label'],
            'best': {},
            'final': {},
        }
        for stage in ('best', 'final'):
            entry[stage] = {
                'new': new[stage],
                'old': old[stage],
                'old_minus_new': {
                    key: compare_metric(old[stage], new[stage], key)
                    for key in METRIC_KEYS
                },
            }
        comparisons.append(entry)
    return comparisons


def gate_status(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    budget_9000 = next(
        (
            comparison
            for comparison in comparisons
            if comparison.get('budget') == 9000 and 'missing' not in comparison
        ),
        None,
    )
    if budget_9000 is None:
        return {
            'name': 'Stage-B full gate',
            'status': 'fail',
            'reason': 'missing 9000 new/old comparison',
        }
    checks = {}
    for stage in ('best', 'final'):
        delta = budget_9000[stage]['old_minus_new'].get('selection_metric')
        checks[stage] = {
            'old_minus_new_selection_metric': delta,
            'new_gt_old': delta is not None and delta < 0.0,
        }
    passed = all(check['new_gt_old'] for check in checks.values())
    return {
        'name': 'Stage-B full gate',
        'status': 'pass' if passed else 'fail',
        'rule': '9000 best and final selection_metric must have new > old',
        'checks': checks,
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'NA'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def comparison_table(comparisons: list[dict[str, Any]], stage: str) -> list[str]:
    rows = [
        '| budget | new step | old step | new sel | old sel | old-new sel | '
        'new bm25+sae mrr@20 | old bm25+sae mrr@20 | old-new mrr@20 | '
        'new bm25+sae hit@20 | old bm25+sae hit@20 | old-new hit@20 | '
        'new sae mrr@20 | old sae mrr@20 | old-new sae mrr@20 | '
        'new sae hit@20 | old sae hit@20 | old-new sae hit@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for comparison in comparisons:
        if 'missing' in comparison:
            rows.append(
                '| {budget} | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | '
                'NA | NA | NA | NA | NA | NA |'.format(
                    budget=comparison['budget'],
                ),
            )
            continue
        new = comparison[stage]['new']
        old = comparison[stage]['old']
        delta = comparison[stage]['old_minus_new']
        rows.append(
            '| {budget} | {new_step} | {old_step} | {new_sel} | {old_sel} | {delta_sel} | '
            '{new_mrr} | {old_mrr} | {delta_mrr} | {new_hit} | {old_hit} | {delta_hit} | '
            '{new_sae_mrr} | {old_sae_mrr} | {delta_sae_mrr} | '
            '{new_sae_hit} | {old_sae_hit} | {delta_sae_hit} |'.format(
                budget=comparison['budget'],
                new_step=fmt(new.get('step')),
                old_step=fmt(old.get('step')),
                new_sel=fmt(new.get('selection_metric')),
                old_sel=fmt(old.get('selection_metric')),
                delta_sel=fmt(delta.get('selection_metric')),
                new_mrr=fmt(new.get('bm25_sae_model_mrr@20')),
                old_mrr=fmt(old.get('bm25_sae_model_mrr@20')),
                delta_mrr=fmt(delta.get('bm25_sae_model_mrr@20')),
                new_hit=fmt(new.get('bm25_sae_model_hit@20')),
                old_hit=fmt(old.get('bm25_sae_model_hit@20')),
                delta_hit=fmt(delta.get('bm25_sae_model_hit@20')),
                new_sae_mrr=fmt(new.get('sae_model_mrr@20')),
                old_sae_mrr=fmt(old.get('sae_model_mrr@20')),
                delta_sae_mrr=fmt(delta.get('sae_model_mrr@20')),
                new_sae_hit=fmt(new.get('sae_model_hit@20')),
                old_sae_hit=fmt(old.get('sae_model_hit@20')),
                delta_sae_hit=fmt(delta.get('sae_model_hit@20')),
            ),
        )
    return rows


def render_summary(payload: dict[str, Any]) -> str:
    gate = payload['gate']
    lines = [
        '# M314 Q1 matched Stage-B report',
        '',
        '## Conclusion',
        '',
        '- Stage-B full gate: {status}.'.format(status=gate['status']),
        '- Gate rule: 9000 best and final selection_metric require new > old.',
        '- Deltas are old_minus_new, so positive values favor old and negative values favor new.',
        '',
        '## Best comparison',
        '',
        *comparison_table(payload['comparisons'], 'best'),
        '',
        '## Final comparison',
        '',
        *comparison_table(payload['comparisons'], 'final'),
        '',
        '## Run artifact paths',
        '',
        '| label | init | budget | events.jsonl | summary.json |',
        '| --- | --- | ---: | --- | --- |',
    ]
    for run in payload['runs']:
        lines.append(
            '| {label} | {init} | {budget} | `{events}` | `{summary}` |'.format(
                label=run['label'],
                init=run['init'],
                budget=run['budget'],
                events=run['events_path'],
                summary=run['summary_path'] or 'NA',
            ),
        )
    lines.extend([
        '',
        '## Gate',
        '',
        '- Status: {status}'.format(status=gate['status']),
        '- Rule: {rule}'.format(rule=gate.get('rule', gate.get('reason', 'NA'))),
    ])
    for stage, check in gate.get('checks', {}).items():
        lines.append(
            '- {stage}: old_minus_new selection_metric = {delta}; new_gt_old = {passed}'.format(
                stage=stage,
                delta=fmt(check.get('old_minus_new_selection_metric')),
                passed=check.get('new_gt_old'),
            ),
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    run_configs = parse_runs(args.run)
    if args.dry_run:
        for run in run_configs:
            run_dir = Path(run['path'])
            print(
                '{label}\t{init}\t{budget}\t{events}\t{summary}'.format(
                    label=run['label'],
                    init=run['init'],
                    budget=run['budget'],
                    events=(run_dir / 'events.jsonl').exists(),
                    summary=(run_dir / 'bm25sae_stageb_summary.json').exists(),
                ),
            )
        return

    runs = [summarize_run(run) for run in run_configs]
    comparisons = build_comparisons(runs)
    payload = {
        'report': 'm314_q1_matched_stageb_report',
        'output_dir': str(args.output_dir),
        'runs': runs,
        'comparisons': comparisons,
        'gate': gate_status(comparisons),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm314_q1_matched_stageb_report.json', payload)
    (args.output_dir / 'summary.md').write_text(
        render_summary(payload),
        encoding='utf-8',
    )
    print(str(args.output_dir))


if __name__ == '__main__':
    main()
