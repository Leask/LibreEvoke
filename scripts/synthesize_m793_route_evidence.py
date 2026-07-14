#!/usr/bin/env python3
"""Synthesize recent II-42 route evidence into a next-stage decision.

M793 is not another scorer tweak.  It reads recent auditable JSON artifacts and
normalizes them into a route-family evidence matrix so the next experiment is
chosen by data instead of by repeatedly swapping small objectives.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_JSON = Path('ii42-m793-route-evidence-and-next-stage.json')
DEFAULT_OUTPUT_MD = Path('docs/research-reports/m0700-m0799/ii42-m793-route-evidence-and-next-stage-report.md')

METRICS = (
    'map_at_100',
    'ndcg_at_10',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
    'dense_overlap_at_100',
)


@dataclass(frozen=True)
class Artifact:
    key: str
    path: Path


ARTIFACTS = (
    Artifact('m617', Path(
        'runs/m617_p1p3_recovery_ranker_v1/m617_recovery_ranker.json',
    )),
    Artifact('m629', Path(
        'runs/m629_p1p3_native_replay_cross_shared15_v1/'
        'm629_p1p3_native_replay_cross.json',
    )),
    Artifact('m630', Path(
        'runs/m630_p1p4_dense_calibrated_scorer_smoke_anchor010_v1/'
        'm630_p1p4_dense_calibrated_replay.json',
    )),
    Artifact('m752_o100', Path(
        'runs/m752_full_query_o100_filter_shared15_v1/m743_summary.json',
    )),
    Artifact('m752_o128p99', Path(
        'runs/m752_full_query_o128p99_filter_shared15_v1/m743_summary.json',
    )),
    Artifact('m758_top16', Path(
        'runs/m758_deterministic_context_top16_v1/'
        'ii42-m758-deterministic-context-top16.json',
    )),
    Artifact('m768', Path('ii42-m768-multiseed-rank-trace-calibration.json')),
    Artifact('m777', Path('ii42-m777-damage-bounded-policy-fast.json')),
    Artifact('m779', Path('ii42-m779-stable-bundle-oracle.json')),
    Artifact('m780', Path('ii42-m780-bundle-accept-selector.json')),
    Artifact('m787', Path('ii42-m787-interaction-delta-surface.json')),
    Artifact('m788', Path('ii42-m788-generated-delta-frontier.json')),
    Artifact('m789', Path('ii42-m789-generated-delta-query-safety.json')),
    Artifact('m790', Path('ii42-m790-vector-delta-target-oracle-shared15.json')),
    Artifact('m791', Path(
        'ii42-m791-protected-projection-delta-oracle-shared15.json',
    )),
    Artifact('m792', Path(
        'ii42-m792-dense-constrained-utility-compiler-preserved-smoke.json',
    )),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M793 route-family evidence synthesis.',
    )
    parser.add_argument('--output-json', type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument('--output-md', type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected JSON object')
    return payload


def f(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_path(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def delta_from_pair(
    baseline: dict[str, Any] | None,
    candidate: dict[str, Any] | None,
) -> dict[str, float]:
    baseline = baseline or {}
    candidate = candidate or {}
    output: dict[str, float] = {}
    for key in METRICS:
        if key in baseline or key in candidate:
            output[key] = f(candidate.get(key)) - f(baseline.get(key))
    return output


def metric_delta_from_payload(
    payload: dict[str, Any],
    baseline_path: tuple[str, ...],
    candidate_path: tuple[str, ...],
) -> dict[str, float]:
    baseline = get_path(payload, baseline_path)
    candidate = get_path(payload, candidate_path)
    return delta_from_pair(
        baseline if isinstance(baseline, dict) else None,
        candidate if isinstance(candidate, dict) else None,
    )


def direct_delta(payload: dict[str, Any], path: tuple[str, ...]) -> dict[str, float]:
    row = get_path(payload, path)
    if not isinstance(row, dict):
        return {}
    return {
        key: f(row.get(key))
        for key in METRICS
        if key in row
    }


def normalize_delta_keys(delta: dict[str, Any]) -> dict[str, float]:
    output: dict[str, float] = {}
    for key in METRICS:
        if key in delta:
            output[key] = f(delta.get(key))
        delta_key = f'delta_{key}'
        if delta_key in delta:
            output[key] = f(delta.get(delta_key))
    return output


def best_clean_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    clean = [
        row
        for row in candidates
        if get_path(row, ('test', 'all_gate')) is True
        and get_path(row, ('test', 'all_no_negative_tasks')) is True
    ]
    if not clean:
        return None
    return max(clean, key=lambda row: f(get_path(row, ('test', 'mean_utility'))))


def best_candidate_any(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    return max(candidates, key=lambda row: f(get_path(row, ('test', 'mean_utility'))))


def entry(
    *,
    run: str,
    family: str,
    status: str,
    evidence: str,
    delta: dict[str, float] | None = None,
    gate: bool | None = None,
    clean: bool | None = None,
    applied: float | None = None,
    decision: str = '',
    next_use: str = '',
) -> dict[str, Any]:
    return {
        'applied': applied,
        'clean': clean,
        'decision': decision,
        'delta': delta or {},
        'evidence': evidence,
        'family': family,
        'gate': gate,
        'next_use': next_use,
        'run': run,
        'status': status,
    }


def add_scorer_entries(
    entries: list[dict[str, Any]],
    payloads: dict[str, dict[str, Any]],
) -> None:
    payload = payloads.get('m617')
    if payload:
        entries.append(entry(
            run='M617',
            family='global scorer/reranker',
            status='stop',
            evidence='selected split only; report shows full-tail replay collapses or tiny gains',
            delta=metric_delta_from_payload(
                payload,
                ('baseline', 'macro'),
                ('m617_ranker', 'macro'),
            ),
            gate=str(payload.get('gate_status')) == 'split_gate_passed',
            decision=str(payload.get('gate_status') or ''),
            next_use='diagnostic feature baseline only',
        ))
    payload = payloads.get('m629')
    if payload:
        entries.append(entry(
            run='M629-B',
            family='native-boundary scorer',
            status='stop',
            evidence='full shared15 native replay is safe but too small',
            delta=metric_delta_from_payload(
                payload,
                ('baseline', 'macro'),
                ('m629_ranker', 'macro'),
            ),
            gate=True,
            applied=f(get_path(
                payload,
                (
                    'm629_ranker',
                    'promotion_counts',
                    'under_ranked_positive_promoted',
                ),
            )),
            next_use='use as lower bound for any future scorer route',
        ))
    payload = payloads.get('m630')
    if payload:
        entries.append(entry(
            run='M630 anchor0.10',
            family='dense-calibrated scorer',
            status='stop',
            evidence='fits dense KL/MAP but has zero Recall movement',
            delta=metric_delta_from_payload(
                payload,
                ('baseline', 'macro'),
                ('candidate', 'macro'),
            ),
            gate=False,
            decision=str(payload.get('gate_status') or ''),
            next_use='keep as score-geometry diagnostic only',
        ))


def add_native_context_entries(
    entries: list[dict[str, Any]],
    payloads: dict[str, dict[str, Any]],
) -> None:
    for key, label in (
        ('m752_o100', 'M752 O100'),
        ('m752_o128p99', 'M752 O128p99'),
    ):
        payload = payloads.get(key)
        test = get_path(payload or {}, ('test', 'context'))
        if isinstance(test, dict):
            selected_delta = normalize_delta_keys(test.get('selected_delta') or {})
            gate = all(
                selected_delta.get(metric, 0.0) >= 0.0
                for metric in (
                    'map_at_100',
                    'ndcg_at_10',
                    'mrr_at_20',
                    'candidate_upper_bound',
                    'dense_overlap_at_100',
                )
            )
            entries.append(entry(
                run=label,
                family='native-context proposal policy',
                status='keep_signal',
                evidence='full-query replay, qrels-derived attempt pool',
                delta=selected_delta,
                gate=gate,
                clean=True,
                applied=f(test.get('applied_queries')),
                next_use='preserve native-context interface, remove qrels-derived pool',
            ))
    payload = payloads.get('m758_top16')
    if payload:
        best = payload.get('best')
        if isinstance(best, dict):
            entries.append(entry(
                run='M758 top16',
                family='deterministic native-context policy',
                status='keep_diagnostic',
                evidence='qrels-free policy is safe but split-sensitive later',
                delta=normalize_delta_keys(get_path(best, ('test', 'delta')) or {}),
                gate=bool(get_path(best, ('test', 'gate'))),
                applied=f(get_path(best, ('test', 'applied_queries'))),
                next_use='use rank-trace/context features as safety witnesses',
            ))
    payload = payloads.get('m768')
    if payload:
        entries.append(entry(
            run='M768',
            family='multiseed rank-trace guard',
            status='stop_thresholds',
            evidence='safe only after shrinking to diagnostic scale',
            decision=str(payload.get('decision') or ''),
            next_use='do not threshold-tune; keep rank-trace as feature',
        ))
    payload = payloads.get('m777')
    if payload:
        candidate = best_clean_candidate(payload.get('candidates') or [])
        if candidate:
            entries.append(entry(
                run='M777',
                family='damage-bounded policy',
                status='stop_thresholds',
                evidence='clean but applied count and utility are diagnostic-scale',
                delta=normalize_delta_keys(
                    get_path(candidate, ('test', 'mean_delta')) or {},
                ),
                gate=True,
                clean=True,
                applied=f(get_path(candidate, ('test', 'mean_applied'))),
                next_use='use damage features as veto candidates only',
            ))


def add_bundle_and_delta_entries(
    entries: list[dict[str, Any]],
    payloads: dict[str, dict[str, Any]],
) -> None:
    payload = payloads.get('m779')
    oracle = get_path(payload or {}, ('oracles', 'test', 'query_strict_positive'))
    if isinstance(oracle, dict):
        entries.append(entry(
            run='M779 strict oracle',
            family='stable bundle oracle',
            status='keep_oracle',
            evidence='clean strict-positive oracle, selector not solved',
            delta=normalize_delta_keys(oracle.get('mean_delta') or {}),
            gate=bool(oracle.get('all_gate')),
            clean=bool(oracle.get('all_no_negative_tasks')),
            applied=f(oracle.get('mean_applied')),
            next_use='teacher for proposal generation, not deployable selector',
        ))
    payload = payloads.get('m780')
    candidate = best_clean_candidate(payload.get('candidates') if payload else [])
    if candidate:
        entries.append(entry(
            run='M780',
            family='stable bundle selector',
            status='stop_selector',
            evidence='safe but only diagnostic-scale vs oracle',
            delta=normalize_delta_keys(get_path(candidate, ('test', 'mean_delta')) or {}),
            gate=True,
            clean=True,
            applied=f(get_path(candidate, ('test', 'mean_applied'))),
            next_use='selector failure evidence',
        ))
    payload = payloads.get('m787')
    candidate = best_candidate_any(payload.get('candidates') if payload else [])
    if candidate:
        entries.append(entry(
            run='M787',
            family='generated-delta surface',
            status='stop',
            evidence='dev clean but test not clean',
            delta=normalize_delta_keys(get_path(candidate, ('test', 'mean_delta')) or {}),
            gate=bool(get_path(candidate, ('test', 'all_gate'))),
            clean=bool(get_path(candidate, ('test', 'all_no_negative_tasks'))),
            applied=f(get_path(candidate, ('test', 'mean_applied'))),
            next_use='do not continue bounded output-level surface',
        ))
    payload = payloads.get('m788')
    if payload:
        for result in payload.get('results') or []:
            if not isinstance(result, dict):
                continue
            clean = result.get('best_clean_map')
            recall = result.get('best_recall_any')
            model = str(result.get('model') or 'unknown')
            if isinstance(clean, dict):
                entries.append(entry(
                    run=f'M788 {model} clean',
                    family='generated-delta frontier',
                    status='stop_boundary',
                    evidence='clean MAP exists, clean Recall boundary absent',
                    delta=normalize_delta_keys(clean),
                    gate=bool(clean.get('all_gate')),
                    clean=bool(clean.get('all_no_negative_tasks')),
                    applied=f(clean.get('mean_applied')),
                    next_use='ranking-only signal; not boundary compiler',
                ))
            if isinstance(recall, dict):
                entries.append(entry(
                    run=f'M788 {model} recall-any',
                    family='generated-delta frontier',
                    status='reject_unsafe',
                    evidence='Recall movement spends overlap/MAP',
                    delta=normalize_delta_keys(recall),
                    gate=bool(recall.get('all_gate')),
                    clean=bool(recall.get('all_no_negative_tasks')),
                    applied=f(recall.get('mean_applied')),
                    next_use='negative boundary evidence',
                ))
    payload = payloads.get('m789')
    if payload:
        entries.append(entry(
            run='M789',
            family='per-query generated-delta safety',
            status='stop_boundary',
            evidence=str(payload.get('decision') or ''),
            next_use='no clean boundary positives; move away from row-mixed deltas',
        ))


def add_vector_compiler_entries(
    entries: list[dict[str, Any]],
    payloads: dict[str, dict[str, Any]],
) -> None:
    payload = payloads.get('m790')
    if payload:
        for result in payload.get('results') or []:
            if isinstance(result, dict):
                entries.append(entry(
                    run=f"M790 {result.get('mode')}",
                    family='vector-delta target oracle',
                    status='ranking_teacher_only',
                    evidence='large ranking gain but no clean boundary targets',
                    delta=normalize_delta_keys(result.get('delta') or {}),
                    clean=f(get_path(result, ('counts', 'clean_boundary'))) > 0,
                    applied=f(get_path(result, ('counts', 'eligible'))),
                    decision=str(payload.get('decision') or ''),
                    next_use='use as ranking teacher only, not first-stage proof',
                ))
    payload = payloads.get('m791')
    if payload:
        best = None
        for result in payload.get('results') or []:
            if not isinstance(result, dict):
                continue
            if best is None or f(get_path(result, ('delta', 'dense_overlap_at_100'))) > f(
                get_path(best, ('delta', 'dense_overlap_at_100')),
            ):
                best = result
        if best:
            entries.append(entry(
                run=f"M791 protected{best.get('protected_count')}",
                family='protected vector projection',
                status='ranking_teacher_only',
                evidence='projection reduces overlap spend but no clean boundary',
                delta=normalize_delta_keys(best.get('delta') or {}),
                clean=f(get_path(best, ('counts', 'clean_boundary'))) > 0,
                applied=f(get_path(best, ('counts', 'eligible'))),
                next_use='teacher for ranking-side loss only',
            ))
    payload = payloads.get('m792')
    if payload:
        entries.append(entry(
            run='M792 preserved smoke',
            family='small residual compiler',
            status='stop_scale',
            evidence='near-no-op utility and still spends dense overlap',
            delta=normalize_delta_keys(get_path(payload, ('test', 'delta')) or {}),
            gate=bool(get_path(payload, ('test', 'gate'))),
            clean=not bool(get_path(payload, ('test', 'negative_tasks'))),
            next_use='do not scale this simple compiler architecture',
        ))


def route_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    family_rows: dict[str, list[dict[str, Any]]] = {}
    for row in entries:
        family_rows.setdefault(str(row['family']), []).append(row)

    output: dict[str, Any] = {}
    for family, rows in sorted(family_rows.items()):
        clean_rows = [
            row
            for row in rows
            if row.get('gate') is True and row.get('clean') is not False
        ]
        best_map = max(
            (f(get_path(row, ('delta', 'map_at_100'))) for row in rows),
            default=0.0,
        )
        best_recall = max(
            (f(get_path(row, ('delta', 'recall_at_100'))) for row in rows),
            default=0.0,
        )
        output[family] = {
            'best_map_delta': best_map,
            'best_recall_delta': best_recall,
            'clean_row_count': len(clean_rows),
            'entry_count': len(rows),
            'statuses': sorted({str(row['status']) for row in rows}),
        }
    return output


def recommendations(summary: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            'action': 'stop',
            'route': 'global scorer / dense-calibrated scorer / small residual compiler',
            'reason': (
                'M617/M629/M630/M792 repeatedly show safe but tiny gains or '
                'overlap-spending movement.'
            ),
        },
        {
            'action': 'keep',
            'route': 'native-context interface and rank-trace/damage witnesses',
            'reason': (
                'M752/M758 prove qrels-free or near-deployable context can move '
                'MAP/NDCG safely, even if threshold tuning saturates.'
            ),
        },
        {
            'action': 'keep_as_teacher',
            'route': 'M779 stable bundle oracle and M790/M791 vector targets',
            'reason': (
                'They expose useful utility targets, but selectors/compilers '
                'cannot deploy them safely yet.'
            ),
        },
        {
            'action': 'next',
            'route': 'M794 context-bundle proposal generator',
            'reason': (
                'Change proposal generation, not thresholding: generate fewer, '
                'higher-quality query-local bundle proposals, then gate them with '
                'native context, rank-trace, and damage witnesses.'
            ),
        },
    ]


def build_payload() -> dict[str, Any]:
    payloads = {
        artifact.key: loaded
        for artifact in ARTIFACTS
        if (loaded := load_json(artifact.path)) is not None
    }
    entries: list[dict[str, Any]] = []
    add_scorer_entries(entries, payloads)
    add_native_context_entries(entries, payloads)
    add_bundle_and_delta_entries(entries, payloads)
    add_vector_compiler_entries(entries, payloads)
    summary = route_summary(entries)
    return {
        'artifacts_loaded': {
            artifact.key: str(artifact.path)
            for artifact in ARTIFACTS
            if artifact.key in payloads
        },
        'created_at_unix': time.time(),
        'decision': (
            'M793 stops repeated scorer/delta micro-tuning and promotes a new '
            'proposal-generation route: context-bundle proposals with native '
            'feedback guards.'
        ),
        'entries': entries,
        'recommendations': recommendations(summary),
        'schema': 'm793_route_evidence_synthesis_v1',
        'summary': summary,
    }


def fmt_delta(row: dict[str, Any], key: str) -> str:
    value = get_path(row, ('delta', key))
    if value is None:
        return ''
    return f'{f(value):+.6f}'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M793 Route Evidence And Next Stage',
        '',
        f"Decision: {payload['decision']}",
        '',
        '## Route Evidence Matrix',
        '',
        '| Run | Family | Status | Gate | Clean | Applied | dMAP | dNDCG | '
        'dRecall | dMRR | dCUB | dO@100 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ]
    for row in payload['entries']:
        gate = '' if row.get('gate') is None else str(int(bool(row.get('gate'))))
        clean = '' if row.get('clean') is None else str(int(bool(row.get('clean'))))
        applied = '' if row.get('applied') is None else f"{f(row['applied']):.1f}"
        lines.append(
            f"| `{row['run']}` | {row['family']} | `{row['status']}` | "
            f"{gate} | {clean} | {applied} | "
            f"{fmt_delta(row, 'map_at_100')} | "
            f"{fmt_delta(row, 'ndcg_at_10')} | "
            f"{fmt_delta(row, 'recall_at_100')} | "
            f"{fmt_delta(row, 'mrr_at_20')} | "
            f"{fmt_delta(row, 'candidate_upper_bound')} | "
            f"{fmt_delta(row, 'dense_overlap_at_100')} |"
        )

    lines.extend([
        '',
        '## Family Summary',
        '',
        '| Family | Entries | Clean rows | Best dMAP | Best dRecall | Statuses |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for family, row in payload['summary'].items():
        statuses = ', '.join(f'`{status}`' for status in row['statuses'])
        lines.append(
            f"| {family} | {row['entry_count']} | {row['clean_row_count']} | "
            f"{row['best_map_delta']:+.6f} | "
            f"{row['best_recall_delta']:+.6f} | {statuses} |"
        )

    lines.extend([
        '',
        '## Recommendations',
        '',
        '| Action | Route | Reason |',
        '| --- | --- | --- |',
    ])
    for row in payload['recommendations']:
        lines.append(
            f"| `{row['action']}` | {row['route']} | {row['reason']} |"
        )

    lines.extend([
        '',
        '## M794 Proposed Gate',
        '',
        'The next experiment should not train another global scorer or replay '
        'another threshold sweep.  It should change the proposal surface:',
        '',
        '1. Generate query-local bundle proposals from stable bundle atoms and '
        'interaction-witness features.',
        '2. Score each proposal with native-context, rank-trace, and damage '
        'witness features before accepting it.',
        '3. Evaluate first on the existing three-surface smoke, then only expand '
        'to shared15 if all surfaces have non-negative MAP/NDCG/MRR/CUB/O@100 '
        'and the applied count is materially above M768/M777 diagnostic scale.',
        '',
        'Stop if M794 cannot beat M768/M777 by at least 5x while staying clean, '
        'or if gains only appear through qrels-derived oracle selection.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = build_payload()
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'entries': len(payload['entries']),
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'recommendation': payload['recommendations'][-1],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
