#!/usr/bin/env python3
"""M821 proposal-diversity rebuild smoke.

M820 showed that the residual M816 failure is not selector-side: the
remaining no-safe nfcorpus queries only had near-identical generated-bundle
families.  M821 therefore rebuilds the proposal pool with more query-local
single-coordinate families and tests only the oracle ceiling.  No selector is
trained here.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m794_context_bundle_proposal_generator import (  # noqa: E402
    evaluate_generated_bundles,
    load_scale_rows,
    parse_surface,
    passes_single_filter,
    query_key,
)
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
)
from audit_m815_pairwise_oracle_separability import (  # noqa: E402
    grouped_rows,
    is_safe_positive,
    utility,
)
from audit_m819_residual_proposal_teacher import (  # noqa: E402
    score_eval_groups,
    selected_items,
    selected_map,
    train_state,
)
from audit_m779_stable_bundle_oracle import metric_deltas  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m758_deterministic_context_policy import (  # noqa: E402
    SCORE_NAMES,
    score_row,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
    parser.add_argument('--surface', action='append', required=True)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument(
        '--tasks',
        default=(
            'nfcorpus,scifact,fiqa,arguana,scidocs,trec-covid,'
            'cqadupstack,webis-touche2020'
        ),
    )
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--candidate-k', type=int, default=512)
    parser.add_argument('--eval-top-k', type=int, default=1000)
    parser.add_argument('--boundary-top-k', type=int, default=100)
    parser.add_argument('--max-train-queries-per-task', type=int, default=96)
    parser.add_argument('--max-dev-queries-per-task', type=int, default=48)
    parser.add_argument('--max-test-queries-per-task', type=int, default=64)
    parser.add_argument('--train-fraction', type=float, default=0.6)
    parser.add_argument('--dev-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=8211)
    parser.add_argument('--threshold-floor', type=float, default=0.50)
    parser.add_argument('--ranker-model', default='hgb', choices=['hgb', 'logistic'])
    parser.add_argument(
        '--abstain-model',
        default='hgb',
        choices=['hgb', 'logistic', 'consensus'],
    )
    parser.add_argument(
        '--existence-model',
        default='hgb',
        choices=['hgb', 'logistic'],
    )
    parser.add_argument(
        '--combine',
        default='product',
        choices=['product', 'min', 'existence_only'],
    )
    parser.add_argument('--include-crossing-rows', action='store_true')
    parser.add_argument('--max-losers-per-query', type=int, default=12)
    parser.add_argument('--local-single-count', type=int, default=24)
    parser.add_argument('--max-bundles-per-query', type=int, default=96)
    parser.add_argument('--max-total-scale', type=float, default=0.12)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.002)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument(
        '--proposal-mode',
        action='append',
        choices=['same_direction', 'mixed_direction'],
    )
    parser.add_argument(
        '--title',
        default='M821 Proposal-Diversity Rebuild Smoke',
    )
    return parser.parse_args()


def atom_identity(row: dict[str, Any]) -> tuple[int, float, float]:
    return int(row['dim']), float(row['direction']), float(row['scale'])


def bundle_identity(bundle: dict[str, Any]) -> tuple[tuple[int, float, float], ...]:
    return tuple(zip(
        [int(value) for value in bundle['dims']],
        [float(value) for value in bundle['directions']],
        [float(value) for value in bundle['scales']],
        strict=True,
    ))


def canonical_bundle(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    score_names: Sequence[str],
) -> dict[str, Any]:
    scores = {
        score_name: (
            score_row(left, score_name)
            + score_row(right, score_name)
        )
        for score_name in score_names
    }
    best_name, best_score = max(scores.items(), key=lambda item: item[1])
    atoms = sorted([atom_identity(left), atom_identity(right)])
    dims = [atom[0] for atom in atoms]
    directions = [atom[1] for atom in atoms]
    scales = [atom[2] for atom in atoms]
    return {
        'accepted_train_count': int(
            left.get('accepted_train_count', 0) or 0
        ) + int(right.get('accepted_train_count', 0) or 0),
        'best_train_count': int(
            left.get('best_train_count', 0) or 0
        ) + int(right.get('best_train_count', 0) or 0),
        'dims': dims,
        'directions': directions,
        'generator_score': float(best_score),
        'proposal_score_family': best_name,
        'scales': scales,
        'source_scores': [
            float(score_row(left, best_name)),
            float(score_row(right, best_name)),
        ],
        'total_scale': float(sum(abs(scale) for scale in scales)),
    }


def ranked_single_pool(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    score_names: Sequence[str],
) -> list[dict[str, Any]]:
    pool: dict[tuple[int, float, float], dict[str, Any]] = {}
    for score_name in score_names:
        ranked = sorted(
            rows,
            key=lambda row: (
                -score_row(row, score_name),
                int(row['dim']),
                float(row['scale']),
            ),
        )[:args.local_single_count]
        for row in ranked:
            key = atom_identity(row)
            if key not in pool:
                pool[key] = row
    return list(pool.values())


def build_diverse_query_bundles(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    allow_mixed_direction: bool,
    score_names: Sequence[str],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if passes_single_filter(row, args):
            grouped[query_key(row)].append(row)

    output: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key, query_rows in grouped.items():
        singles = ranked_single_pool(
            query_rows,
            args=args,
            score_names=score_names,
        )
        bundles: dict[tuple[tuple[int, float, float], ...], dict[str, Any]] = {}
        for left, right in itertools.combinations(singles, 2):
            if int(left['dim']) == int(right['dim']):
                continue
            if (
                not allow_mixed_direction
                and float(left['direction']) != float(right['direction'])
            ):
                continue
            bundle = canonical_bundle(left, right, score_names=score_names)
            if bundle['total_scale'] > args.max_total_scale:
                continue
            identity = bundle_identity(bundle)
            if (
                identity not in bundles
                or bundle['generator_score'] > bundles[identity]['generator_score']
            ):
                bundles[identity] = bundle
        ranked = sorted(
            bundles.values(),
            key=lambda row: (
                -float(row['generator_score']),
                float(row['total_scale']),
                row['dims'],
                row['directions'],
            ),
        )
        output[key] = ranked[:args.max_bundles_per_query]
    return output


def wrap_generated_rows(
    *,
    generated_rows: list[dict[str, Any]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    surface_name: str,
) -> list[dict[str, Any]]:
    output = []
    for row in generated_rows:
        key = (
            str(row['task']),
            str(row['query_id']),
            str(row['split']),
            'm549_frozen',
        )
        delta = metric_deltas(row, query_rows[key])
        output.append({
            'delta': delta,
            'query_id': str(row['query_id']),
            'row': row,
            'split': str(row['split']),
            'surface': surface_name,
            'task': str(row['task']),
        })
    return output


def expanded_groups_for_mode(
    *,
    args: argparse.Namespace,
    allow_mixed_direction: bool,
    query_rows_by_surface: dict[
        str,
        dict[tuple[str, str, str, str], dict[str, Any]],
    ],
    score_names: Sequence[str],
    surface_specs: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str, str], list[dict[str, Any]]], dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    stats: dict[str, Any] = {}
    for spec in surface_specs:
        scale_rows = load_scale_rows(spec['scale_rows'])
        bundles = build_diverse_query_bundles(
            scale_rows,
            allow_mixed_direction=allow_mixed_direction,
            args=args,
            score_names=score_names,
        )
        generated = evaluate_generated_bundles(
            args=args,
            bundles_by_query=bundles,
            query_rows=query_rows_by_surface[spec['name']],
            surface_name=spec['name'],
        )
        wrapped = wrap_generated_rows(
            generated_rows=generated[args.eval_split],
            query_rows=query_rows_by_surface[spec['name']],
            surface_name=spec['name'],
        )
        for row in wrapped:
            key = (spec['name'], row['task'], row['query_id'])
            groups.setdefault(key, []).append(row)
        bundle_counts = [len(value) for value in bundles.values()]
        stats[spec['name']] = {
            'bundle_count': int(sum(bundle_counts)),
            'eval_candidate_count': len(wrapped),
            'max_bundles_per_query': int(max(bundle_counts or [0])),
            'mean_bundles_per_query': float(np.mean(bundle_counts))
            if bundle_counts
            else 0.0,
            'query_count': len(bundle_counts),
        }
    return groups, stats


def merge_group_maps(
    left: dict[tuple[str, str, str], list[dict[str, Any]]],
    right: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    output: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key in set(left) | set(right):
        output[key] = list(left.get(key, [])) + list(right.get(key, []))
    return output


def best_safe_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    safe_rows = [row for row in rows if is_safe_positive(row)]
    if not safe_rows:
        return None
    safe_rows.sort(key=lambda row: utility(row['delta']), reverse=True)
    return safe_rows[0]


def dim_family_count(rows: list[dict[str, Any]]) -> int:
    families = {
        tuple(sorted(int(dim) for dim in row['row'].get('dims', [])))
        for row in rows
    }
    return len(families)


def candidate_identity(row: dict[str, Any]) -> tuple[tuple[int, float, float], ...]:
    data = row['row']
    return tuple(zip(
        [int(value) for value in data.get('dims', [])],
        [float(value) for value in data.get('directions', [])],
        [float(value) for value in data.get('scales', [])],
        strict=True,
    ))


def expanded_oracle_map(
    items: list[dict[str, Any]],
    expanded_groups: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    selected = {}
    audit_rows = []
    for item in items:
        surface, task, query_id = item['key']
        rows = expanded_groups.get((surface, task, query_id), [])
        best_safe = best_safe_candidate(rows)
        selected_safe = is_safe_positive(item['row'])
        if best_safe is None:
            action = 'drop_no_safe'
        elif (
            selected_safe
            and candidate_identity(item['row']) == candidate_identity(best_safe)
        ):
            action = 'keep_safe'
        elif selected_safe:
            action = 'upgrade_safe'
        else:
            action = 'replace_with_safe'
        if best_safe is not None:
            selected[(task, query_id)] = dict(best_safe['row'])
        audit_rows.append({
            'action': action,
            'best_safe_utility': (
                utility(best_safe['delta']) if best_safe is not None else 0.0
            ),
            'expanded_candidate_count': len(rows),
            'expanded_family_count': dim_family_count(rows),
            'expanded_safe_count': sum(
                1 for row in rows if is_safe_positive(row)
            ),
            'query_id': query_id,
            'selected_safe': selected_safe,
            'selected_utility': utility(item['row']['delta']),
            'surface': surface,
            'task': task,
        })
    return selected, audit_rows


def summarize_audit_rows(audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not audit_rows:
        return {
            'drop_no_safe': 0,
            'expanded_candidate_mean': 0.0,
            'expanded_family_mean': 0.0,
            'expanded_safe_mean': 0.0,
            'replace_with_safe': 0,
            'selected_count': 0,
            'selected_safe_rate': 0.0,
            'upgrade_safe': 0,
        }
    return {
        'drop_no_safe': sum(
            1 for row in audit_rows if row['action'] == 'drop_no_safe'
        ),
        'expanded_candidate_mean': float(np.mean([
            row['expanded_candidate_count'] for row in audit_rows
        ])),
        'expanded_family_mean': float(np.mean([
            row['expanded_family_count'] for row in audit_rows
        ])),
        'expanded_safe_mean': float(np.mean([
            row['expanded_safe_count'] for row in audit_rows
        ])),
        'replace_with_safe': sum(
            1 for row in audit_rows if row['action'] == 'replace_with_safe'
        ),
        'selected_count': len(audit_rows),
        'selected_safe_rate': float(np.mean([
            row['selected_safe'] for row in audit_rows
        ])),
        'upgrade_safe': sum(
            1 for row in audit_rows if row['action'] == 'upgrade_safe'
        ),
    }


def old_selected_items_for_heldout(
    *,
    args: argparse.Namespace,
    heldout: str,
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
    surface_names: set[str],
) -> list[dict[str, Any]]:
    train_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.train_split,
        surfaces=surface_names - {heldout},
    )
    eval_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.eval_split,
        surfaces={heldout},
    )
    state = train_state(args=args, groups=train_groups, score_names=score_names)
    scored, probabilities = score_eval_groups(
        args=args,
        eval_groups=eval_groups,
        score_names=score_names,
        state=state,
    )
    return selected_items(
        scored,
        probabilities,
        threshold=args.threshold_floor,
    )


def run_case(
    *,
    args: argparse.Namespace,
    expanded_groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    heldout: str,
    items: list[dict[str, Any]],
    mode: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
) -> dict[str, Any]:
    baseline_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=selected_map(items),
        split=args.eval_split,
    )
    oracle_selected, audit_rows = expanded_oracle_map(items, expanded_groups)
    oracle_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=oracle_selected,
        split=args.eval_split,
    )
    return {
        'audit_rows': audit_rows,
        'audit_summary': summarize_audit_rows(audit_rows),
        'baseline_result': baseline_result,
        'heldout': heldout,
        'mode': mode,
        'oracle_result': oracle_result,
    }


def mean_utility(cases: list[dict[str, Any]], key: str) -> float:
    if not cases:
        return 0.0
    return float(np.mean([case[key]['utility'] for case in cases]))


def clean(case: dict[str, Any], key: str) -> bool:
    result = case[key]
    return bool(result['gate']) and not result['negative_tasks']


def make_decision(payload: dict[str, Any]) -> str:
    passing_modes = []
    for mode, cases in payload['cases_by_mode'].items():
        all_clean = all(clean(case, 'oracle_result') for case in cases)
        if all_clean:
            passing_modes.append((mode, cases))
    if passing_modes:
        best_mode, cases = max(
            passing_modes,
            key=lambda item: mean_utility(item[1], 'oracle_result'),
        )
        utility_gain = (
            mean_utility(cases, 'oracle_result')
            - mean_utility(cases, 'baseline_result')
        )
        if utility_gain > 5.0e-5:
            return (
                f'M821 found a clean useful expanded oracle ceiling in '
                f'{best_mode}. The proposal pool can be widened before '
                'training a new selector.'
            )
        return (
            f'M821 found a clean ceiling in {best_mode}, but the '
            'ceiling is still diagnostic-scale. Keep it as proposal evidence, '
            'not a promoted route.'
        )
    return (
        'M821 did not produce a clean expanded proposal ceiling. Pause '
        'generated-bundle selector work and return to the broader native '
        'P1/BM25 engineering route.'
    )


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M821 rebuilds proposal diversity and tests only the oracle ceiling.',
        'It does not train a selector.  The baseline selected set is the same',
        'M816-style floor-0.50 residual selector used by M819/M820.',
        '',
        '## Proposal Pool',
        '',
        '| Mode | Surface | Queries | Bundles | Eval Candidates | Mean/query | Max/query |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for mode, stats_by_surface in payload['proposal_stats'].items():
        for surface, stats in stats_by_surface.items():
            lines.append(
                '| {mode} | {surface} | {queries} | {bundles} | '
                '{candidates} | {mean:.1f} | {max_count} |'.format(
                    mode=mode,
                    surface=surface,
                    queries=int(stats['query_count']),
                    bundles=int(stats['bundle_count']),
                    candidates=int(stats['eval_candidate_count']),
                    mean=float(stats['mean_bundles_per_query']),
                    max_count=int(stats['max_bundles_per_query']),
                )
            )
    lines.extend([
        '',
        '## Expanded Oracle Replay',
        '',
        '| Mode | Held-out | Selected | Safe Rate | No Safe | '
        'Expanded Cand | Families | Safe Cand | Base Clean | Base Utility | '
        'Oracle Clean | Oracle Utility | Negative Tasks |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | --- |',
    ])
    for mode, cases in payload['cases_by_mode'].items():
        for case in cases:
            summary = case['audit_summary']
            baseline = case['baseline_result']
            oracle = case['oracle_result']
            negative = ','.join(oracle['negative_tasks']) or 'none'
            lines.append(
                '| {mode} | {heldout} | {selected} | {safe_rate:.3f} | '
                '{no_safe} | {cand:.1f} | {families:.1f} | {safe:.1f} | '
                '{base_clean} | {base_utility} | {oracle_clean} | '
                '{oracle_utility} | {negative} |'.format(
                    mode=mode,
                    heldout=case['heldout'],
                    selected=int(summary['selected_count']),
                    safe_rate=float(summary['selected_safe_rate']),
                    no_safe=int(summary['drop_no_safe']),
                    cand=float(summary['expanded_candidate_mean']),
                    families=float(summary['expanded_family_mean']),
                    safe=float(summary['expanded_safe_mean']),
                    base_clean=int(clean(case, 'baseline_result')),
                    base_utility=fmt(float(baseline['utility'])),
                    oracle_clean=int(clean(case, 'oracle_result')),
                    oracle_utility=fmt(float(oracle['utility'])),
                    negative=negative,
                )
            )
    lines.extend([
        '',
        '## Residual Rows',
        '',
        '| Mode | Held-out | Task | Query | Action | Selected Utility | '
        'Best Safe Utility | Expanded Candidates | Families | Safe Candidates |',
        '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for mode, cases in payload['cases_by_mode'].items():
        for case in cases:
            for row in case['audit_rows']:
                if row['action'] == 'keep_safe':
                    continue
                lines.append(
                    '| {mode} | {surface} | {task} | {query_id} | {action} | '
                    '{selected_utility} | {best_safe_utility} | {candidates} | '
                    '{families} | {safe} |'.format(
                        mode=mode,
                        surface=row['surface'],
                        task=row['task'],
                        query_id=row['query_id'],
                        action=row['action'],
                        selected_utility=fmt(float(row['selected_utility'])),
                        best_safe_utility=fmt(float(row['best_safe_utility'])),
                        candidates=int(row['expanded_candidate_count']),
                        families=int(row['expanded_family_count']),
                        safe=int(row['expanded_safe_count']),
                    )
                )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    surface_specs = [parse_surface(raw) for raw in args.surface]
    surface_names = {surface['name'] for surface in surface_specs}
    query_rows_by_surface = load_query_rows(surface_specs)
    rows = annotate_rows(
        iter_feature_rows(args.feature_jsonl),
        query_rows_by_surface=query_rows_by_surface,
    )
    rows = filter_rows(rows, include_crossing_rows=args.include_crossing_rows)
    selector_score_names = all_score_names(rows)
    proposal_score_names = args.score_name or list(SCORE_NAMES)
    modes = args.proposal_mode or ['same_direction', 'mixed_direction']
    selected_by_surface = {
        heldout: old_selected_items_for_heldout(
            args=args,
            heldout=heldout,
            rows=rows,
            score_names=selector_score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
    }
    old_eval_groups = grouped_rows(
        rows,
        include_crossing_rows=args.include_crossing_rows,
        split=args.eval_split,
        surfaces=surface_names,
    )
    cases_by_mode = {}
    proposal_stats = {}
    for mode in modes:
        expanded_groups, stats = expanded_groups_for_mode(
            allow_mixed_direction=mode == 'mixed_direction',
            args=args,
            query_rows_by_surface=query_rows_by_surface,
            score_names=proposal_score_names,
            surface_specs=surface_specs,
        )
        proposal_stats[mode] = stats
        union_groups = merge_group_maps(old_eval_groups, expanded_groups)
        cases_by_mode[f'{mode}_expanded_only'] = [
            run_case(
                args=args,
                expanded_groups=expanded_groups,
                heldout=heldout,
                items=items,
                mode=f'{mode}_expanded_only',
                query_rows_by_surface=query_rows_by_surface,
            )
            for heldout, items in selected_by_surface.items()
        ]
        cases_by_mode[f'{mode}_old_plus_expanded'] = [
            run_case(
                args=args,
                expanded_groups=union_groups,
                heldout=heldout,
                items=items,
                mode=f'{mode}_old_plus_expanded',
                query_rows_by_surface=query_rows_by_surface,
            )
            for heldout, items in selected_by_surface.items()
        ]
    payload = {
        'cases_by_mode': cases_by_mode,
        'config': {
            'local_single_count': args.local_single_count,
            'max_bundles_per_query': args.max_bundles_per_query,
            'max_total_scale': args.max_total_scale,
            'min_margin_delta_100': args.min_margin_delta_100,
            'min_overlap_100': args.min_overlap_100,
            'min_overlap_128': args.min_overlap_128,
            'min_overlap_256': args.min_overlap_256,
            'proposal_modes': modes,
            'proposal_score_names': proposal_score_names,
            'threshold_floor': args.threshold_floor,
        },
        'proposal_stats': proposal_stats,
        'schema': 'm821_proposal_diversity_smoke_v1',
        'surfaces': [spec['name'] for spec in surface_specs],
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(args.output_md, args.title, payload)
    return payload


if __name__ == '__main__':
    result = run(parse_args())
    print(json.dumps({
        'decision': result['decision'],
        'schema': result['schema'],
    }, ensure_ascii=False, sort_keys=True))
