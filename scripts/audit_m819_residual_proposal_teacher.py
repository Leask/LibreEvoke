#!/usr/bin/env python3
"""M819 residual proposal/top-bundle teacher audit.

M817/M818 showed that selector, veto, and safe-first ranker repairs do not
cleanly remove residual harmful top bundles.  M819 asks whether those failures
are due to proposal absence or top-bundle teacher choice:

- Reproduce the M816 floor selector.
- For the same selected query set, replace the selected bundle with the best
  safe-positive candidate if one exists.
- Replay that oracle replacement through the native evaluator.

If the replacement ceiling is clean and useful, the proposal pool is not the
main blocker; the top-bundle teacher must be rebuilt.  If no safe candidate is
available, the proposal generator must be rebuilt first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m764_rank_trace_feedback import evaluate_selected  # noqa: E402
from audit_m794_context_bundle_proposal_generator import parse_surface  # noqa: E402
from audit_m807_mixed_score_family_selector import (  # noqa: E402
    all_score_names,
    annotate_rows,
    filter_rows,
    iter_feature_rows,
    load_query_rows,
)
from audit_m815_pairwise_oracle_separability import (  # noqa: E402
    build_pairs,
    grouped_rows,
    is_safe_positive,
    models,
    utility,
)
from audit_m815b_pairwise_winner_selector_replay import (  # noqa: E402
    fmt,
    score_groups,
)
from audit_m815c_pairwise_ranker_abstention_replay import (  # noqa: E402
    abstain_matrix,
    fit_abstainer,
    predict_abstainer,
    summarize_selected_tasks,
)
from audit_m816_safe_existence_separability import (  # noqa: E402
    build_model as build_existence_model,
    make_examples,
)
from audit_m816b_existence_guarded_replay import (  # noqa: E402
    combine_probabilities,
    predict_existence_for_scored,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-jsonl', required=True, type=Path)
    parser.add_argument('--surface', action='append', required=True)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--train-split', default='dev')
    parser.add_argument('--eval-split', default='test')
    parser.add_argument('--seed', type=int, default=8162)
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
    parser.add_argument(
        '--title',
        default='M819 Residual Proposal Teacher Audit',
    )
    return parser.parse_args()


def best_safe_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    safe_rows = [row for row in rows if is_safe_positive(row)]
    if not safe_rows:
        return None
    safe_rows.sort(key=lambda row: utility(row['delta']), reverse=True)
    return safe_rows[0]


def selected_items(
    scored_rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    return [
        item for item, probability in zip(
            scored_rows,
            probabilities,
            strict=True,
        )
        if float(probability) >= threshold
    ]


def selected_map(items: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(item['key'][1]), str(item['key'][2])): dict(item['row']['row'])
        for item in items
    }


def oracle_replacement_map(
    items: list[dict[str, Any]],
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    selected = {}
    audit_rows = []
    for item in items:
        surface, task, query_id = item['key']
        group = groups[item['key']]
        best_safe = best_safe_candidate(group)
        original_safe = is_safe_positive(item['row'])
        if best_safe is None:
            chosen = None
            action = 'drop_no_safe'
        else:
            chosen = best_safe
            action = 'keep_safe' if original_safe else 'replace_with_safe'
        if chosen is not None:
            selected[(task, query_id)] = dict(chosen['row'])
        audit_rows.append({
            'action': action,
            'best_safe_utility': (
                utility(best_safe['delta']) if best_safe is not None else 0.0
            ),
            'query_id': query_id,
            'selected_safe': original_safe,
            'selected_utility': utility(item['row']['delta']),
            'surface': surface,
            'task': task,
        })
    return selected, audit_rows


def summarize_audit_rows(audit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not audit_rows:
        return {
            'drop_no_safe': 0,
            'keep_safe': 0,
            'replace_with_safe': 0,
            'selected_count': 0,
            'selected_safe_rate': 0.0,
        }
    return {
        'drop_no_safe': sum(
            1 for row in audit_rows if row['action'] == 'drop_no_safe'
        ),
        'keep_safe': sum(
            1 for row in audit_rows if row['action'] == 'keep_safe'
        ),
        'replace_with_safe': sum(
            1 for row in audit_rows
            if row['action'] == 'replace_with_safe'
        ),
        'selected_count': len(audit_rows),
        'selected_safe_rate': float(np.mean([
            row['selected_safe'] for row in audit_rows
        ])),
    }


def train_state(
    *,
    args: argparse.Namespace,
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    score_names: Sequence[str],
) -> dict[str, Any]:
    x_pair, y_pair, stats = build_pairs(
        groups,
        max_losers_per_query=args.max_losers_per_query,
        score_names=score_names,
    )
    ranker = models(args.seed)[args.ranker_model]
    ranker.fit(x_pair, y_pair)
    scored = score_groups(ranker, groups, score_names=score_names)
    x_abstain = abstain_matrix(scored, score_names=score_names)
    y_abstain = np.asarray([
        int(item['safe_positive']) for item in scored
    ], dtype=np.int64)
    abstainer = fit_abstainer(
        model_name=args.abstain_model,
        seed=args.seed + 17,
        x_train=x_abstain,
        y_train=y_abstain,
    )
    x_exist, y_exist, _ = make_examples(groups, score_names=score_names)
    existence_model = build_existence_model(args.seed + 31, args.existence_model)
    existence_model.fit(x_exist, y_exist)
    return {
        'abstainer': abstainer,
        'existence_model': existence_model,
        'ranker': ranker,
        'stats': stats,
    }


def score_eval_groups(
    *,
    args: argparse.Namespace,
    eval_groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    score_names: Sequence[str],
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    scored = score_groups(state['ranker'], eval_groups, score_names=score_names)
    top_prob = predict_abstainer(
        state['abstainer'],
        abstain_matrix(scored, score_names=score_names),
    )
    existence_prob = predict_existence_for_scored(
        state['existence_model'],
        eval_groups,
        scored,
        score_names=score_names,
    )
    combined = combine_probabilities(
        mode=args.combine,
        existence_prob=existence_prob,
        top_prob=top_prob,
    )
    return scored, combined


def run_case(
    *,
    args: argparse.Namespace,
    heldout: str,
    query_rows_by_surface: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]],
    rows: list[dict[str, Any]],
    score_names: Sequence[str],
    surface_names: set[str],
) -> dict[str, Any]:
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
    items = selected_items(
        scored,
        probabilities,
        threshold=args.threshold_floor,
    )
    baseline_selected = selected_map(items)
    oracle_selected, audit_rows = oracle_replacement_map(items, eval_groups)
    baseline_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=baseline_selected,
        split=args.eval_split,
    )
    oracle_result = evaluate_selected(
        query_rows=query_rows_by_surface[heldout],
        selected=oracle_selected,
        split=args.eval_split,
    )
    return {
        'audit_summary': summarize_audit_rows(audit_rows),
        'baseline_result': baseline_result,
        'heldout': heldout,
        'oracle_result': oracle_result,
        'residual_rows': audit_rows,
        'train_stats': state['stats'],
    }


def make_decision(cases: list[dict[str, Any]]) -> str:
    oracle_clean = [
        row for row in cases
        if row['oracle_result']['gate']
        and not row['oracle_result']['negative_tasks']
        and row['oracle_result']['utility'] > 5.0e-5
    ]
    if len(oracle_clean) == len(cases):
        return (
            'M819 found a clean useful same-pool best-safe replacement ceiling. '
            'The proposal pool is sufficient; rebuild the top-bundle teacher.'
        )
    partial = [
        row for row in cases
        if row['oracle_result']['utility'] > row['baseline_result']['utility']
    ]
    if partial:
        return (
            'M819 found partial same-pool replacement gains, but not a common '
            'clean ceiling. Proposal coverage and top-bundle teacher both need '
            'inspection before scaling.'
        )
    return (
        'M819 found no useful same-pool replacement ceiling. The proposal '
        'generator itself must be rebuilt before more selector training.'
    )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M819 audits whether residual harmful selected queries already contain',
        'a safe alternative in the same generated-bundle proposal pool.',
        '',
        '## Replay Ceiling',
        '',
        '| Held-out | Selected | Safe Rate | Replaceable | No Safe | '
        'Baseline Clean | Baseline Utility | Oracle Clean | Oracle Utility |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['cases']:
        summary = row['audit_summary']
        baseline = row['baseline_result']
        oracle = row['oracle_result']
        lines.append(
            '| {heldout} | {selected} | {safe_rate:.3f} | {replaceable} | '
            '{no_safe} | {base_clean} | {base_utility:+.6f} | '
            '{oracle_clean} | {oracle_utility:+.6f} |'.format(
                heldout=row['heldout'],
                selected=int(summary['selected_count']),
                safe_rate=float(summary['selected_safe_rate']),
                replaceable=int(summary['replace_with_safe']),
                no_safe=int(summary['drop_no_safe']),
                base_clean=int(
                    bool(baseline['gate']) and not baseline['negative_tasks']
                ),
                base_utility=float(baseline['utility']),
                oracle_clean=int(
                    bool(oracle['gate']) and not oracle['negative_tasks']
                ),
                oracle_utility=float(oracle['utility']),
            )
        )
    lines.extend([
        '',
        '## Residual Actions',
        '',
        '| Held-out | Task | Query | Action | Selected Safe | Selected Utility | '
        'Best Safe Utility |',
        '| --- | --- | --- | --- | ---: | ---: | ---: |',
    ])
    for row in payload['cases']:
        for item in row['residual_rows']:
            if item['action'] == 'keep_safe':
                continue
            lines.append(
                '| {surface} | {task} | {query_id} | {action} | '
                '{selected_safe} | {selected_utility:+.6f} | '
                '{best_safe_utility:+.6f} |'.format(
                    surface=item['surface'],
                    task=item['task'],
                    query_id=item['query_id'],
                    action=item['action'],
                    selected_safe=int(bool(item['selected_safe'])),
                    selected_utility=float(item['selected_utility']),
                    best_safe_utility=float(item['best_safe_utility']),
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
    score_names = all_score_names(rows)
    cases = [
        run_case(
            args=args,
            heldout=heldout,
            query_rows_by_surface=query_rows_by_surface,
            rows=rows,
            score_names=score_names,
            surface_names=surface_names,
        )
        for heldout in sorted(surface_names)
    ]
    payload = {
        'cases': cases,
        'decision': make_decision(cases),
        'feature_jsonl': str(args.feature_jsonl),
        'schema': 'm819_residual_proposal_teacher_audit_v1',
        'threshold_floor': args.threshold_floor,
    }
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
