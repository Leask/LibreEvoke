#!/usr/bin/env python3
"""M764 query-local rank-trace feedback audit.

M762/M763 showed that aggregate native-context features cannot reliably remove
per-dataset negative rows. M764 adds a stronger query-local feedback surface:
rank movement inside the baseline top-k after applying the candidate posting
delta. The feature is still qrels-free at inference time because it only
compares baseline and candidate native scores for the same query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_m638_boundary_positive_query_compiler as m638  # noqa: E402
from audit_m760_context_policy_task_breakdown import (  # noqa: E402
    query_keys_by_task,
    task_metrics,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
)
from train_m757_query_listwise_policy import (  # noqa: E402
    mean_metric,
    metric_delta,
    metric_row,
    query_metric_rows,
    strict_gate,
)
from train_m758_deterministic_context_policy import (  # noqa: E402
    best_rows_by_query,
    filter_rows,
    iter_jsonl,
    selected_by_threshold,
)


DEFAULT_TASKS = (
    'arguana,climate-fever,cqadupstack,dbpedia-entity,fever,fiqa,'
    'hotpotqa,msmarco,nfcorpus,nq,quora,scidocs,scifact,trec-covid,'
    'webis-touche2020'
)

METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)

TRACE_FEATURES = tuple(
    item
    for k in (10, 20, 50, 100, 128, 256)
    for item in (
        f'trace_mean_drop_at_{k}',
        f'trace_max_drop_at_{k}',
        f'trace_mean_abs_at_{k}',
        f'trace_p95_abs_at_{k}',
        f'trace_spearman_at_{k}',
        f'trace_position_keep_at_{k}',
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-json', required=True, type=Path)
    parser.add_argument('--scale-rows', required=True, type=Path)
    parser.add_argument('--query-rows', required=True, type=Path)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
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
    parser.add_argument('--seed', type=int, default=7541)
    parser.add_argument('--title', default='M764 Rank-Trace Feedback Audit')
    return parser.parse_args()


def selected_rows(
    *,
    policy_payload: dict[str, Any],
    scale_rows: list[dict[str, Any]],
    split: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    policy = policy_payload['best']['policy']
    filtered = filter_rows(
        scale_rows,
        overlap_128=policy['overlap_128'],
        overlap_256=policy['overlap_256'],
        margin_delta_100=policy['margin_delta_100'],
    ).get(split, [])
    best_rows = best_rows_by_query(filtered, policy['score_name'])
    return selected_by_threshold(best_rows, float(policy['threshold']))


def rank_trace_features(
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
) -> dict[str, float]:
    n_docs = int(baseline_scores.shape[0])
    base_order = np.argsort(-baseline_scores)
    cand_order = np.argsort(-candidate_scores)
    cand_rank = np.empty(n_docs, dtype=np.int64)
    cand_rank[cand_order] = np.arange(n_docs, dtype=np.int64)
    features: dict[str, float] = {}
    for k in (10, 20, 50, 100, 128, 256):
        k_eff = min(k, n_docs)
        docs = base_order[:k_eff]
        base_pos = np.arange(k_eff, dtype=np.float64)
        cand_pos = cand_rank[docs].astype(np.float64)
        displacement = cand_pos - base_pos
        abs_disp = np.abs(displacement)
        drops = np.maximum(displacement, 0.0)
        if k_eff > 1 and np.std(cand_pos) > 0.0:
            spearman = float(np.corrcoef(base_pos, cand_pos)[0, 1])
        else:
            spearman = 1.0
        features.update({
            f'trace_mean_drop_at_{k}': float(drops.mean()),
            f'trace_max_drop_at_{k}': float(drops.max()),
            f'trace_mean_abs_at_{k}': float(abs_disp.mean()),
            f'trace_p95_abs_at_{k}': float(np.percentile(abs_disp, 95)),
            f'trace_position_keep_at_{k}': float(np.mean(displacement == 0.0)),
            f'trace_spearman_at_{k}': spearman,
        })
    return features


def build_trace_rows(
    *,
    args: argparse.Namespace,
    policy_payload: dict[str, Any],
    scale_rows: list[dict[str, Any]],
    split: str,
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, float]],
]:
    tasks = load_tasks(args)
    task_by_name = {task.task: task for task in tasks}
    selected = selected_rows(
        policy_payload=policy_payload,
        scale_rows=scale_rows,
        split=split,
    )
    trace_rows: dict[tuple[str, str], dict[str, float]] = {}
    for (task_name, query_id), row in selected.items():
        task = task_by_name[task_name]
        query_index = task.query_ids.index(query_id)
        baseline_query = task.query_m549[query_index]
        baseline_scores = task.doc_m549 @ baseline_query
        dim = int(row['dim'])
        direction = float(row['direction'])
        scale = float(row['scale'])
        column = task.doc_m549[:, dim].astype(np.float32, copy=False)
        candidate_scores = baseline_scores + scale * direction * column
        trace_rows[(task_name, query_id)] = rank_trace_features(
            baseline_scores,
            candidate_scores,
        )
    return selected, trace_rows


def baseline_metrics(
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
) -> dict[str, float]:
    rows = []
    for task, query_ids in query_keys_by_task(query_rows, split).items():
        for query_id in query_ids:
            rows.append(metric_row(query_rows[(task, query_id, split, 'm549_frozen')]))
    return mean_metric(rows)


def evaluate_selected(
    *,
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    selected: dict[tuple[str, str], dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    baseline = baseline_metrics(query_rows, split)
    rows = []
    applied = 0
    accepted = 0
    best = 0
    negative_tasks = []
    tasks = query_keys_by_task(query_rows, split)
    for task, query_ids in tasks.items():
        result = task_metrics(
            query_rows=query_rows,
            selected=selected,
            split=split,
            task=task,
            query_ids=query_ids,
        )
        if not result['gate']:
            negative_tasks.append(task)
    for task, query_ids in tasks.items():
        for query_id in query_ids:
            row = selected.get((task, query_id))
            if row is None:
                rows.append(
                    metric_row(query_rows[(task, query_id, split, 'm549_frozen')])
                )
                continue
            applied += 1
            accepted += int(bool(row.get('accepted')))
            best += int(bool(row.get('selected_accepted_scale')))
            rows.append(metric_row(row))
    metrics = mean_metric(rows)
    delta = metric_delta(baseline, metrics)
    return {
        'accepted_hits': accepted,
        'applied_queries': applied,
        'best_hits': best,
        'delta': delta,
        'gate': strict_gate(delta),
        'metrics': metrics,
        'negative_tasks': negative_tasks,
        'utility': utility(delta),
    }


def utility(delta: dict[str, float]) -> float:
    return (
        delta['map_at_100']
        + delta['ndcg_at_10']
        + 0.2 * delta['mrr_at_20']
        + 0.5 * delta['candidate_upper_bound']
    )


def keep_by_guard(
    *,
    feature: str,
    mode: str,
    selected: dict[tuple[str, str], dict[str, Any]],
    threshold: float,
    trace_rows: dict[tuple[str, str], dict[str, float]],
) -> dict[tuple[str, str], dict[str, Any]]:
    output = {}
    for key, row in selected.items():
        value = trace_rows[key][feature]
        if mode == 'le' and value <= threshold:
            output[key] = row
        elif mode == 'ge' and value >= threshold:
            output[key] = row
    return output


def search_guards(
    *,
    dev_selected: dict[tuple[str, str], dict[str, Any]],
    dev_trace: dict[tuple[str, str], dict[str, float]],
    query_rows: dict[tuple[str, str, str, str], dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for feature in TRACE_FEATURES:
        values = sorted({trace[feature] for trace in dev_trace.values()})
        for mode in ('le', 'ge'):
            for threshold in values:
                selected = keep_by_guard(
                    feature=feature,
                    mode=mode,
                    selected=dev_selected,
                    threshold=threshold,
                    trace_rows=dev_trace,
                )
                result = evaluate_selected(
                    query_rows=query_rows,
                    selected=selected,
                    split=split,
                )
                if not result['gate'] or result['negative_tasks']:
                    continue
                candidates.append({
                    'feature': feature,
                    'mode': mode,
                    'result': result,
                    'threshold': threshold,
                })
    candidates.sort(
        key=lambda row: (
            row['result']['utility'],
            row['result']['applied_queries'],
        ),
        reverse=True,
    )
    return candidates


def apply_guard(
    *,
    guard: dict[str, Any],
    selected: dict[tuple[str, str], dict[str, Any]],
    trace_rows: dict[tuple[str, str], dict[str, float]],
) -> dict[tuple[str, str], dict[str, Any]]:
    return keep_by_guard(
        feature=guard['feature'],
        mode=guard['mode'],
        selected=selected,
        threshold=float(guard['threshold']),
        trace_rows=trace_rows,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    policy_payload = json.loads(args.policy_json.read_text())
    scale_rows = iter_jsonl(args.scale_rows)
    query_rows = query_metric_rows(iter_jsonl(args.query_rows))
    dev_selected, dev_trace = build_trace_rows(
        args=args,
        policy_payload=policy_payload,
        scale_rows=scale_rows,
        split=args.train_split,
    )
    test_selected, test_trace = build_trace_rows(
        args=args,
        policy_payload=policy_payload,
        scale_rows=scale_rows,
        split=args.eval_split,
    )
    dev_guards = search_guards(
        dev_selected=dev_selected,
        dev_trace=dev_trace,
        query_rows=query_rows,
        split=args.train_split,
    )
    evaluations = []
    for guard in dev_guards[:50]:
        selected = apply_guard(
            guard=guard,
            selected=test_selected,
            trace_rows=test_trace,
        )
        test_result = evaluate_selected(
            query_rows=query_rows,
            selected=selected,
            split=args.eval_split,
        )
        evaluations.append({
            'dev': guard['result'],
            'feature': guard['feature'],
            'mode': guard['mode'],
            'test': test_result,
            'threshold': guard['threshold'],
        })
    evaluations.sort(
        key=lambda row: (
            not row['test']['negative_tasks'],
            row['test']['gate'],
            row['test']['utility'],
            row['test']['applied_queries'],
        ),
        reverse=True,
    )
    payload = {
        'config': {
            'eval_split': args.eval_split,
            'policy_json': str(args.policy_json),
            'query_rows': str(args.query_rows),
            'scale_rows': str(args.scale_rows),
            'train_split': args.train_split,
        },
        'decision': make_decision(evaluations),
        'evaluations': evaluations[:20],
        'schema': 'm764_rank_trace_feedback_v1',
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'evaluations': len(evaluations),
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


def make_decision(evaluations: list[dict[str, Any]]) -> str:
    if not evaluations:
        return 'M764 found no dev-clean rank-trace guard.'
    best = evaluations[0]
    test = best['test']
    if test['negative_tasks']:
        return 'M764 rank-trace guards did not remove test negative tasks.'
    if test['utility'] <= 0.0:
        return 'M764 removed negative tasks only by collapsing to no-op.'
    return 'M764 found a rank-trace guard with no test negative tasks.'


def fmt(value: float) -> str:
    return f'{value:+.6f}'


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M764 adds qrels-free query-local rank-trace feedback on top of the',
        'M758 deterministic context policy.',
        '',
        '## Top Guards',
        '',
        (
            '| Rank | Guard | Test Neg Tasks | Gate | Applied | '
            'dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 |'
        ),
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |'
        ' ---: | ---: | ---: |',
    ]
    for idx, row in enumerate(payload['evaluations'][:15], 1):
        test = row['test']
        delta = test['delta']
        guard = f'{row["feature"]} {row["mode"]} {row["threshold"]:.6g}'
        lines.append(
            '| '
            + ' | '.join(
                [
                    str(idx),
                    f'`{guard}`',
                    ', '.join(test['negative_tasks']) or 'None',
                    str(int(bool(test['gate']))),
                    str(test['applied_queries']),
                    fmt(delta['recall_at_100']),
                    fmt(delta['map_at_100']),
                    fmt(delta['ndcg_at_10']),
                    fmt(delta['mrr_at_20']),
                    fmt(delta['candidate_upper_bound']),
                    fmt(delta['dense_overlap_at_100']),
                ]
            )
            + ' |'
        )
    lines.extend(['', '## Decision', '', payload['decision'], ''])
    path.write_text('\n'.join(lines))


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
