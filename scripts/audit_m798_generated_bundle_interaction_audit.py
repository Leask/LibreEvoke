#!/usr/bin/env python3
"""M798 interaction-feature audit for generated bundle selectors."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_m623_auxiliary_teacher_feasibility import (  # noqa: E402
    idf_from_token_sets,
    lexical_score,
    tokenize,
)
from audit_m764_rank_trace_feedback import DEFAULT_TASKS  # noqa: E402
from audit_m779_stable_bundle_oracle import bundle_record  # noqa: E402
from audit_m779_stable_bundle_oracle import score_bundle  # noqa: E402
from audit_m781_bundle_oracle_observability import row_features  # noqa: E402
from audit_m784_interaction_witness_observability import (  # noqa: E402
    INTERACTION_FEATURES,
    interaction_features,
    load_texts,
)
from audit_m794_context_bundle_proposal_generator import (  # noqa: E402
    build_query_bundles,
    load_scale_rows,
    parse_surface,
)
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import SCORE_NAMES  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'
BASE_FEATURES = (
    'accepted_train_count',
    'best_train_count',
    'bundle_size',
    'cross_rate_at_100',
    'dim_0',
    'dim_1',
    'direction_0',
    'direction_1',
    'entropy_delta_at_100',
    'generator_score',
    'rr_min_delta_at_100',
    'scale_0',
    'scale_1',
    'tail_abs_share_at_100',
    'total_scale',
    'trace_mean_abs_at_100',
)
ALL_FEATURES = BASE_FEATURES + INTERACTION_FEATURES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--surface',
        action='append',
        required=True,
        help='name,scale_rows,query_rows',
    )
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
    parser.add_argument('--seed', type=int, default=7981)
    parser.add_argument('--local-single-count', type=int, default=5)
    parser.add_argument('--max-bundles-per-query', type=int, default=8)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--min-overlap-100', type=float, default=1.0)
    parser.add_argument('--min-overlap-128', type=float, default=0.99)
    parser.add_argument('--min-overlap-256', type=float, default=0.99)
    parser.add_argument('--min-margin-delta-100', type=float, default=-0.001)
    parser.add_argument('--score-name', action='append', choices=SCORE_NAMES)
    parser.add_argument(
        '--title',
        default='M798 Generated Bundle Interaction Audit',
    )
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def standardized_effect(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return 0.0
    denom = float(np.std(np.concatenate([pos, neg])))
    if denom <= 1.0e-12:
        return 0.0
    return float((np.mean(pos) - np.mean(neg)) / denom)


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_counts: Counter[str] = Counter()
    for row in rows:
        if row['label']:
            task_counts[str(row['task'])] += 1
    return {
        'positive_queries': len({
            (row['task'], row['query_id'])
            for row in rows
            if row['label']
        }),
        'positives': sum(int(row['label']) for row in rows),
        'rows': len(rows),
        'tasks_with_positives': sum(
            1 for value in task_counts.values() if value > 0
        ),
    }


def select_cross_zero(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if safe_float(row['features'].get('cross_rate_at_100')) <= 1.0e-12
    ]


def feature_stats(
    rows: list[dict[str, Any]],
    features: Sequence[str],
) -> list[dict[str, Any]]:
    y = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    stats = []
    for name in features:
        x = np.asarray([
            safe_float(row['features'].get(name))
            for row in rows
        ])
        pos = x[y == 1]
        neg = x[y == 0]
        auc = 0.5
        if len(set(y.tolist())) == 2 and len(set(x.tolist())) > 1:
            raw_auc = float(roc_auc_score(y, x))
            auc = max(raw_auc, 1.0 - raw_auc)
        stats.append({
            'auc_abs': auc,
            'effect': standardized_effect(pos, neg),
            'feature': name,
            'negative_mean': float(np.mean(neg)) if neg.size else 0.0,
            'positive_mean': float(np.mean(pos)) if pos.size else 0.0,
        })
    stats.sort(key=lambda row: row['auc_abs'], reverse=True)
    return stats


def split_feature_transfer(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    features: Sequence[str],
) -> list[dict[str, Any]]:
    dev_y = np.asarray([int(row['label']) for row in dev_rows], dtype=np.int64)
    test_y = np.asarray([int(row['label']) for row in test_rows], dtype=np.int64)
    transfer = []
    for name in features:
        dev_x = np.asarray([
            safe_float(row['features'].get(name))
            for row in dev_rows
        ])
        test_x = np.asarray([
            safe_float(row['features'].get(name))
            for row in test_rows
        ])
        if len(set(dev_y.tolist())) < 2 or len(set(dev_x.tolist())) <= 1:
            continue
        raw_dev_auc = float(roc_auc_score(dev_y, dev_x))
        sign = 1.0 if raw_dev_auc >= 0.5 else -1.0
        train_auc = max(raw_dev_auc, 1.0 - raw_dev_auc)
        eval_auc = 0.5
        if len(set(test_y.tolist())) == 2 and len(set(test_x.tolist())) > 1:
            eval_auc = float(roc_auc_score(test_y, sign * test_x))
        transfer.append({
            'eval_auc': eval_auc,
            'feature': name,
            'sign': sign,
            'train_auc': train_auc,
        })
    transfer.sort(key=lambda row: row['eval_auc'], reverse=True)
    return transfer


def add_generator_features(
    features: dict[str, float],
    row: dict[str, Any],
) -> dict[str, float]:
    output = dict(features)
    output['generator_score'] = safe_float(row.get('generator_score'))
    source_scores = [
        safe_float(value)
        for value in row.get('source_scores', [])
    ]
    if source_scores:
        output['source_score_max'] = max(source_scores)
        output['source_score_mean'] = mean(source_scores)
        output['source_score_min'] = min(source_scores)
    return output


def surface_rows(
    *,
    args: argparse.Namespace,
    score_name: str,
    surface: dict[str, Any],
) -> dict[str, Any]:
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    bundles_by_query = build_query_bundles(
        load_scale_rows(surface['scale_rows']),
        args=args,
        score_name=score_name,
    )
    tasks = load_tasks(args)
    rows_by_split = {args.train_split: [], args.eval_split: []}
    for task in tasks:
        task_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        needed_doc_ids: set[str] = set()
        needed_query_ids: set[str] = set()
        for key, bundles in bundles_by_query.items():
            split, task_name, query_id = key
            if task_name != task.task or split not in rows_by_split:
                continue
            if query_id not in task.query_ids:
                continue
            qrels = task.qrels.get(query_id)
            if not qrels:
                continue
            query_index = task.query_ids.index(query_id)
            baseline = query_rows.get((
                task.task,
                query_id,
                split,
                'm549_frozen',
            ))
            if baseline is None:
                continue
            dense_scores = task.doc_root @ task.query_root[query_index]
            dense_order = top_indices(dense_scores, top_k=args.eval_top_k)
            baseline_query = task.query_m549[query_index]
            baseline_scores = task.doc_m549 @ baseline_query
            needed_query_ids.add(query_id)
            for bundle in bundles:
                candidate_scores = score_bundle(
                    baseline_scores,
                    task.doc_m549,
                    bundle,
                )
                base_top = top_indices(
                    baseline_scores,
                    top_k=args.boundary_top_k,
                )
                cand_top = top_indices(
                    candidate_scores,
                    top_k=args.boundary_top_k,
                )
                for index in np.concatenate([base_top, cand_top]):
                    needed_doc_ids.add(task.doc_ids[int(index)])
                record = bundle_record(
                    baseline=baseline,
                    baseline_scores=baseline_scores,
                    bundle=bundle,
                    candidate_scores=candidate_scores,
                    dense_order=dense_order,
                    doc_ids=task.doc_ids,
                    qrels=qrels,
                    query_id=query_id,
                    split=split,
                    task=task.task,
                )
                record['generator_score'] = safe_float(
                    bundle.get('generator_score')
                )
                record['source_scores'] = [
                    safe_float(value)
                    for value in bundle.get('source_scores', [])
                ]
                task_records[split].append({
                    'baseline_scores': baseline_scores,
                    'candidate_scores': candidate_scores,
                    'query_id': query_id,
                    'record': record,
                })
        task_root = args.shared_root / task.task
        query_texts = load_texts(task_root / 'queries.jsonl', needed_query_ids)
        doc_texts = load_texts(task_root / 'documents.jsonl', needed_doc_ids)
        query_tokens = {
            query_id: tokenize(text)
            for query_id, text in query_texts.items()
        }
        doc_tokens = {
            doc_id: tokenize(text)
            for doc_id, text in doc_texts.items()
        }
        idf = idf_from_token_sets(doc_tokens.values())
        for split, records in task_records.items():
            for item in records:
                record = item['record']
                features = add_generator_features(row_features(record), record)
                features.update(interaction_features(
                    baseline_scores=item['baseline_scores'],
                    candidate_scores=item['candidate_scores'],
                    doc_ids=task.doc_ids,
                    doc_tokens=doc_tokens,
                    idf=idf,
                    query_tokens=query_tokens.get(item['query_id'], set()),
                    top_k=args.boundary_top_k,
                ))
                rows_by_split[split].append({
                    'features': features,
                    'label': bool(record.get(LABEL, False)),
                    'query_id': str(record['query_id']),
                    'row': record,
                    'split': split,
                    'surface': surface['name'],
                    'task': str(record['task']),
                })
    return {
        **surface,
        'query_rows': query_rows,
        'rows': rows_by_split,
    }


def run_score_name(
    *,
    args: argparse.Namespace,
    score_name: str,
    surfaces: list[dict[str, Any]],
) -> dict[str, Any]:
    loaded = [
        surface_rows(args=args, score_name=score_name, surface=surface)
        for surface in surfaces
    ]
    dev_rows = [
        row
        for surface in loaded
        for row in surface['rows'][args.train_split]
    ]
    test_rows = [
        row
        for surface in loaded
        for row in surface['rows'][args.eval_split]
    ]
    cross_dev_rows = select_cross_zero(dev_rows)
    cross_test_rows = select_cross_zero(test_rows)
    return {
        'all_feature_stats': {
            'dev': feature_stats(dev_rows, ALL_FEATURES),
            'test': feature_stats(test_rows, ALL_FEATURES),
        },
        'all_transfer': split_feature_transfer(
            dev_rows,
            test_rows,
            ALL_FEATURES,
        ),
        'counts': {
            'all': {
                'dev': counts(dev_rows),
                'test': counts(test_rows),
            },
            'cross_zero': {
                'dev': counts(cross_dev_rows),
                'test': counts(cross_test_rows),
            },
        },
        'cross_zero_feature_stats': {
            'dev': feature_stats(cross_dev_rows, ALL_FEATURES),
            'test': feature_stats(cross_test_rows, ALL_FEATURES),
        },
        'cross_zero_transfer': split_feature_transfer(
            cross_dev_rows,
            cross_test_rows,
            ALL_FEATURES,
        ),
        'score_name': score_name,
    }


def make_decision(payload: dict[str, Any]) -> str:
    best_interaction = 0.5
    best_any = 0.5
    for score in payload['scores']:
        for row in score['cross_zero_transfer']:
            best_any = max(best_any, float(row['eval_auc']))
            if row['feature'] in INTERACTION_FEATURES:
                best_interaction = max(best_interaction, float(row['eval_auc']))
    if best_interaction >= 0.62:
        return (
            'M798 finds transferable interaction witnesses on generated '
            'bundles. Use them in one bounded M799 selector.'
        )
    if best_any >= 0.62:
        return (
            'M798 finds transferable native/generator witnesses but weak '
            'interaction witnesses. Repair selector features before scaling.'
        )
    return (
        'M798 does not find enough transferable generated-bundle witnesses. '
        'Do not keep tuning M796 selectors.'
    )


def fmt(value: float) -> str:
    return f'{value:.6f}'


def render_table(
    lines: list[str],
    rows: list[dict[str, Any]],
    limit: int,
) -> None:
    for row in rows[:limit]:
        lines.append(
            '| {feature} | {train} | {eval} | {sign:+.0f} |'.format(
                feature=row['feature'],
                train=fmt(float(row['train_auc'])),
                eval=fmt(float(row['eval_auc'])),
                sign=float(row['sign']),
            )
        )


def render_markdown(path: Path, title: str, payload: dict[str, Any]) -> None:
    lines = [
        f'# {title}',
        '',
        'M798 adds M784-style lexical moved-document witnesses to the M794',
        'generated bundle pool.  It is a feature diagnostic only: qrels are',
        'used for labels, not as selector inputs.',
        '',
    ]
    for score in payload['scores']:
        lines.extend([
            f'## {score["score_name"]}',
            '',
            '| Scope | Split | Rows | Positives | Positive Queries | Tasks |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ])
        for scope in ('all', 'cross_zero'):
            for split in ('dev', 'test'):
                row = score['counts'][scope][split]
                lines.append(
                    '| {scope} | {split} | {rows} | {pos} | {queries} | '
                    '{tasks} |'.format(
                        scope=scope,
                        split=split,
                        rows=row['rows'],
                        pos=row['positives'],
                        queries=row['positive_queries'],
                        tasks=row['tasks_with_positives'],
                    )
                )
        lines.extend([
            '',
            '### Cross-Zero Transfer',
            '',
            '| Feature | Train AUC | Eval AUC | Sign |',
            '| --- | ---: | ---: | ---: |',
        ])
        render_table(lines, score['cross_zero_transfer'], 12)
        lines.extend([
            '',
            '### All-Row Transfer',
            '',
            '| Feature | Train AUC | Eval AUC | Sign |',
            '| --- | ---: | ---: | ---: |',
        ])
        render_table(lines, score['all_transfer'], 8)
        lines.append('')
    lines.extend([
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    surfaces = [parse_surface(raw) for raw in args.surface]
    score_names = args.score_name or [
        'score_mean_margin',
        'margin_bundle',
        'conservative_margin',
    ]
    payload = {
        'config': {
            'features': list(ALL_FEATURES),
            'interaction_features': list(INTERACTION_FEATURES),
            'label': LABEL,
            'score_names': score_names,
            'surfaces': [
                {'name': spec['name'], 'raw': raw}
                for spec, raw in zip(surfaces, args.surface, strict=True)
            ],
        },
        'schema': 'm798_generated_bundle_interaction_audit_v1',
        'scores': [
            run_score_name(
                args=args,
                score_name=score_name,
                surfaces=surfaces,
            )
            for score_name in score_names
        ],
    }
    payload['decision'] = make_decision(payload)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    render_markdown(args.output_md, args.title, payload)
    print(json.dumps({
        'decision': payload['decision'],
        'schema': payload['schema'],
    }, sort_keys=True))
    return payload


if __name__ == '__main__':
    run(parse_args())
