#!/usr/bin/env python3
"""M784 interaction-witness observability audit.

M781 found that bundle safety is visible through native displacement features,
but M782 showed safety alone does not imply ranking utility.  M784 adds
qrels-free query/document lexical witnesses for the documents whose native ranks
move inside top100, then checks whether those witnesses transfer on the M779
strict-positive target.
"""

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
from audit_m779_stable_bundle_oracle import (  # noqa: E402
    build_bundles,
    build_singles,
    bundle_record,
    parse_surface,
    score_bundle,
)
from audit_m781_bundle_oracle_observability import row_features  # noqa: E402
from research_sae_m393_mteb_tail_bm25_eval import (  # noqa: E402
    DEFAULT_SHARED_ROOT,
)
from train_m636_retrieval_constrained_compiler import (  # noqa: E402
    load_tasks,
    top_indices,
)
from train_m757_query_listwise_policy import query_metric_rows  # noqa: E402
from train_m758_deterministic_context_policy import iter_jsonl  # noqa: E402


LABEL = 'query_strict_positive'
NATIVE_FEATURES = (
    'cross_rate_at_100',
    'entropy_delta_at_100',
    'tail_abs_share_at_100',
    'total_scale',
)
INTERACTION_FEATURES = (
    'affected_count',
    'boosted_count',
    'boosted_lex_coverage_max',
    'boosted_lex_coverage_mean',
    'boosted_lex_jaccard_max',
    'boosted_lex_jaccard_mean',
    'demoted_count',
    'demoted_lex_coverage_max',
    'demoted_lex_coverage_mean',
    'demoted_lex_jaccard_max',
    'demoted_lex_jaccard_mean',
    'lex_coverage_delta_mean',
    'lex_coverage_gain_weighted',
    'lex_jaccard_delta_mean',
    'lex_jaccard_gain_weighted',
    'top_boosted_lex_coverage',
    'top_demoted_lex_coverage',
)
ALL_FEATURES = NATIVE_FEATURES + INTERACTION_FEATURES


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
    parser.add_argument('--seed', type=int, default=7841)
    parser.add_argument('--top-singles', type=int, default=10)
    parser.add_argument('--max-bundles', type=int, default=32)
    parser.add_argument('--max-total-scale', type=float, default=0.08)
    parser.add_argument('--title', default='M784 Interaction Witness Observability')
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def load_texts(path: Path, ids: set[str]) -> dict[str, str]:
    result = {}
    if not ids:
        return result
    for row in iter_jsonl(path):
        row_id = str(row.get('id') or row.get('record_id') or '')
        if row_id not in ids:
            continue
        result[row_id] = str(row.get('text') or '')
        if len(result) == len(ids):
            break
    return result


def rank_map(order: Sequence[int]) -> dict[int, int]:
    return {int(index): rank for rank, index in enumerate(order)}


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def max_or_zero(values: list[float]) -> float:
    return float(max(values)) if values else 0.0


def weighted_average(pairs: list[tuple[float, float]]) -> float:
    total_weight = sum(weight for weight, _ in pairs)
    if total_weight <= 0.0:
        return 0.0
    return float(sum(weight * value for weight, value in pairs) / total_weight)


def moved_docs(
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
    top_k: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    base_order = top_indices(baseline_scores, top_k=top_k)
    cand_order = top_indices(candidate_scores, top_k=top_k)
    base_rank = rank_map(base_order)
    cand_rank = rank_map(cand_order)
    fallback = top_k + 1
    moved_up = []
    moved_down = []
    for index in set(base_rank) | set(cand_rank):
        before = base_rank.get(index, fallback)
        after = cand_rank.get(index, fallback)
        delta = before - after
        if delta > 0:
            moved_up.append((index, delta))
        elif delta < 0:
            moved_down.append((index, -delta))
    return moved_up, moved_down


def lexical_doc_scores(
    *,
    doc_ids: Sequence[str],
    doc_tokens: dict[str, set[str]],
    idf: dict[str, float],
    query_tokens: set[str],
    weighted_docs: list[tuple[int, int]],
) -> tuple[list[float], list[float], list[tuple[float, float]]]:
    coverages = []
    jaccards = []
    weighted = []
    for doc_index, weight in weighted_docs:
        doc_id = str(doc_ids[int(doc_index)])
        coverage, jaccard = lexical_score(
            doc_tokens=doc_tokens.get(doc_id, set()),
            idf=idf,
            query_tokens=query_tokens,
        )
        coverages.append(float(coverage))
        jaccards.append(float(jaccard))
        weighted.append((float(weight), float(coverage)))
    return coverages, jaccards, weighted


def interaction_features(
    *,
    baseline_scores: np.ndarray,
    candidate_scores: np.ndarray,
    doc_ids: Sequence[str],
    doc_tokens: dict[str, set[str]],
    idf: dict[str, float],
    query_tokens: set[str],
    top_k: int,
) -> dict[str, float]:
    boosted, demoted = moved_docs(
        baseline_scores,
        candidate_scores,
        top_k=top_k,
    )
    boost_cov, boost_jac, boost_weighted = lexical_doc_scores(
        doc_ids=doc_ids,
        doc_tokens=doc_tokens,
        idf=idf,
        query_tokens=query_tokens,
        weighted_docs=boosted,
    )
    demote_cov, demote_jac, demote_weighted = lexical_doc_scores(
        doc_ids=doc_ids,
        doc_tokens=doc_tokens,
        idf=idf,
        query_tokens=query_tokens,
        weighted_docs=demoted,
    )
    return {
        'affected_count': float(len(boosted) + len(demoted)),
        'boosted_count': float(len(boosted)),
        'boosted_lex_coverage_max': max_or_zero(boost_cov),
        'boosted_lex_coverage_mean': mean(boost_cov),
        'boosted_lex_jaccard_max': max_or_zero(boost_jac),
        'boosted_lex_jaccard_mean': mean(boost_jac),
        'demoted_count': float(len(demoted)),
        'demoted_lex_coverage_max': max_or_zero(demote_cov),
        'demoted_lex_coverage_mean': mean(demote_cov),
        'demoted_lex_jaccard_max': max_or_zero(demote_jac),
        'demoted_lex_jaccard_mean': mean(demote_jac),
        'lex_coverage_delta_mean': mean(boost_cov) - mean(demote_cov),
        'lex_coverage_gain_weighted': (
            weighted_average(boost_weighted) - weighted_average(demote_weighted)
        ),
        'lex_jaccard_delta_mean': mean(boost_jac) - mean(demote_jac),
        'lex_jaccard_gain_weighted': (
            weighted_average([
                (weight, value)
                for (weight, _), value in zip(boost_weighted, boost_jac)
            ])
            - weighted_average([
                (weight, value)
                for (weight, _), value in zip(demote_weighted, demote_jac)
            ])
        ),
        'top_boosted_lex_coverage': boost_cov[0] if boost_cov else 0.0,
        'top_demoted_lex_coverage': demote_cov[0] if demote_cov else 0.0,
    }


def build_surface_rows(
    *,
    args: argparse.Namespace,
    bundles: list[dict[str, Any]],
    surface: dict[str, Any],
) -> dict[str, Any]:
    query_rows = query_metric_rows(iter_jsonl(surface['query_rows']))
    tasks = load_tasks(args)
    rows_by_split = {args.train_split: [], args.eval_split: []}
    for task in tasks:
        split_query_ids: dict[str, list[str]] = defaultdict(list)
        for task_name, query_id, split, source in query_rows:
            if task_name == task.task and source == 'm549_frozen':
                if split in rows_by_split:
                    split_query_ids[str(split)].append(str(query_id))
        task_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        needed_doc_ids: set[str] = set()
        needed_query_ids: set[str] = set()
        for split, query_ids in split_query_ids.items():
            for query_id in sorted(query_ids):
                query_index = task.query_ids.index(query_id)
                qrels = task.qrels.get(query_id)
                if not qrels:
                    continue
                baseline = query_rows[
                    (task.task, query_id, split, 'm549_frozen')
                ]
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
                    row = bundle_record(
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
                    task_records[split].append({
                        'baseline_scores': baseline_scores,
                        'candidate_scores': candidate_scores,
                        'query_id': query_id,
                        'query_index': query_index,
                        'row': row,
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
            for record in records:
                row = dict(record['row'])
                features = row_features(row)
                features.update(interaction_features(
                    baseline_scores=record['baseline_scores'],
                    candidate_scores=record['candidate_scores'],
                    doc_ids=task.doc_ids,
                    doc_tokens=doc_tokens,
                    idf=idf,
                    query_tokens=query_tokens.get(record['query_id'], set()),
                    top_k=args.boundary_top_k,
                ))
                rows_by_split[split].append({
                    'features': features,
                    'label': bool(row.get(LABEL, False)),
                    'query_id': str(row['query_id']),
                    'row': row,
                    'split': split,
                    'surface': surface['name'],
                    'task': str(row['task']),
                })
    return {
        **surface,
        'query_rows': query_rows,
        'rows': rows_by_split,
    }


def standardized_effect(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return 0.0
    denom = float(np.std(np.concatenate([pos, neg])))
    if denom <= 1.0e-12:
        return 0.0
    return float((np.mean(pos) - np.mean(neg)) / denom)


def feature_stats(rows: list[dict[str, Any]], features: Sequence[str]) -> list[dict[str, Any]]:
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


def select_cross_zero(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if safe_float(row['features'].get('cross_rate_at_100')) <= 1.0e-12
    ]


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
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
        'tasks_with_positives': sum(1 for value in task_counts.values() if value > 0),
    }


def make_decision(payload: dict[str, Any]) -> str:
    cross = payload['cross_zero_transfer']
    interaction = [
        row for row in cross
        if row['feature'] in INTERACTION_FEATURES
    ]
    best_interaction_auc = max(
        (row['eval_auc'] for row in interaction),
        default=0.5,
    )
    if best_interaction_auc < 0.58:
        return (
            'M784 does not find enough interaction-witness transfer inside the '
            'cross-zero safety set. Stop native bundle selector work.'
        )
    return (
        'M784 finds interaction witnesses beyond native safety; run one '
        'bounded M785 selector smoke.'
    )


def fmt(value: float) -> str:
    return f'{value:.6f}'


def render_table(lines: list[str], rows: list[dict[str, Any]], limit: int) -> None:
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
        'M784 adds lexical query/document interaction witnesses to M779 bundle',
        'rows and tests transfer both globally and inside the cross-zero safety',
        'set identified by M781.',
        '',
        '## Counts',
        '',
        '| Scope | Split | Rows | Positives | Positive Queries | Tasks |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for scope in ('all', 'cross_zero'):
        for split in ('dev', 'test'):
            row = payload['counts'][scope][split]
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
        '## Cross-Zero Feature Transfer',
        '',
        '| Feature | Train AUC | Eval AUC | Sign |',
        '| --- | ---: | ---: | ---: |',
    ])
    render_table(lines, payload['cross_zero_transfer'], 14)
    lines.extend([
        '',
        '## All-Row Feature Transfer',
        '',
        '| Feature | Train AUC | Eval AUC | Sign |',
        '| --- | ---: | ---: | ---: |',
    ])
    render_table(lines, payload['all_transfer'], 14)
    lines.extend([
        '',
        '## Decision',
        '',
        payload['decision'],
        '',
    ])
    path.write_text('\n'.join(lines))


def run(args: argparse.Namespace) -> dict[str, Any]:
    first_surface = parse_surface(args.surface[0])
    singles = build_singles(iter_jsonl(first_surface['scale_rows']), args.top_singles)
    bundles = build_bundles(
        singles,
        max_bundles=args.max_bundles,
        max_total_scale=args.max_total_scale,
    )
    surfaces = [
        build_surface_rows(
            args=args,
            bundles=bundles,
            surface=parse_surface(raw),
        )
        for raw in args.surface
    ]
    dev_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.train_split]
    ]
    test_rows = [
        row
        for surface in surfaces
        for row in surface['rows'][args.eval_split]
    ]
    cross_dev_rows = select_cross_zero(dev_rows)
    cross_test_rows = select_cross_zero(test_rows)
    payload = {
        'all_feature_stats': {
            'dev': feature_stats(dev_rows, ALL_FEATURES),
            'test': feature_stats(test_rows, ALL_FEATURES),
        },
        'all_transfer': split_feature_transfer(
            dev_rows,
            test_rows,
            ALL_FEATURES,
        ),
        'config': {
            'features': list(ALL_FEATURES),
            'interaction_features': list(INTERACTION_FEATURES),
            'label': LABEL,
            'top_singles': args.top_singles,
        },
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
        'schema': 'm784_interaction_witness_observability_v1',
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
