#!/usr/bin/env python3
"""Audit whether one local score can represent the M1549 top99 teacher.

Teacher construction is qrels-free.  Relevance labels are used only after all
rankings and model parameters have been frozen, to measure retrieval gain.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import psycopg
from psycopg import sql
from sklearn.ensemble import HistGradientBoostingRegressor

from evaluate_ii42_beir15_native_baselines import (
    fetch_dataset_info,
    load_qrels,
    load_queries,
    metrics_for_query,
)
from ii42_plain_query import plain_text_to_raw_terms
from research_sae_m1546_exact_hybrid_capacity import fixed_union


SCHEMA = 'm1550_unified_score_representability_v1'
POLICIES = (
    'dense',
    'm1549_teacher',
    'local_linear',
    'local_nonlinear',
    'context_nonlinear',
)
QUALITY_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass
class QueryCase:
    """One qrels-blind teacher case plus evaluation-only relevance labels."""

    dataset: str
    query_id: str
    candidates: list[str]
    dense: list[str]
    bm25: list[str]
    teacher: list[str]
    local_features: np.ndarray
    context_features: np.ndarray
    target: np.ndarray
    sample_weight: np.ndarray
    dense_scores: np.ndarray
    qrels: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='ii42_beir15')
    parser.add_argument('--datasets', default='nfcorpus,scifact,fiqa')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-summary', type=Path, default=Path(
        'runs/m1549f-native-official15-v1/summary.json'
    ))
    parser.add_argument('--dense-k', type=int, default=256)
    parser.add_argument('--lexical-reserve', type=int, default=16)
    parser.add_argument('--preserve-top-k', type=int, default=99)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=50)
    parser.add_argument('--max-train-rows', type=int, default=250_000)
    parser.add_argument('--model-iterations', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1550)
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def qident(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def query_dense_scores(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    doc_table: str,
    query_embedding: str,
    k: int,
) -> list[tuple[str, float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT d.doc_id,
                   (1.0 - (d.embedding <=> %s::halfvec))::float8 AS score
            FROM {}.{} d
            ORDER BY d.embedding <=> %s::halfvec, d.doc_id
            LIMIT %s
        """).format(qident(schema), qident(doc_table)),
        (query_embedding, query_embedding, k),
    ).fetchall()
    return [(str(doc_id), float(score)) for doc_id, score in rows]


def query_bm25_scores(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    doc_table: str,
    query_text: str,
    k: int,
) -> list[tuple[str, float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT d.doc_id, h.score::float8
            FROM ii42_query(%s::regclass, %s, %s, NULL) h
            JOIN {}.{} d ON d.ctid = h.ctid
            ORDER BY h.score DESC, d.doc_id
        """).format(qident(schema), qident(doc_table)),
        (f'{schema}.{doc_table}_bm25_idx', query_text, k),
    ).fetchall()
    return [(str(doc_id), float(score)) for doc_id, score in rows]


def query_selected_dense_scores(
    conn: psycopg.Connection[Any],
    *,
    schema: str,
    doc_table: str,
    query_embedding: str,
    doc_ids: Sequence[str],
) -> dict[str, float]:
    if not doc_ids:
        return {}
    rows = conn.execute(
        sql.SQL("""
            WITH query_vector AS (
                SELECT %s::halfvec AS embedding
            )
            SELECT d.doc_id,
                   (1.0 - (d.embedding <=> q.embedding))::float8 AS score
            FROM {}.{} d
            CROSS JOIN query_vector q
            WHERE d.doc_id = ANY(%s::text[])
        """).format(qident(schema), qident(doc_table)),
        (query_embedding, list(doc_ids)),
    ).fetchall()
    return {str(doc_id): float(score) for doc_id, score in rows}


def protected_teacher_order(
    candidates: Sequence[str],
    dense: Sequence[str],
    bm25: Sequence[str],
    *,
    preserve_top_k: int,
) -> list[str]:
    preserved = list(dense[:preserve_top_k])
    preserved_set = set(preserved)
    dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense, start=1)}
    bm25_rank = {doc_id: rank for rank, doc_id in enumerate(bm25, start=1)}
    tail = [doc_id for doc_id in candidates if doc_id not in preserved_set]
    tail.sort(key=lambda doc_id: (
        bm25_rank.get(doc_id, 1_000_000_000),
        dense_rank.get(doc_id, 1_000_000_000),
        doc_id,
    ))
    return preserved + tail


def safe_zscore(values: np.ndarray) -> np.ndarray:
    deviation = float(values.std())
    if deviation <= 1.0e-12:
        return np.zeros_like(values)
    return (values - float(values.mean())) / deviation


def build_features(
    *,
    candidates: Sequence[str],
    dense: Sequence[str],
    bm25: Sequence[str],
    dense_score_by_id: dict[str, float],
    bm25_score_by_id: dict[str, float],
    query_text: str,
    teacher: Sequence[str],
    preserve_top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dense_rank = {doc_id: rank for rank, doc_id in enumerate(dense, start=1)}
    bm25_rank = {doc_id: rank for rank, doc_id in enumerate(bm25, start=1)}
    dense_values = np.asarray(
        [dense_score_by_id[doc_id] for doc_id in candidates],
        dtype=np.float32,
    )
    bm25_values = np.asarray(
        [bm25_score_by_id.get(doc_id, 0.0) for doc_id in candidates],
        dtype=np.float32,
    )
    query_terms = max(1, len(query_text.split()))
    local = np.asarray([
        [
            float(dense_values[index]),
            float(bm25_values[index]),
            float(doc_id in dense_rank),
            float(doc_id in bm25_rank),
            math.log1p(query_terms),
        ]
        for index, doc_id in enumerate(candidates)
    ], dtype=np.float32)

    dense_z = safe_zscore(dense_values)
    bm25_z = safe_zscore(bm25_values)
    boundary_score = dense_score_by_id[dense[preserve_top_k - 1]]
    context = np.asarray([
        [
            *local[index].tolist(),
            min(dense_rank.get(doc_id, len(dense) + 1), len(dense) + 1)
            / float(len(dense) + 1),
            min(bm25_rank.get(doc_id, len(bm25) + 1), len(bm25) + 1)
            / float(len(bm25) + 1),
            float(dense_z[index]),
            float(bm25_z[index]),
            float(dense_values[index] - boundary_score),
            float(dense_rank.get(doc_id, 1_000_000) <= preserve_top_k),
        ]
        for index, doc_id in enumerate(candidates)
    ], dtype=np.float32)

    teacher_rank = {doc_id: rank for rank, doc_id in enumerate(teacher, start=1)}
    size = float(len(candidates))
    target = np.empty(len(candidates), dtype=np.float32)
    weight = np.full(len(candidates), 0.25, dtype=np.float32)
    for index, doc_id in enumerate(candidates):
        rank = teacher_rank[doc_id]
        if rank <= preserve_top_k:
            target[index] = 4.0 - rank / 100.0
            weight[index] = 2.0
        elif rank == preserve_top_k + 1:
            target[index] = 2.0
            weight[index] = 25.0
        else:
            target[index] = 1.0 - rank / size
            if rank <= preserve_top_k + 16:
                weight[index] = 5.0
    return local, context, target, weight, dense_values


def build_cases(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> list[QueryCase]:
    info = fetch_dataset_info(conn, schema=args.schema, dataset=dataset)
    doc_table = str(info['table_name'])
    probes = info['vector_probes']
    if probes is None:
        conn.execute('RESET vchordrq.probes')
    else:
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('vchordrq.probes', str(probes)),
        )
    queries = load_queries(conn, schema=args.schema, dataset=dataset, limit=0)
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    qrels = load_qrels(conn, schema=args.schema, dataset=dataset)
    cases = []
    started = time.monotonic()
    total_k = args.dense_k + args.lexical_reserve
    for offset, query in enumerate(queries, start=1):
        query_id = str(query['query_id'])
        if query_id not in qrels:
            continue
        dense_rows = query_dense_scores(
            conn,
            schema=args.schema,
            doc_table=doc_table,
            query_embedding=str(query['embedding']),
            k=args.dense_k,
        )
        bm25_rows = query_bm25_scores(
            conn,
            schema=args.schema,
            doc_table=doc_table,
            query_text=plain_text_to_raw_terms(str(query['text'])),
            k=args.dense_k,
        )
        dense = [doc_id for doc_id, _ in dense_rows]
        bm25 = [doc_id for doc_id, _ in bm25_rows]
        candidates = fixed_union(
            dense,
            bm25,
            semantic_prefix=args.dense_k,
            total_k=total_k,
        )
        dense_score_by_id = dict(dense_rows)
        missing_dense = [
            doc_id for doc_id in candidates if doc_id not in dense_score_by_id
        ]
        dense_score_by_id.update(query_selected_dense_scores(
            conn,
            schema=args.schema,
            doc_table=doc_table,
            query_embedding=str(query['embedding']),
            doc_ids=missing_dense,
        ))
        if set(candidates) - set(dense_score_by_id):
            raise ValueError(f'{dataset}/{query_id}: missing dense scores')
        bm25_score_by_id = dict(bm25_rows)
        teacher = protected_teacher_order(
            candidates,
            dense,
            bm25,
            preserve_top_k=args.preserve_top_k,
        )
        local, context, target, weight, dense_values = build_features(
            candidates=candidates,
            dense=dense,
            bm25=bm25,
            dense_score_by_id=dense_score_by_id,
            bm25_score_by_id=bm25_score_by_id,
            query_text=str(query['text']),
            teacher=teacher,
            preserve_top_k=args.preserve_top_k,
        )
        cases.append(QueryCase(
            dataset=dataset,
            query_id=query_id,
            candidates=candidates,
            dense=dense,
            bm25=bm25,
            teacher=teacher,
            local_features=local,
            context_features=context,
            target=target,
            sample_weight=weight,
            dense_scores=dense_values,
            qrels=qrels[query_id],
        ))
        if args.progress_every > 0 and len(cases) % args.progress_every == 0:
            print(
                f'[m1550] {dataset} {len(cases)}/{len(queries)} '
                f'elapsed_s={time.monotonic() - started:.1f}',
                flush=True,
            )
    return cases


def ordered_by_scores(case: QueryCase, scores: np.ndarray) -> list[str]:
    order = sorted(
        range(len(case.candidates)),
        key=lambda index: (
            -float(scores[index]),
            -float(case.dense_scores[index]),
            case.candidates[index],
        ),
    )
    return [case.candidates[index] for index in order]


def global_scales(cases: Sequence[QueryCase]) -> tuple[float, float]:
    dense = np.concatenate([case.local_features[:, 0] for case in cases])
    bm25 = np.concatenate([case.local_features[:, 1] for case in cases])
    return max(float(dense.std()), 1.0e-6), max(float(bm25.std()), 1.0e-6)


def linear_rankings(
    cases: Sequence[QueryCase],
    *,
    alpha: float,
    scales: tuple[float, float],
) -> list[list[str]]:
    dense_scale, bm25_scale = scales
    rankings = []
    for case in cases:
        scores = (
            case.local_features[:, 0] / dense_scale
            + alpha * case.local_features[:, 1] / bm25_scale
        )
        rankings.append(ordered_by_scores(case, scores))
    return rankings


def imitation_metrics(
    cases: Sequence[QueryCase],
    rankings: Sequence[Sequence[str]],
    *,
    preserve_top_k: int,
) -> dict[str, float]:
    head_retention = []
    overlap_10 = []
    overlap_100 = []
    boundary_recovery = []
    exact_boundary = []
    for case, ranking in zip(cases, rankings, strict=True):
        top10 = set(ranking[:10])
        top100 = set(ranking[:100])
        teacher_top100 = set(case.teacher[:100])
        head = set(case.dense[:preserve_top_k])
        head_retention.append(len(head & top100) / float(preserve_top_k))
        overlap_10.append(len(set(case.dense[:10]) & top10) / 10.0)
        overlap_100.append(len(teacher_top100 & top100) / 100.0)
        target = case.teacher[preserve_top_k]
        boundary_recovery.append(float(target in top100))
        exact_boundary.append(float(ranking[preserve_top_k] == target))
    return {
        'boundary_target_at_100': statistics.fmean(boundary_recovery),
        'dense_head_retention_at_100': statistics.fmean(head_retention),
        'dense_overlap_at_10': statistics.fmean(overlap_10),
        'exact_boundary_rank': statistics.fmean(exact_boundary),
        'teacher_top100_overlap': statistics.fmean(overlap_100),
    }


def select_alpha(
    cases: Sequence[QueryCase],
    *,
    preserve_top_k: int,
) -> tuple[float, tuple[float, float], list[dict[str, Any]]]:
    alphas = (
        0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08,
        0.16, 0.32, 0.64, 1.0, 2.0, 4.0,
    )
    scales = global_scales(cases)
    sweep = []
    for alpha in alphas:
        metrics = imitation_metrics(
            cases,
            linear_rankings(cases, alpha=alpha, scales=scales),
            preserve_top_k=preserve_top_k,
        )
        sweep.append({'alpha': alpha, **metrics})
    eligible = [
        row for row in sweep
        if row['dense_head_retention_at_100'] >= 0.99
        and row['dense_overlap_at_10'] >= 0.999
    ]
    selected = max(
        eligible,
        key=lambda row: (
            row['boundary_target_at_100'],
            row['teacher_top100_overlap'],
            -row['alpha'],
        ),
        default=sweep[0],
    )
    return float(selected['alpha']), scales, sweep


def stack_training_rows(
    cases: Sequence[QueryCase],
    *,
    context: bool,
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.concatenate([
        case.context_features if context else case.local_features
        for case in cases
    ])
    target = np.concatenate([case.target for case in cases])
    weight = np.concatenate([case.sample_weight for case in cases])
    if max_rows > 0 and len(target) > max_rows:
        rng = np.random.default_rng(seed)
        protected = np.flatnonzero(target >= 1.99)
        remainder = np.flatnonzero(target < 1.99)
        remaining_budget = max(0, max_rows - len(protected))
        sampled = rng.choice(
            remainder,
            size=min(remaining_budget, len(remainder)),
            replace=False,
        )
        selected = np.concatenate([protected, sampled])
        rng.shuffle(selected)
        features = features[selected]
        target = target[selected]
        weight = weight[selected]
    return features, target, weight


def fit_model(
    cases: Sequence[QueryCase],
    *,
    context: bool,
    args: argparse.Namespace,
    seed_offset: int,
) -> HistGradientBoostingRegressor:
    features, target, weight = stack_training_rows(
        cases,
        context=context,
        max_rows=args.max_train_rows,
        seed=args.seed + seed_offset,
    )
    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        l2_regularization=0.2,
        max_iter=args.model_iterations,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        random_state=args.seed + seed_offset,
    )
    model.fit(features, target, sample_weight=weight)
    return model


def model_rankings(
    cases: Sequence[QueryCase],
    *,
    model: HistGradientBoostingRegressor,
    context: bool,
) -> list[list[str]]:
    result = []
    for case in cases:
        features = case.context_features if context else case.local_features
        result.append(ordered_by_scores(case, model.predict(features)))
    return result


def overlap(left: Sequence[str], right: Sequence[str], k: int) -> float:
    return len(set(left[:k]) & set(right[:k])) / float(k)


def evaluate_rankings(
    cases: Sequence[QueryCase],
    rankings: Sequence[Sequence[str]],
    *,
    candidate_union: bool,
    preserve_top_k: int,
) -> dict[str, Any]:
    rows = []
    for case, ranking in zip(cases, rankings, strict=True):
        candidate_k = len(ranking) if candidate_union else min(256, len(ranking))
        quality = metrics_for_query(
            list(ranking),
            case.qrels,
            candidate_k=candidate_k,
        )
        rows.append({
            **quality,
            'boundary_target_at_100': float(
                case.teacher[preserve_top_k] in set(ranking[:100])
            ),
            'dense_head_retention_at_100': (
                len(set(case.dense[:preserve_top_k]) & set(ranking[:100]))
                / float(preserve_top_k)
            ),
            'dense_overlap_at_10': overlap(ranking, case.dense, 10),
            'dense_overlap_at_100': overlap(ranking, case.dense, 100),
            'teacher_top100_overlap': overlap(ranking, case.teacher, 100),
        })
    keys = tuple(rows[0])
    return {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in keys
    } | {'query_count': len(rows)}


def quality_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate[key]) - float(baseline[key])
        for key in QUALITY_KEYS
    }


def gain_retention(
    candidate: dict[str, Any],
    dense: dict[str, Any],
    teacher: dict[str, Any],
) -> float | None:
    teacher_gain = float(teacher['recall_at_100']) - float(dense['recall_at_100'])
    if teacher_gain <= 1.0e-12:
        return None
    candidate_gain = (
        float(candidate['recall_at_100']) - float(dense['recall_at_100'])
    )
    return candidate_gain / teacher_gain


def evaluate_fold(
    *,
    train: Sequence[QueryCase],
    holdout: Sequence[QueryCase],
    holdout_name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    alpha, scales, alpha_sweep = select_alpha(
        train,
        preserve_top_k=args.preserve_top_k,
    )
    local_model = fit_model(
        train,
        context=False,
        args=args,
        seed_offset=1,
    )
    context_model = fit_model(
        train,
        context=True,
        args=args,
        seed_offset=2,
    )
    rankings = {
        'dense': [case.dense for case in holdout],
        'm1549_teacher': [case.teacher for case in holdout],
        'local_linear': linear_rankings(
            holdout,
            alpha=alpha,
            scales=scales,
        ),
        'local_nonlinear': model_rankings(
            holdout,
            model=local_model,
            context=False,
        ),
        'context_nonlinear': model_rankings(
            holdout,
            model=context_model,
            context=True,
        ),
    }
    metrics = {
        policy: evaluate_rankings(
            holdout,
            rows,
            candidate_union=policy != 'dense',
            preserve_top_k=args.preserve_top_k,
        )
        for policy, rows in rankings.items()
    }
    dense = metrics['dense']
    teacher = metrics['m1549_teacher']
    for policy in POLICIES[2:]:
        metrics[policy]['delta_vs_dense'] = quality_delta(
            metrics[policy], dense
        )
        metrics[policy]['recall_gain_retention'] = gain_retention(
            metrics[policy], dense, teacher
        )
    teacher['delta_vs_dense'] = quality_delta(teacher, dense)
    return {
        'holdout': holdout_name,
        'query_count': len(holdout),
        'selected_alpha': alpha,
        'train_datasets': sorted({case.dataset for case in train}),
        'alpha_sweep': alpha_sweep,
        'metrics': metrics,
    }


def macro_policy(
    folds: Sequence[dict[str, Any]],
    policy: str,
) -> dict[str, Any]:
    rows = [fold['metrics'][policy] for fold in folds]
    scalar_keys = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key != 'query_count'
    ]
    result = {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in scalar_keys
        if all(row.get(key) is not None for row in rows)
    }
    result['query_count'] = sum(int(row['query_count']) for row in rows)
    return result


def load_reference(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {str(row['dataset']): row for row in payload['datasets']}


def reproduction_gate(
    folds: Sequence[dict[str, Any]],
    *,
    reference: dict[str, dict[str, Any]],
    bounded: bool,
) -> dict[str, Any]:
    if bounded:
        return {
            'passed': True,
            'skipped': True,
            'reason': 'bounded query smoke is not comparable to full M1549',
            'max_abs_delta': None,
            'rows': [],
        }
    rows = []
    max_delta = 0.0
    for fold in folds:
        dataset = fold['holdout']
        if dataset not in reference:
            continue
        live = fold['metrics']['m1549_teacher']
        recorded = reference[dataset]['variants'][
            'additive_head99_bm25'
        ]['quality']
        deltas = {
            key: float(live[key]) - float(recorded[key])
            for key in QUALITY_KEYS
        }
        max_delta = max(max_delta, *(abs(value) for value in deltas.values()))
        rows.append({'dataset': dataset, 'delta': deltas})
    return {
        'passed': bool(rows) and max_delta <= 1.0e-9,
        'max_abs_delta': max_delta,
        'rows': rows,
    }


def policy_gate(
    folds: Sequence[dict[str, Any]],
    *,
    policy: str,
) -> dict[str, Any]:
    failures = []
    for fold in folds:
        dense = fold['metrics']['dense']
        row = fold['metrics'][policy]
        retention = row.get('recall_gain_retention')
        reasons = []
        if row['dense_head_retention_at_100'] < 0.99:
            reasons.append('dense_head')
        if row['boundary_target_at_100'] < 0.50:
            reasons.append('boundary_recovery')
        if retention is not None and retention < 0.50:
            reasons.append('recall_gain_retention')
        if row['ndcg_at_10'] < dense['ndcg_at_10'] - 1.0e-12:
            reasons.append('ndcg_harm')
        if row['mrr_at_20'] < dense['mrr_at_20'] - 1.0e-12:
            reasons.append('mrr_harm')
        if reasons:
            failures.append({'dataset': fold['holdout'], 'reasons': reasons})
    return {'passed': not failures, 'failures': failures}


def render_markdown(payload: dict[str, Any]) -> str:
    reproduction_delta = payload['reproduction_gate']['max_abs_delta']
    lines = [
        '# M1550 Unified Score Representability Audit',
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        f"Teacher reproduction: `{payload['reproduction_gate']['passed']}` "
        f"(max delta `{reproduction_delta}`).",
        '',
        '| Holdout | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | '
        'O@10 | O@100 | Head@100 | Target@100 | Gain kept |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for fold in payload['folds']:
        for policy in POLICIES:
            row = fold['metrics'][policy]
            retention = row.get('recall_gain_retention')
            retention_text = '-' if retention is None else f'{retention:.3f}'
            lines.append(
                f"| {fold['holdout']} | {policy} | "
                f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
                f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
                f"{row['candidate_upper_bound']:.6f} | "
                f"{row['dense_overlap_at_10']:.6f} | "
                f"{row['dense_overlap_at_100']:.6f} | "
                f"{row['dense_head_retention_at_100']:.6f} | "
                f"{row['boundary_target_at_100']:.6f} | {retention_text} |"
            )
    lines.extend([
        '',
        '## Gates',
        '',
        f"- Local linear: `{payload['gates']['local_linear']['passed']}`",
        f"- Local nonlinear: `{payload['gates']['local_nonlinear']['passed']}`",
        f"- Context nonlinear: `{payload['gates']['context_nonlinear']['passed']}`",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    datasets = parse_csv(args.datasets)
    if len(datasets) < 3:
        raise ValueError('at least three datasets are required for LODO')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    started = time.monotonic()
    cases_by_dataset: dict[str, list[QueryCase]] = {}
    with psycopg.connect(args.dsn) as conn:
        conn.prepare_threshold = None
        conn.execute('SELECT set_config(%s, %s, false)', ('statement_timeout', '0'))
        for dataset in datasets:
            cases_by_dataset[dataset] = build_cases(
                conn,
                args=args,
                dataset=dataset,
            )

    folds = []
    for holdout in datasets:
        train = [
            case
            for dataset, cases in cases_by_dataset.items()
            if dataset != holdout
            for case in cases
        ]
        folds.append(evaluate_fold(
            train=train,
            holdout=cases_by_dataset[holdout],
            holdout_name=holdout,
            args=args,
        ))

    reference = load_reference(args.reference_summary)
    reproduction = reproduction_gate(
        folds,
        reference=reference,
        bounded=args.limit_queries > 0,
    )
    gates = {
        policy: policy_gate(folds, policy=policy)
        for policy in POLICIES[2:]
    }
    local_passed = gates['local_linear']['passed'] or gates[
        'local_nonlinear'
    ]['passed']
    context_passed = gates['context_nonlinear']['passed']
    if args.limit_queries > 0:
        decision = 'continue_full_m1550_after_bounded_smoke'
        interpretation = (
            'The bounded run validates the teacher, feature, LODO, and report '
            'path. Its retrieval metrics are not a promotion surface; continue '
            'to the full three-dataset audit.'
        )
    elif not reproduction['passed']:
        decision = 'stop_teacher_reproduction_mismatch'
        interpretation = (
            'The live teacher does not reproduce M1549. Do not train until '
            'the native ranking or data drift is resolved.'
        )
    elif local_passed:
        decision = 'authorize_m1551_frozen_local_residual_head'
        interpretation = (
            'A qrels-free pair-local score passes held-out safety and gain '
            'retention. Frozen dense-root residual-head training is justified.'
        )
    elif context_passed:
        decision = 'authorize_m1551_with_required_protected_tail_controller'
        interpretation = (
            'Pair-local scoring cannot carry the teacher safely, while rank '
            'context can. Continue only with a protected-tail controller as '
            'part of the single native index contract.'
        )
    else:
        decision = 'stop_neural_residual_current_teacher'
        interpretation = (
            'Neither local nor context-conditioned students retain the M1549 '
            'signal safely. Keep deterministic M1549 and redesign the teacher '
            'before spending GPU time.'
        )
    payload = {
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'decision': decision,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'gates': gates,
        'interpretation': interpretation,
        'macro': {
            policy: macro_policy(folds, policy)
            for policy in POLICIES
        },
        'qrels_usage': 'evaluation_and_query_eligibility_only',
        'reproduction_gate': reproduction,
        'schema': SCHEMA,
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'decision': decision,
        'elapsed_seconds': payload['elapsed_seconds'],
        'gates': gates,
        'reproduction_gate': reproduction,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
