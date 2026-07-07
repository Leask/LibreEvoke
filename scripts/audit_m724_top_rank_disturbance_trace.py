#!/usr/bin/env python3
"""Trace top-rank disturbance queries from M722/M723."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import evaluate_m722_p1p3_pair_interaction_retrieval_bridge as m722
import train_m720_pair_interaction_native_replay as m720
from audit_m700_dense_boundary_atom_admission import parse_csv
from evaluate_p1_native_atoms_pg import load_dense_rankings
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import query_table_index


DEFAULT_M722_ROOT = Path(
    'runs/m722_p1p3_pair_interaction_retrieval_bridge_shared15_v1',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m724_top_rank_disturbance_trace_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Trace M722 top-rank disturbance queries.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--m722-root', type=Path, default=DEFAULT_M722_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=m722.DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--dense-ranking-root', type=Path,
                        default=m722.DEFAULT_DENSE_RANKING_ROOT)
    parser.add_argument('--training-rows', type=Path,
                        default=m722.DEFAULT_TRAINING_ROWS)
    parser.add_argument('--semantic-backend', choices=('model', 'postings', 'table'),
                        default='postings')
    parser.add_argument('--doc-atom-table-template',
                        default='ii42_p1p3.{suffix}_p1_a000_atoms')
    parser.add_argument('--index-regclass-template',
                        default='{base_schema}.docs_{suffix}_p1_a000_idx')
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument('--score-name', default='pair_hgb_rp1')
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--scale', type=float, default=0.02)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int,
                        default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--trace-limit', type=int, default=1000)
    parser.add_argument('--report-limit', type=int, default=30)
    return parser.parse_args()


def metric_delta(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, float]:
    keys = (
        'candidate_upper_bound',
        'dense_overlap_at_100',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    return {
        key: float(candidate[key]) - float(baseline[key])
        for key in keys
    }


def is_tradeoff(delta: dict[str, float]) -> bool:
    useful_gain = (
        delta['candidate_upper_bound'] > 0.0
        or delta['dense_overlap_at_100'] > 0.0
        or delta['recall_at_100'] > 0.0
    )
    rank_hurt = (
        delta['ndcg_at_10'] < 0.0
        or delta['map_at_100'] < 0.0
        or delta['mrr_at_20'] < 0.0
    )
    return useful_gain and rank_hurt


def load_tradeoff_queries(root: Path, limit: int) -> list[dict[str, Any]]:
    selected = []
    for path in sorted((root / 'datasets').glob('*.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        baseline = {
            row['query_id']: row['metrics']
            for row in payload['query_rows']['P1.3']
        }
        candidate = {
            row['query_id']: row['metrics']
            for row in payload['query_rows']['M721b']
        }
        for query_id in sorted(set(baseline) & set(candidate)):
            delta = metric_delta(candidate[query_id], baseline[query_id])
            if not is_tradeoff(delta):
                continue
            selected.append({
                'dataset': payload['dataset'],
                'delta': delta,
                'query_id': query_id,
                'rank_delta_sum': (
                    delta['ndcg_at_10']
                    + delta['map_at_100']
                    + delta['mrr_at_20']
                ),
            })
    selected.sort(key=lambda row: row['rank_delta_sum'])
    return selected[:limit] if limit > 0 else selected


def dense_rank_map(path: Path) -> dict[str, dict[str, int]]:
    rankings = load_dense_rankings(path)
    return {
        query_id: {
            doc_id: rank
            for rank, doc_id in enumerate(doc_ids, start=1)
        }
        for query_id, doc_ids in rankings.items()
    }


def query_ranked_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    eval_args: argparse.Namespace,
    query: Any,
) -> list[tuple[str, float]]:
    if args.semantic_backend == 'postings':
        return m720.query_postings_index(
            conn,
            postings_relation=eval_args.atom_postings_table,
            query=query,
            k=args.k,
        )
    if args.semantic_backend == 'table':
        return query_table_index(
            conn,
            relation=eval_args.doc_atom_table,
            query=query,
            k=args.k,
        )
    doc_ord_map = m720.load_doc_ord_map(conn, eval_args.doc_atom_table)
    rows = m720.query_native_index(
        conn,
        index_regclass=eval_args.index_regclass,
        query=query,
        k=args.k,
    )
    return [
        (doc_ord_map[doc_ord], score)
        for doc_ord, score in rows
        if 0 <= doc_ord < len(doc_ord_map)
    ]


def rank_map(rows: list[tuple[str, float]]) -> dict[str, int]:
    return {
        doc_id: rank
        for rank, (doc_id, _score) in enumerate(rows, start=1)
    }


def score_map(rows: list[tuple[str, float]]) -> dict[str, float]:
    return {
        doc_id: float(score)
        for doc_id, score in rows
    }


def annotate_top_docs(
    rows: list[tuple[str, float]],
    *,
    dense_ranks: dict[str, int],
    qrels: dict[str, float],
    top_k: int,
) -> list[dict[str, Any]]:
    result = []
    for rank, (doc_id, score) in enumerate(rows[:top_k], start=1):
        result.append({
            'dense_rank': dense_ranks.get(doc_id),
            'doc_id': doc_id,
            'rank': rank,
            'relevance': float(qrels.get(doc_id, 0.0)),
            'score': float(score),
        })
    return result


def first_relevant_rank(
    rows: list[tuple[str, float]],
    qrels: dict[str, float],
) -> int | None:
    for rank, (doc_id, _score) in enumerate(rows, start=1):
        if doc_id in qrels:
            return rank
    return None


def relevant_rank_changes(
    *,
    baseline_ranks: dict[str, int],
    baseline_scores: dict[str, float],
    candidate_ranks: dict[str, int],
    candidate_scores: dict[str, float],
    qrels: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    missing_rank = 1_000_000
    for doc_id, relevance in qrels.items():
        base_rank = baseline_ranks.get(doc_id, missing_rank)
        cand_rank = candidate_ranks.get(doc_id, missing_rank)
        rows.append({
            'baseline_rank': None if base_rank == missing_rank else base_rank,
            'baseline_score': baseline_scores.get(doc_id),
            'candidate_rank': None if cand_rank == missing_rank else cand_rank,
            'candidate_score': candidate_scores.get(doc_id),
            'doc_id': doc_id,
            'rank_delta': base_rank - cand_rank,
            'relevance': float(relevance),
        })
    rows.sort(key=lambda row: (
        abs(int(row['rank_delta'])),
        row['doc_id'],
    ), reverse=True)
    return rows[:20]


def classify_trace(trace: dict[str, Any]) -> str:
    base_first = trace['first_relevant_rank']['baseline']
    cand_first = trace['first_relevant_rank']['candidate']
    if base_first is not None and cand_first is not None:
        if base_first <= 20 and cand_first > base_first:
            return 'first_relevant_demoted'
    if base_first is not None and cand_first is None:
        return 'relevant_lost_from_top1000'

    removed_rel = sum(
        1 for row in trace['removed_top10'] if row['relevance'] > 0.0
    )
    added_nonrel = sum(
        1 for row in trace['added_top10'] if row['relevance'] <= 0.0
    )
    if removed_rel > 0 and added_nonrel > 0:
        return 'relevant_top10_replaced_by_nonrel'
    if added_nonrel > 0:
        return 'nonrelevant_top10_intrusion'
    return 'rank_metric_small_perturbation'


def trace_query(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    baseline_query: Any,
    candidate_query: Any,
    dataset: str,
    delta: dict[str, float],
    dense_ranks: dict[str, int],
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    eval_args = m720.build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    baseline_rows = query_ranked_rows(
        conn,
        args=args,
        eval_args=eval_args,
        query=baseline_query,
    )
    candidate_rows = query_ranked_rows(
        conn,
        args=args,
        eval_args=eval_args,
        query=candidate_query,
    )
    baseline_ranks = rank_map(baseline_rows)
    candidate_ranks = rank_map(candidate_rows)
    baseline_scores = score_map(baseline_rows)
    candidate_scores = score_map(candidate_rows)
    baseline_top10 = annotate_top_docs(
        baseline_rows,
        dense_ranks=dense_ranks,
        qrels=qrels,
        top_k=10,
    )
    candidate_top10 = annotate_top_docs(
        candidate_rows,
        dense_ranks=dense_ranks,
        qrels=qrels,
        top_k=10,
    )
    baseline_top10_ids = {row['doc_id'] for row in baseline_top10}
    candidate_top10_ids = {row['doc_id'] for row in candidate_top10}
    trace = {
        'added_top10': [
            row for row in candidate_top10
            if row['doc_id'] not in baseline_top10_ids
        ],
        'baseline_top10': baseline_top10,
        'candidate_top10': candidate_top10,
        'dataset': dataset,
        'delta': delta,
        'first_relevant_rank': {
            'baseline': first_relevant_rank(baseline_rows, qrels),
            'candidate': first_relevant_rank(candidate_rows, qrels),
        },
        'query_id': query_id,
        'relevant_rank_changes': relevant_rank_changes(
            baseline_ranks=baseline_ranks,
            baseline_scores=baseline_scores,
            candidate_ranks=candidate_ranks,
            candidate_scores=candidate_scores,
            qrels=qrels,
        ),
        'removed_top10': [
            row for row in baseline_top10
            if row['doc_id'] not in candidate_top10_ids
        ],
    }
    trace['mechanism'] = classify_trace(trace)
    return trace


def build_query_maps(args: argparse.Namespace, datasets: list[str]) -> dict[str, Any]:
    return {
        dataset: {
            query.query_id: query
            for query in parse_query_atoms(
                args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl',
                id_field='id',
            )
        }
        for dataset in datasets
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    selected = load_tradeoff_queries(args.m722_root, args.trace_limit)
    datasets = sorted({row['dataset'] for row in selected})
    args.datasets = ','.join(datasets)
    args.budgets = str(args.budget)
    args.scales = str(args.scale)
    args.score_names = args.score_name
    variant = m722.variant_from_args(args)
    query_maps = build_query_maps(args, datasets)
    traces = []
    with psycopg.connect(args.dsn) as conn:
        candidate_queries, generation_meta = m722.build_candidate_queries(
            conn,
            args,
            variant,
        )
        qrels_by_dataset = {
            dataset: load_qrels(conn, schema=args.base_schema, dataset=dataset)
            for dataset in datasets
        }
        dense_by_dataset = {
            dataset: dense_rank_map(
                args.dense_ranking_root / dataset / 'dense_rankings.jsonl',
            )
            for dataset in datasets
        }
        for index, row in enumerate(selected, start=1):
            dataset = row['dataset']
            query_id = row['query_id']
            baseline_query = query_maps[dataset].get(query_id)
            candidate_query = candidate_queries.get((dataset, query_id))
            if baseline_query is None or candidate_query is None:
                continue
            trace = trace_query(
                conn,
                args=args,
                baseline_query=baseline_query,
                candidate_query=candidate_query,
                dataset=dataset,
                delta=row['delta'],
                dense_ranks=dense_by_dataset[dataset].get(query_id, {}),
                qrels=qrels_by_dataset[dataset].get(query_id, {}),
                query_id=query_id,
            )
            traces.append(trace)
            if index % 10 == 0:
                print(json.dumps({
                    'processed': index,
                    'selected': len(selected),
                    'stage': 'm724_trace_progress',
                }, sort_keys=True), flush=True)
    mechanism_counts = Counter(trace['mechanism'] for trace in traces)
    return {
        'config': {
            'm722_root': str(args.m722_root),
            'trace_limit': args.trace_limit,
            'variant': variant.name,
        },
        'generation': generation_meta,
        'macro': {
            'mechanism_counts': dict(sorted(mechanism_counts.items())),
            'selected_queries': len(selected),
            'traced_queries': len(traces),
        },
        'schema': 'm724_top_rank_disturbance_trace_v1',
        'traces': traces,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    counts = payload['macro']['mechanism_counts']
    lines = [
        '# M724 Top-Rank Disturbance Trace',
        '',
        'M724 traces the M723 useful-gain tradeoff queries through the native '
        'P1.3 postings scorer to identify why M721b hurts early-rank metrics.',
        '',
        '## Mechanism Counts',
        '',
        '| Mechanism | Queries |',
        '| --- | ---: |',
    ]
    for mechanism, count in counts.items():
        lines.append(f'| `{mechanism}` | {count} |')
    lines.extend([
        '',
        '## Worst Traces',
        '',
        '| Dataset | Query | Mechanism | dNDCG@10 | dMAP@100 | dMRR@20 | '
        'First rel base -> cand | Removed relevant top10 | Added nonrel top10 |',
        '| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |',
    ])
    for trace in payload['traces'][:payload['config'].get('report_limit', 30)]:
        delta = trace['delta']
        first = trace['first_relevant_rank']
        removed_relevant = sum(
            1 for row in trace['removed_top10'] if row['relevance'] > 0.0
        )
        added_nonrel = sum(
            1 for row in trace['added_top10'] if row['relevance'] <= 0.0
        )
        lines.append(
            f"| `{trace['dataset']}` | `{trace['query_id']}` | "
            f"`{trace['mechanism']}` | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{first['baseline']} -> {first['candidate']} | "
            f"{removed_relevant} | {added_nonrel} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def interpret(payload: dict[str, Any]) -> str:
    counts = payload['macro']['mechanism_counts']
    demoted = counts.get('first_relevant_demoted', 0)
    replaced = counts.get('relevant_top10_replaced_by_nonrel', 0)
    intrusion = counts.get('nonrelevant_top10_intrusion', 0)
    small = counts.get('rank_metric_small_perturbation', 0)
    if demoted + replaced + intrusion > small:
        return (
            'M724 shows the promotion blocker is concrete top-rank '
            'disturbance: relevant head documents are demoted or replaced by '
            'nonrelevant intrusions.  The next compiler gate should constrain '
            'top10/top20 dense-rank margin movement before accepting boundary '
            'expansion atoms.'
        )
    return (
        'M724 shows most harms are small metric perturbations rather than a '
        'single severe mechanism.  The next gate should start with conservative '
        'scale or per-query movement confidence.'
    )


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm724_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm724_report.md'
    payload = evaluate(args)
    payload['config']['report_limit'] = args.report_limit
    payload['interpretation'] = interpret(payload)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
        'traced_queries': payload['macro']['traced_queries'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
