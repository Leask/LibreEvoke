#!/usr/bin/env python3
"""Evaluate M721b pair-interaction query changes on retrieval metrics.

M721b showed that a conservative pair-interaction atom selector can move
dense-boundary pairs on the correct P1.3 signed-dot native surface while
preserving the head.  M722 checks whether that pair-level movement translates
into full retrieval metrics without BM25, reranking, learned gates, or qrels
training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m720_pair_interaction_native_replay as m720
from audit_m700_dense_boundary_atom_admission import parse_csv
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_dense_rankings
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_query_atoms
from run_m674_native_bm25_rescue_sweep import DATASETS
from train_m717_risk_aware_target_set_selector import apply_selected_atoms


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m722_p1p3_pair_interaction_retrieval_bridge_v1',
)
DEFAULT_QUERY_ATOMS_ROOT = Path(
    'runs/m608_p1p3_signed_dot_query_atoms_shared15_v1',
)
DEFAULT_DENSE_RANKING_ROOT = Path(
    'runs/m721_dense_teacher_top256_shared15_v1',
)
DEFAULT_TRAINING_ROWS = Path(
    'runs/m721_dense_boundary_training_rows_shared15_v1/'
    'm653_dense_boundary_training_rows.jsonl',
)
METRIC_NAMES = (
    'candidate_upper_bound',
    'dense_overlap_at_10',
    'dense_overlap_at_50',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'query_support_cosine',
    'query_support_recall',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M721b through full P1.3 retrieval metrics.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_TRAINING_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--dense-ranking-root', type=Path,
                        default=DEFAULT_DENSE_RANKING_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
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
    parser.add_argument('--limit-eval-queries', type=int, default=0)
    return parser.parse_args()


def variant_from_args(args: argparse.Namespace) -> m720.Variant:
    return m720.Variant(
        budget=args.budget,
        name=f'{args.score_name}_b{args.budget}_s{args.scale:g}',
        scale=args.scale,
        score_name=args.score_name,
    )


def digest_query_ids(query_rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for query_id in sorted(str(row['query_id']) for row in query_rows):
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def dense_overlap(
    ranked_docs: list[str],
    dense_rankings: dict[str, list[str]],
    query_id: str,
    k: int,
) -> float | None:
    dense_docs = dense_rankings.get(query_id)
    if not dense_docs:
        return None
    return len(set(ranked_docs[:k]) & set(dense_docs[:k])) / float(k)


def query_weight_map(query: QueryAtoms) -> dict[int, float]:
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(query.atom_ids, query.atom_impacts,
                                   strict=False)
    }


def support_stats(
    baseline: QueryAtoms,
    candidate: QueryAtoms,
) -> dict[str, float]:
    baseline_weights = query_weight_map(baseline)
    candidate_weights = query_weight_map(candidate)
    shared = set(baseline_weights) & set(candidate_weights)
    dot = sum(
        baseline_weights[atom_id] * candidate_weights[atom_id]
        for atom_id in shared
    )
    baseline_norm = sum(value * value for value in baseline_weights.values())
    candidate_norm = sum(value * value for value in candidate_weights.values())
    denom = max((baseline_norm * candidate_norm) ** 0.5, 1.0e-12)
    return {
        'query_support_cosine': dot / denom,
        'query_support_recall': (
            len(shared) / float(len(baseline_weights))
            if baseline_weights else 1.0
        ),
    }


def build_candidate_queries(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    variant: m720.Variant,
) -> tuple[dict[tuple[str, str], QueryAtoms], dict[str, Any]]:
    m720.patch_imported_eval_helpers()
    entries = m720.collect_entries(conn, args)
    doc_atoms = m720.load_pair_doc_atoms(conn, args=args, entries=entries)
    records = m720.build_atom_records(
        args=args,
        doc_atoms_by_dataset=doc_atoms,
        entries=entries,
    )
    target_model, risk_model, training = m720.train_pair_models(records)
    m720.score_records(
        records=records,
        risk_model=risk_model,
        target_model=target_model,
    )
    records_by_entry, _entry_by_id = m720.group_records_by_entry(records)

    generated: dict[tuple[str, str], QueryAtoms] = {}
    selected_counts = []
    selected_target_counts = []
    selected_negative_counts = []
    for entry in entries:
        selected = m720.select_records(
            entry=entry,
            records=records_by_entry[id(entry)],
            variant=variant,
        )
        generated[(entry.dataset, entry.query.query_id)] = apply_selected_atoms(
            max_query_atoms=args.max_query_atoms,
            query=entry.query,
            selected=selected,
            variant=variant,
        )
        target_atoms = set(entry.target_atoms)
        negative_atoms = set(entry.negative_only_atoms)
        selected_counts.append(len(selected))
        selected_target_counts.append(
            sum(int(row['atom_id']) in target_atoms for row in selected),
        )
        selected_negative_counts.append(
            sum(int(row['atom_id']) in negative_atoms for row in selected),
        )

    selected_total = sum(selected_counts)
    metadata = {
        'candidate_query_count': len(generated),
        'mean_selected_atoms': mean([float(value) for value in selected_counts]),
        'selected_negative_only_share': (
            sum(selected_negative_counts) / float(selected_total)
            if selected_total else 0.0
        ),
        'selected_target_share': (
            sum(selected_target_counts) / float(selected_total)
            if selected_total else 0.0
        ),
        'training': training,
    }
    return generated, metadata


def query_ranked_docs(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    eval_args: argparse.Namespace,
    query: QueryAtoms,
) -> list[str]:
    if args.semantic_backend == 'postings':
        rows = m720.query_postings_index(
            conn,
            postings_relation=eval_args.atom_postings_table,
            query=query,
            k=args.k,
        )
        return [doc_id for doc_id, _score in rows]
    if args.semantic_backend == 'table':
        rows = m720.query_table_index(
            conn,
            relation=eval_args.doc_atom_table,
            query=query,
            k=args.k,
        )
        return [doc_id for doc_id, _score in rows]
    doc_ord_map = m720.load_doc_ord_map(conn, eval_args.doc_atom_table)
    rows = m720.query_native_index(
        conn,
        index_regclass=eval_args.index_regclass,
        query=query,
        k=args.k,
    )
    return [
        doc_ord_map[doc_ord]
        for doc_ord, _score in rows
        if 0 <= doc_ord < len(doc_ord_map)
    ]


def metrics_for_ranked_docs(
    *,
    candidate_query: QueryAtoms,
    dense_rankings: dict[str, list[str]],
    ranked_docs: list[str],
    qrels: dict[str, float],
    source_query: QueryAtoms,
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = metrics_for_query(
        ranked_docs,
        qrels,
        candidate_k=1000,
    )
    for k in (10, 50, 100, 256):
        metrics[f'dense_overlap_at_{k}'] = dense_overlap(
            ranked_docs,
            dense_rankings,
            source_query.query_id,
            k,
        )
    metrics.update(support_stats(source_query, candidate_query))
    return metrics


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    candidate_queries: dict[tuple[str, str], QueryAtoms],
    dataset: str,
) -> dict[str, Any]:
    started = time.monotonic()
    eval_args = m720.build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = parse_query_atoms(
        args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl',
        id_field='id',
    )
    if args.limit_eval_queries > 0:
        queries = queries[:args.limit_eval_queries]
    qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    dense_rankings = load_dense_rankings(
        args.dense_ranking_root / dataset / 'dense_rankings.jsonl',
    )
    source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for query_index, query in enumerate(queries, start=1):
        if query.query_id not in qrels:
            continue
        candidate_query = candidate_queries.get((dataset, query.query_id), query)
        for source, active_query in (
            ('P1.3', query),
            ('M721b', candidate_query),
        ):
            ranked_docs = query_ranked_docs(
                conn,
                args=args,
                eval_args=eval_args,
                query=active_query,
            )
            metrics = metrics_for_ranked_docs(
                candidate_query=active_query,
                dense_rankings=dense_rankings,
                ranked_docs=ranked_docs,
                qrels=qrels[query.query_id],
                source_query=query,
            )
            source_rows[source].append({
                'candidate_count': len(ranked_docs),
                'metrics': metrics,
                'query_id': query.query_id,
            })
        if query_index % 25 == 0:
            print(json.dumps({
                'dataset': dataset,
                'processed_queries': query_index,
                'stage': 'm722_eval_progress',
            }, sort_keys=True), flush=True)

    summaries = {
        source: summarize_query_rows(rows)
        for source, rows in source_rows.items()
    }
    return {
        'dataset': dataset,
        'elapsed_s': time.monotonic() - started,
        'query_rows': source_rows,
        'summaries': summaries,
    }


def mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


def summarize_query_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        'query_count': len(rows),
        'query_ids_sha256': digest_query_ids(rows),
    }
    for name in METRIC_NAMES:
        values = [
            row['metrics'].get(name)
            for row in rows
            if row['metrics'].get(name) is not None
        ]
        summary[name] = mean([float(value) for value in values])
    return summary


def macro_summary(datasets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dataset_payload in datasets.values():
        for source, summary in dataset_payload['summaries'].items():
            by_source[source].append(summary)
    result: dict[str, dict[str, Any]] = {}
    for source, rows in by_source.items():
        summary: dict[str, Any] = {
            'dataset_count': len(rows),
            'query_count': sum(int(row['query_count']) for row in rows),
        }
        for name in METRIC_NAMES:
            summary[name] = mean([float(row[name]) for row in rows])
        result[source] = summary
    return result


def metric_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        name: float(candidate.get(name, 0.0)) - float(baseline.get(name, 0.0))
        for name in METRIC_NAMES
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M722 P1.3 Pair-Interaction Retrieval Bridge',
        '',
        'M722 evaluates whether the M721b pair-interaction query changes '
        'translate into retrieval metrics on the frozen P1.3 signed-dot native '
        'posting surface.  It does not use BM25, reranking, learned gates, or '
        'qrels-driven training.',
        '',
        '## Configuration',
        '',
        f"- Variant: `{payload['config']['variant_name']}`",
        f"- Semantic backend: `{payload['config']['semantic_backend']}`",
        f"- Query atom root: `{payload['config']['query_atoms_root']}`",
        f"- Dense ranking root: `{payload['config']['dense_ranking_root']}`",
        f"- Doc atom table template: "
        f"`{payload['config']['doc_atom_table_template']}`",
        '',
        '## Macro',
        '',
        '| Source | Datasets | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | O@256 | CUB | Support cos | Support recall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for source, row in payload['macro'].items():
        lines.append(macro_table_row(source, row))
    if 'P1.3' in payload['macro'] and 'M721b' in payload['macro']:
        delta = metric_delta(payload['macro']['M721b'], payload['macro']['P1.3'])
        lines.extend([
            '',
            '## Macro Delta',
            '',
            '| Comparison | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 | '
            'dO@100 | dO@256 | dCUB | dSupport cos |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            (
                '| M721b - P1.3 | '
                f"{delta['ndcg_at_10']:+.6f} | "
                f"{delta['map_at_100']:+.6f} | "
                f"{delta['recall_at_100']:+.6f} | "
                f"{delta['mrr_at_20']:+.6f} | "
                f"{delta['dense_overlap_at_100']:+.6f} | "
                f"{delta['dense_overlap_at_256']:+.6f} | "
                f"{delta['candidate_upper_bound']:+.6f} | "
                f"{delta['query_support_cosine']:+.6f} |"
            ),
        ])
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | Queries | NDCG@10 | MAP@100 | R@100 | '
        'MRR@20 | O@100 | O@256 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ])
    for dataset, dataset_payload in sorted(payload['datasets'].items()):
        for source, row in dataset_payload['summaries'].items():
            lines.append(dataset_table_row(dataset, source, row))
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def macro_table_row(source: str, row: dict[str, Any]) -> str:
    return (
        f"| `{source}` | {row['dataset_count']} | {row['query_count']} | "
        f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
        f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
        f"{row['dense_overlap_at_100']:.6f} | "
        f"{row['dense_overlap_at_256']:.6f} | "
        f"{row['candidate_upper_bound']:.6f} | "
        f"{row['query_support_cosine']:.6f} | "
        f"{row['query_support_recall']:.6f} |"
    )


def dataset_table_row(
    dataset: str,
    source: str,
    row: dict[str, Any],
) -> str:
    return (
        f"| `{dataset}` | `{source}` | {row['query_count']} | "
        f"{row['ndcg_at_10']:.6f} | {row['map_at_100']:.6f} | "
        f"{row['recall_at_100']:.6f} | {row['mrr_at_20']:.6f} | "
        f"{row['dense_overlap_at_100']:.6f} | "
        f"{row['dense_overlap_at_256']:.6f} | "
        f"{row['candidate_upper_bound']:.6f} |"
    )


def interpret(payload: dict[str, Any]) -> str:
    macro = payload['macro']
    if 'P1.3' not in macro or 'M721b' not in macro:
        return 'M722 did not produce both baseline and candidate macro rows.'
    delta = metric_delta(macro['M721b'], macro['P1.3'])
    dense_ok = delta['dense_overlap_at_100'] >= -1.0e-9
    recall_ok = delta['recall_at_100'] >= -1.0e-9
    cub_ok = delta['candidate_upper_bound'] >= -1.0e-9
    support_ok = macro['M721b']['query_support_recall'] >= 0.999
    rank_ok = (
        delta['ndcg_at_10'] >= -1.0e-9
        and delta['map_at_100'] >= -1.0e-9
        and delta['mrr_at_20'] >= -1.0e-9
    )
    if dense_ok and recall_ok and cub_ok and support_ok and rank_ok:
        return (
            'M722 passes the full first-stage promotion gate: M721b preserves '
            'dense overlap, Recall@100, candidate upper bound, query support, '
            'and ranking metrics on the shared15 native P1.3 surface.'
        )
    if dense_ok and recall_ok and cub_ok and support_ok:
        return (
            'M722 passes the dense-equivalence guard but does not pass the '
            'promotion gate. M721b preserves dense overlap, Recall@100, '
            'candidate upper bound, and query support, but at least one of '
            'NDCG@10, MAP@100, or MRR@20 regresses. Do not promote before '
            'diagnosing the ranking-metric tradeoff.'
        )
    return (
        'M722 does not pass the first-stage dense-equivalence guard. Pair-level '
        'movement exists, but retrieval metrics or dense-equivalence gates '
        'regress; do not scale training before diagnosing this gap.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    variant = variant_from_args(args)
    args.budgets = str(args.budget)
    args.scales = str(args.scale)
    args.score_names = args.score_name
    datasets = parse_csv(args.datasets)
    with psycopg.connect(args.dsn) as conn:
        candidate_queries, generation_meta = build_candidate_queries(
            conn,
            args,
            variant,
        )
        dataset_payloads = {}
        for dataset in datasets:
            print(json.dumps({
                'dataset': dataset,
                'stage': 'm722_dataset_start',
            }, sort_keys=True), flush=True)
            dataset_payload = evaluate_dataset(
                conn,
                args=args,
                candidate_queries=candidate_queries,
                dataset=dataset,
            )
            dataset_payloads[dataset] = {
                'elapsed_s': dataset_payload['elapsed_s'],
                'summaries': dataset_payload['summaries'],
            }
            dataset_path = args.output_root / 'datasets' / f'{dataset}.json'
            dataset_path.parent.mkdir(parents=True, exist_ok=True)
            dataset_path.write_text(
                json.dumps(dataset_payload, indent=2, sort_keys=True) + '\n',
                encoding='utf-8',
            )
            print(json.dumps({
                'dataset': dataset,
                'elapsed_s': dataset_payload['elapsed_s'],
                'stage': 'm722_dataset_done',
            }, sort_keys=True), flush=True)
    payload = {
        'config': {
            'base_schema': args.base_schema,
            'budget': args.budget,
            'datasets': datasets,
            'dense_ranking_root': str(args.dense_ranking_root),
            'doc_atom_table_template': args.doc_atom_table_template,
            'k': args.k,
            'limit_eval_queries': args.limit_eval_queries,
            'limit_queries': args.limit_queries,
            'query_atoms_root': str(args.query_atoms_root),
            'scale': args.scale,
            'score_name': args.score_name,
            'semantic_backend': args.semantic_backend,
            'training_rows': str(args.training_rows),
            'variant_name': variant.name,
        },
        'created_at_unix': time.time(),
        'datasets': dataset_payloads,
        'elapsed_seconds': time.monotonic() - started,
        'generation': generation_meta,
        'macro': macro_summary(dataset_payloads),
        'schema': 'm722_p1p3_pair_interaction_retrieval_bridge_v1',
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm722_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm722_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
