#!/usr/bin/env python3
"""Train M687 metric-aware gate for M686 atom deltas.

M687 keeps the M686 atom model and best conservative delta shape fixed
(`8 atoms`, `scale=0.02`, `shared_boost=1.0`). It changes only admission:

1. run native counterfactual atom-delta evaluation per query;
2. label train queries as metric-safe only when Recall/MAP/CUB do not regress
   and NDCG/MRR stay within a small floor;
3. train a global query gate from inference-time atom/query features; and
4. evaluate the learned gate on holdout/full shared15.

This is not a larger model. It is a metric-aware admission audit for the first
positive M686 atom-level compiler signal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import m670_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m684_query_local_safe_selector import aggregate_dataset_rows
from train_m684_query_local_safe_selector import delta_row
from train_m684_query_local_safe_selector import gate_eval_stats
from train_m684_query_local_safe_selector import gate_score
from train_m684_query_local_safe_selector import metric_row
from train_m684_query_local_safe_selector import parse_csv
from train_m684_query_local_safe_selector import query_ids_for_dataset
from train_m684_query_local_safe_selector import query_result_row
from train_m684_query_local_safe_selector import split_for_query
from train_m684_query_local_safe_selector import summarize_source_rows
from train_m684_query_local_safe_selector import train_gate
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import atom_gate_features
from train_m686_atom_delta_compiler import collect_atom_rows
from train_m686_atom_delta_compiler import docs_for_atom_delta
from train_m686_atom_delta_compiler import docs_for_bm25_reference
from train_m686_atom_delta_compiler import query_map_for_dataset
from train_m686_atom_delta_compiler import train_atom_model
from train_m686_atom_delta_compiler import DEFAULT_M683_ORACLE_ROWS
from train_m686_atom_delta_compiler import DEFAULT_TEACHER_EVENTS
from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from build_m675_retrieval_posting_teacher import load_doc_atoms


DEFAULT_OUTPUT_ROOT = Path('runs/m687_metric_aware_atom_gate_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M687 metric-aware atom admission gate.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--m683-oracle-rows', type=Path,
                        default=DEFAULT_M683_ORACLE_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--output-counterfactual-jsonl', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top95-floor', type=float, default=0.997)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--expansion-scale', type=float, default=0.02)
    parser.add_argument('--shared-boost', type=float, default=1.0)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--max-negative-atoms-per-query', type=int, default=64)
    parser.add_argument('--gate-threshold', type=float, default=0.5)
    parser.add_argument('--gate-threshold-mode', choices=('fixed', 'f05'),
                        default='f05')
    parser.add_argument('--metric-tolerance', type=float, default=1.0e-9)
    parser.add_argument('--ndcg-floor', type=float, default=-5.0e-5)
    parser.add_argument('--mrr-floor', type=float, default=-5.0e-5)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def metric_safe_label(
    *,
    args: argparse.Namespace,
    baseline_row: dict[str, Any],
    candidate_row: dict[str, Any],
) -> tuple[int, list[str]]:
    delta = metric_delta(baseline_row['metrics'], candidate_row['metrics'])
    reasons = []
    tolerance = args.metric_tolerance
    if delta['recall_at_100'] < -tolerance:
        reasons.append('recall_drop')
    if delta['map_at_100'] < -tolerance:
        reasons.append('map_drop')
    if delta['candidate_upper_bound'] < -tolerance:
        reasons.append('cub_drop')
    if delta['ndcg_at_10'] < args.ndcg_floor:
        reasons.append('ndcg_drop')
    if delta['mrr_at_20'] < args.mrr_floor:
        reasons.append('mrr_drop')
    if float(candidate_row.get('top95_overlap', 1.0)) < args.top95_floor:
        reasons.append('top95_drop')
    return (0 if reasons else 1), reasons


def compact_counterfactual(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'gate_applied': bool(row.get('gate_applied', False)),
        'gate_score': float(row.get('gate_score', 0.0)),
        'metrics': row['metrics'],
        'query_id': row['query_id'],
        'top95_overlap': float(row.get('top95_overlap', 1.0)),
    }


def collect_dataset_counterfactuals(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_model: Any,
    dataset: str,
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    qrels = load_qrels(conn, schema=eval_args.base_schema, dataset=dataset)
    query_ids = query_ids_for_dataset(
        limit_queries=args.limit_queries,
        qrels=qrels,
        queries=queries,
    )
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    pools = {}
    doc_ids_to_load = set()
    for query_id in query_ids:
        query = queries[query_id]
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        pool = proposal_pool(
            feature_rows,
            bm25_tail_size=args.bm25_tail_size,
            native_tail_size=args.native_tail_size,
            p1_tail_size=args.p1_tail_size,
            pool_size=args.proposal_pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        boundary = boundary_row(feature_rows)
        pools[query_id] = (boundary, feature_rows, pool, query)
        doc_ids_to_load.update(str(row['doc_id']) for row in pool)
        if boundary:
            doc_ids_to_load.add(str(boundary['doc_id']))
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    rows = []
    for query_id, (boundary, feature_rows, pool, query) in pools.items():
        split = split_for_query(args, dataset=dataset, query_id=query_id)
        baseline_docs = [str(row['doc_id']) for row in baseline_order(feature_rows)]
        m674_docs = [
            str(row['doc_id'])
            for row in m670_order(
                feature_rows,
                preserve_top_k=args.preserve_top_k,
            )
        ]
        atom_rows = atom_candidate_rows(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pool,
            query=query,
        )
        features = atom_gate_features(
            args=args,
            atom_rows=atom_rows,
            feature_rows=feature_rows,
            model=atom_model,
            pool=pool,
            query=query,
        )
        bm25_docs = docs_for_bm25_reference(
            conn,
            args=args,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            pool=pool,
            query=query,
        )
        atom_docs = docs_for_atom_delta(
            conn,
            args=args,
            atom_rows=atom_rows,
            doc_ord_map_table=doc_ord_map_table,
            eval_args=eval_args,
            model=atom_model,
            query=query,
        )
        qrel = qrels[query_id]
        baseline = query_result_row(
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=baseline_docs,
            gate_applied=False,
            gate_score_value=0.0,
            holdout=split == 'holdout',
            overlap_k=None,
            qrels=qrel,
            query_id=query_id,
        )
        atom = query_result_row(
            baseline_docs=baseline_docs,
            candidate_k=args.candidate_k,
            docs=atom_docs,
            gate_applied=True,
            gate_score_value=1.0,
            holdout=split == 'holdout',
            overlap_k=args.preserve_top_k,
            qrels=qrel,
            query_id=query_id,
        )
        label, reasons = metric_safe_label(
            args=args,
            baseline_row=baseline,
            candidate_row=atom,
        )
        rows.append({
            'atom_delta_all': atom,
            'baseline': baseline,
            'bm25_atom_reference_all': query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=bm25_docs,
                gate_applied=True,
                gate_score_value=1.0,
                holdout=split == 'holdout',
                overlap_k=args.preserve_top_k,
                qrels=qrel,
                query_id=query_id,
            ),
            'dataset': dataset,
            'features': features,
            'label': label,
            'label_reasons': reasons,
            'm674': query_result_row(
                baseline_docs=baseline_docs,
                candidate_k=args.candidate_k,
                docs=m674_docs,
                gate_applied=True,
                gate_score_value=1.0,
                holdout=split == 'holdout',
                overlap_k=args.preserve_top_k,
                qrels=qrel,
                query_id=query_id,
            ),
            'query_id': query_id,
            'split': split,
        })
    return {
        'dataset': dataset,
        'rows': rows,
    }


def rows_to_surface(
    rows: list[dict[str, Any]],
    *,
    gate_model: Any,
    split_filter: str | None = None,
) -> dict[str, Any]:
    source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if split_filter is not None and row['split'] != split_filter:
            continue
        score = gate_score(gate_model, row['features'])
        apply_gate = score >= gate_model.threshold
        gated = (
            dict(row['atom_delta_all'])
            if apply_gate else dict(row['baseline'])
        )
        gated['gate_applied'] = apply_gate
        gated['gate_score'] = score
        oracle = (
            dict(row['atom_delta_all'])
            if row['label'] else dict(row['baseline'])
        )
        oracle['gate_applied'] = bool(row['label'])
        oracle['gate_score'] = float(row['label'])
        for source in (
            'baseline',
            'm674',
            'bm25_atom_reference_all',
            'atom_delta_all',
        ):
            source_rows[source].append(row[source])
        source_rows['atom_delta_metric_gate'].append(gated)
        source_rows['atom_delta_metric_oracle'].append(oracle)
    return summarize_source_rows(source_rows)


def aggregate_surfaces(
    dataset_rows: list[dict[str, Any]],
    *,
    gate_model: Any,
) -> dict[str, Any]:
    full_rows = []
    holdout_rows = []
    train_rows = []
    for dataset in dataset_rows:
        for row in dataset['rows']:
            copied = dict(row)
            full_rows.append(copied)
            if row['split'] == 'holdout':
                holdout_rows.append(copied)
            else:
                train_rows.append(copied)
    return {
        'full': rows_to_surface(full_rows, gate_model=gate_model),
        'holdout': rows_to_surface(holdout_rows, gate_model=gate_model),
        'train': rows_to_surface(train_rows, gate_model=gate_model),
    }


def gate_rows_from_counterfactuals(
    rows: list[dict[str, Any]],
    *,
    split: str,
) -> list[dict[str, Any]]:
    return [
        {
            'dataset': row['dataset'],
            'features': row['features'],
            'label': int(row['label']),
            'query_id': row['query_id'],
        }
        for row in rows
        if row['split'] == split
    ]


def label_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reason_counts: Counter[str] = Counter()
    for row in rows:
        for reason in row['label_reasons']:
            reason_counts[reason] += 1
    positives = sum(int(row['label']) for row in rows)
    return {
        'negative_rows': len(rows) - positives,
        'positive_rows': positives,
        'positive_share': positives / len(rows) if rows else 0.0,
        'reason_counts': dict(reason_counts),
        'row_count': len(rows),
    }


def write_counterfactual_rows(path: Path, rows: list[dict[str, Any]], gate_model: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            score = gate_score(gate_model, row['features'])
            payload = {
                'atom_delta': compact_counterfactual(row['atom_delta_all']),
                'baseline': compact_counterfactual(row['baseline']),
                'dataset': row['dataset'],
                'delta_vs_baseline': metric_delta(
                    row['baseline']['metrics'],
                    row['atom_delta_all']['metrics'],
                ),
                'gate_applied': score >= gate_model.threshold,
                'gate_score': score,
                'label': row['label'],
                'label_reasons': row['label_reasons'],
                'query_id': row['query_id'],
                'split': row['split'],
            }
            handle.write(json.dumps(payload, sort_keys=True) + '\n')


def compact_counterfactual(row: dict[str, Any]) -> dict[str, Any]:
    return {
        'metrics': row['metrics'],
        'query_id': row['query_id'],
        'top95_overlap': row.get('top95_overlap', 1.0),
    }


def interpretation(payload: dict[str, Any]) -> str:
    holdout_gate = payload['surfaces']['holdout']['sources'][
        'atom_delta_metric_gate'
    ]
    delta = holdout_gate['delta_vs_baseline']
    if holdout_gate['summary']['mean_top95_overlap'] < payload['config']['top95_floor']:
        return 'Reject M687: holdout top95 floor is not preserved.'
    if delta['candidate_upper_bound'] < -1.0e-9:
        return 'Reject M687: holdout CUB regresses.'
    if delta['recall_at_100'] <= 0.0 or delta['map_at_100'] <= 0.0:
        return 'Reject M687: holdout Recall/MAP are not both positive.'
    if delta['ndcg_at_10'] < payload['config']['ndcg_floor']:
        return 'Reject M687: holdout NDCG regression exceeds floor.'
    if delta['mrr_at_20'] < payload['config']['mrr_floor']:
        return 'Reject M687: holdout MRR regression exceeds floor.'
    return (
        'Keep M687 as a metric-aware positive atom admission signal. It still '
        'does not beat M674, but it improves the M686 gate by preserving '
        'Recall/MAP/CUB under the configured floors.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M687 Metric-Aware Atom Gate',
        '',
        (
            'M687 keeps the M686 atom model and best conservative delta shape '
            'fixed, then trains an admission gate from train-split native '
            'counterfactual metrics.'
        ),
        '',
        '## Config',
        '',
    ]
    for key, value in payload['config'].items():
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Label Stats',
        '',
        f"- Train positive rows: "
        f"`{payload['label_stats']['train']['positive_rows']}` / "
        f"`{payload['label_stats']['train']['row_count']}`",
        f"- Holdout positive rows: "
        f"`{payload['label_stats']['holdout']['positive_rows']}` / "
        f"`{payload['label_stats']['holdout']['row_count']}`",
        f"- Gate train AUC: `{payload['gate_train_stats']['auc']:.6f}`",
        f"- Gate holdout AUC: `{payload['gate_holdout_stats']['auc']:.6f}`",
        f"- Gate holdout precision: "
        f"`{payload['gate_holdout_stats']['precision']:.6f}`",
        f"- Gate holdout recall: "
        f"`{payload['gate_holdout_stats']['recall']:.6f}`",
        '',
        'Train rejection reasons:',
        '',
    ])
    for reason, count in sorted(
        payload['label_stats']['train']['reason_counts'].items(),
    ):
        lines.append(f'- `{reason}`: `{count}`')
    lines.append('')
    for surface_name in ('full', 'holdout', 'train'):
        surface = payload['surfaces'][surface_name]
        lines.extend([
            f'## {surface_name.title()} Native Surface',
            '',
            '| Source | Queries | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | '
            'CUB | Top95 | Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            metric_row('baseline', surface['baseline']),
        ])
        for source in (
            'm674',
            'bm25_atom_reference_all',
            'atom_delta_all',
            'atom_delta_metric_gate',
            'atom_delta_metric_oracle',
        ):
            row = surface['sources'].get(source)
            if row:
                lines.append(metric_row(source, row['summary']))
        lines.extend([
            '',
            f'## {surface_name.title()} Delta vs Baseline',
            '',
            '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Top95 | '
            'Apply rate |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for source in (
            'm674',
            'bm25_atom_reference_all',
            'atom_delta_all',
            'atom_delta_metric_gate',
            'atom_delta_metric_oracle',
        ):
            row = surface['sources'].get(source)
            if row:
                lines.append(delta_row(source, row))
        lines.append('')
    lines.extend(['## Decision', '', interpretation(payload)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets))
    events_by_dataset = grouped_teacher_events(
        args.teacher_events,
        datasets=datasets,
        splits={'train', 'holdout'},
    )
    oracle_rows = [
        row for row in iter_jsonl(args.m683_oracle_rows)
        if str(row['dataset']) in datasets
    ]
    with psycopg.connect(args.dsn) as conn:
        atom_rows, atom_collect_stats = collect_atom_rows(
            conn,
            args=args,
            events_by_dataset=events_by_dataset,
            oracle_rows=oracle_rows,
        )
        atom_model, atom_stats = train_atom_model(atom_rows)
        dataset_rows = [
            collect_dataset_counterfactuals(
                conn,
                args=args,
                atom_model=atom_model,
                dataset=dataset,
            )
            for dataset in parse_csv(args.datasets)
        ]
    flat_rows = [
        row
        for dataset in dataset_rows
        for row in dataset['rows']
    ]
    train_gate_rows = gate_rows_from_counterfactuals(flat_rows, split='train')
    holdout_gate_rows = gate_rows_from_counterfactuals(flat_rows, split='holdout')
    gate_model, gate_train_stats = train_gate(
        train_gate_rows,
        threshold=args.gate_threshold,
        threshold_mode=args.gate_threshold_mode,
    )
    gate_holdout_stats = gate_eval_stats(gate_model, holdout_gate_rows)
    surfaces = aggregate_surfaces(dataset_rows, gate_model=gate_model)
    output_json = args.output_json or args.output_root / 'm687_summary.json'
    output_md = args.output_md or args.output_root / 'm687_report.md'
    output_jsonl = (
        args.output_counterfactual_jsonl
        or args.output_root / 'm687_counterfactual_rows.jsonl'
    )
    payload = {
        'atom_collect_stats': atom_collect_stats,
        'atom_stats': atom_stats,
        'config': {
            'expansion_scale': args.expansion_scale,
            'mrr_floor': args.mrr_floor,
            'ndcg_floor': args.ndcg_floor,
            'selected_atom_count': args.selected_atom_count,
            'shared_boost': args.shared_boost,
            'top95_floor': args.top95_floor,
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'gate_holdout_stats': gate_holdout_stats,
        'gate_train_stats': gate_train_stats,
        'label_stats': {
            'full': label_stats(flat_rows),
            'holdout': label_stats([
                row for row in flat_rows if row['split'] == 'holdout'
            ]),
            'train': label_stats([
                row for row in flat_rows if row['split'] == 'train'
            ]),
        },
        'outputs': {
            'counterfactual_jsonl': str(output_jsonl),
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm687_metric_aware_atom_gate_v1',
        'surfaces': surfaces,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_counterfactual_rows(output_jsonl, flat_rows, gate_model)
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    gated = payload['surfaces']['holdout']['sources']['atom_delta_metric_gate']
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'holdout_delta': gated['delta_vs_baseline'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'query_count': payload['surfaces']['full']['baseline']['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
