#!/usr/bin/env python3
"""M1174 doc-level movement audit for tail_full as a teacher.

M1172/M1173 showed that raw M1137 tail_full routing is not safe enough as a
runtime route, even with oracle witness classes.  M1174 demotes tail_full into
a teacher/reference surface and extracts doc-level movement evidence: which
relevant docs tail promotes, which relevant docs it drops, and whether those
movements can become listwise or pairwise training targets with harm penalties.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_M1170_ROOT = Path('runs/m1170_selected_tail_surface_router_v1')
DEFAULT_OUTPUT_ROOT = Path('runs/m1174_tail_doc_teacher_movement_v1')
METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit tail_full doc-level teacher movements.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1166-root', type=Path, default=DEFAULT_M1166_ROOT)
    parser.add_argument('--m1170-root', type=Path, default=DEFAULT_M1170_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def zero_metrics() -> dict[str, float]:
    return {metric: 0.0 for metric in METRICS}


def add_metrics(left: dict[str, float], right: dict[str, float]) -> None:
    for metric in METRICS:
        left[metric] += float(right[metric])


def mean_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    if count <= 0:
        return zero_metrics()
    return {metric: value / count for metric, value in total.items()}


def metric_delta(
    base: dict[str, float],
    current: dict[str, float],
) -> dict[str, float]:
    return {
        metric: float(current[metric]) - float(base[metric])
        for metric in METRICS
    }


def docs_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def top_docs(rows: list[dict[str, Any]], n: int) -> list[str]:
    return docs_from_rows(rows[:n])


def rank_map(docs: list[str]) -> dict[str, int]:
    return {doc_id: rank for rank, doc_id in enumerate(docs, start=1)}


def is_relevant(doc_id: str, qrels: dict[str, float]) -> bool:
    return float(qrels.get(doc_id, 0.0)) > 0.0


def rel_count(docs: set[str], qrels: dict[str, float]) -> int:
    return sum(1 for doc_id in docs if is_relevant(doc_id, qrels))


def rel_sum(docs: set[str], qrels: dict[str, float]) -> float:
    return sum(float(qrels.get(doc_id, 0.0)) for doc_id in docs)


def selected_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    payload = load_json(args.m1166_root / 'direct_action_witness_teacher.json')
    rows = list(payload['rows'])
    requested = {
        item.strip()
        for item in args.datasets.split(',')
        if item.strip()
    }
    if requested:
        rows = [row for row in rows if str(row['dataset']) in requested]
    if args.limit_queries > 0:
        rows = rows[:args.limit_queries]
    return rows


def action_protect_k(action: str) -> int:
    if action == 'protect5':
        return 5
    if action == 'protect20':
        return 20
    raise ValueError(f'action does not have protect_k: {action}')


def metrics_for_docs(
    docs: list[str],
    qrels: dict[str, float],
    *,
    k: int,
) -> dict[str, float]:
    return metrics_for_query(docs, qrels, candidate_k=k)


def movement_stats(
    *,
    source_docs: list[str],
    target_docs: list[str],
    qrels: dict[str, float],
    prefix: str,
) -> dict[str, Any]:
    source_top100 = set(source_docs[:100])
    target_top100 = set(target_docs[:100])
    entrants = target_top100 - source_top100
    exits = source_top100 - target_top100
    source_ranks = rank_map(source_docs[:100])
    target_ranks = rank_map(target_docs[:100])
    common_relevant = [
        doc_id for doc_id in sorted(source_top100 & target_top100)
        if is_relevant(doc_id, qrels)
    ]
    rank_gains = []
    rank_losses = []
    for doc_id in common_relevant:
        delta = source_ranks[doc_id] - target_ranks[doc_id]
        if delta > 0:
            rank_gains.append(float(delta))
        elif delta < 0:
            rank_losses.append(float(-delta))
    nonrel_exits = {
        doc_id for doc_id in exits
        if not is_relevant(doc_id, qrels)
    }
    relevant_entrants = {
        doc_id for doc_id in entrants
        if is_relevant(doc_id, qrels)
    }
    pair_targets = len(relevant_entrants) * max(1, len(nonrel_exits))
    return {
        f'{prefix}_entrant_count': len(entrants),
        f'{prefix}_entrant_relevant_count': rel_count(entrants, qrels),
        f'{prefix}_entrant_relevant_sum': rel_sum(entrants, qrels),
        f'{prefix}_exit_count': len(exits),
        f'{prefix}_exit_relevant_count': rel_count(exits, qrels),
        f'{prefix}_exit_relevant_sum': rel_sum(exits, qrels),
        f'{prefix}_nonrelevant_exit_count': len(nonrel_exits),
        f'{prefix}_pair_target_count': pair_targets,
        f'{prefix}_rank_gain_relevant_count': len(rank_gains),
        f'{prefix}_rank_loss_relevant_count': len(rank_losses),
        f'{prefix}_rank_gain_relevant_mean': (
            sum(rank_gains) / len(rank_gains) if rank_gains else 0.0
        ),
        f'{prefix}_rank_loss_relevant_mean': (
            sum(rank_losses) / len(rank_losses) if rank_losses else 0.0
        ),
        f'{prefix}_top100_overlap': (
            len(source_top100 & target_top100) / 100.0
        ),
    }


def classify_teacher(row: dict[str, Any]) -> str:
    delta = row['tail_minus_direct_delta']
    has_relevant_entry = row['direct_to_tail_entrant_relevant_count'] > 0
    has_relevant_exit = row['direct_to_tail_exit_relevant_count'] > 0
    recall_safe = delta['recall_at_100'] >= -1.0e-12
    cub_safe = delta['candidate_upper_bound'] >= -1.0e-12
    rank_gain = (
        delta['map_at_100'] > 1.0e-12
        or delta['ndcg_at_10'] > 1.0e-12
        or delta['mrr_at_20'] > 1.0e-12
    )
    rank_harm = (
        delta['map_at_100'] < -1.0e-12
        or delta['ndcg_at_10'] < -1.0e-12
        or delta['mrr_at_20'] < -1.0e-12
    )
    if has_relevant_exit or not recall_safe or not cub_safe:
        return 'tail_harm'
    if has_relevant_entry and not rank_harm:
        return 'tail_clean_teacher'
    if rank_gain and not rank_harm:
        return 'tail_rank_teacher'
    if rank_harm:
        return 'tail_harm'
    return 'tail_neutral'


def evaluate_dataset(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    base_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    query_id_args = argparse.Namespace(
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
    )
    base_queries = load_query_map(query_id_args, base_args.query_atoms_jsonl)
    tail_queries = load_query_map(query_id_args, tail_args.query_atoms_jsonl)
    qrels_by_query = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    out = []
    for witness in rows:
        query_id = str(witness['query_id'])
        if query_id not in base_queries or query_id not in tail_queries:
            continue
        if query_id not in qrels_by_query:
            continue
        qrels = qrels_by_query[query_id]
        base_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=base_args,
                backend='table',
                doc_ord_map_table='',
                query=base_queries[query_id],
            ),
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            stream_feature_rows(
                conn,
                args=tail_args,
                backend='table',
                doc_ord_map_table='',
                query=tail_queries[query_id],
            ),
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        base_docs = docs_from_rows(base_ordered)
        tail_docs = docs_from_rows(tail_ordered)
        direct_docs = protected_tail_order(
            base_docs=base_docs,
            protect_top_k=action_protect_k(str(witness['action'])),
            tail_docs=tail_docs,
        )
        base_metrics = metrics_for_docs(base_docs, qrels, k=args.k)
        direct_metrics = metrics_for_docs(direct_docs, qrels, k=args.k)
        tail_metrics = metrics_for_docs(tail_docs, qrels, k=args.k)
        row = {
            'action': str(witness['action']),
            'dataset': dataset,
            'direct_delta': metric_delta(base_metrics, direct_metrics),
            'direct_metrics': direct_metrics,
            'm1166_class': str(witness['class']),
            'query_id': query_id,
            'schema': 'm1174_row_v1',
            'tail_delta': metric_delta(base_metrics, tail_metrics),
            'tail_metrics': tail_metrics,
            'tail_minus_direct_delta': metric_delta(
                direct_metrics,
                tail_metrics,
            ),
            **movement_stats(
                source_docs=base_docs,
                target_docs=tail_docs,
                qrels=qrels,
                prefix='base_to_tail',
            ),
            **movement_stats(
                source_docs=direct_docs,
                target_docs=tail_docs,
                qrels=qrels,
                prefix='direct_to_tail',
            ),
        }
        row['teacher_class'] = classify_teacher(row)
        out.append(row)
    return out


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    direct_total = zero_metrics()
    tail_total = zero_metrics()
    gap_total = zero_metrics()
    pair_targets = 0
    rank_gains = 0
    rank_losses = 0
    rel_entries = 0
    rel_exits = 0
    for row in rows:
        add_metrics(direct_total, row['direct_delta'])
        add_metrics(tail_total, row['tail_delta'])
        add_metrics(gap_total, row['tail_minus_direct_delta'])
        pair_targets += int(row['direct_to_tail_pair_target_count'])
        rank_gains += int(row['direct_to_tail_rank_gain_relevant_count'])
        rank_losses += int(row['direct_to_tail_rank_loss_relevant_count'])
        rel_entries += int(row['direct_to_tail_entrant_relevant_count'])
        rel_exits += int(row['direct_to_tail_exit_relevant_count'])
    return {
        'action_counts': dict(Counter(row['action'] for row in rows)),
        'count': len(rows),
        'direct_delta_mean': mean_metrics(direct_total, len(rows)),
        'direct_to_tail_pair_target_count': pair_targets,
        'direct_to_tail_relevant_rank_gain_count': rank_gains,
        'direct_to_tail_relevant_rank_loss_count': rank_losses,
        'direct_to_tail_relevant_entrant_count': rel_entries,
        'direct_to_tail_relevant_exit_count': rel_exits,
        'tail_delta_mean': mean_metrics(tail_total, len(rows)),
        'tail_minus_direct_mean': mean_metrics(gap_total, len(rows)),
        'teacher_class_counts': dict(
            Counter(row['teacher_class'] for row in rows),
        ),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_m1166_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_teacher[str(row['teacher_class'])].append(row)
        by_dataset[str(row['dataset'])].append(row)
        by_m1166_class[str(row['m1166_class'])].append(row)
    return {
        'by_dataset': {
            label: summarize_group(group)
            for label, group in sorted(by_dataset.items())
        },
        'by_m1166_class': {
            label: summarize_group(group)
            for label, group in sorted(by_m1166_class.items())
        },
        'by_teacher_class': {
            label: summarize_group(group)
            for label, group in sorted(by_teacher.items())
        },
        'overall': summarize_group(rows),
        'query_count': len(rows),
        'teacher_class_counts': dict(
            Counter(row['teacher_class'] for row in rows),
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = selected_rows(args)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row['dataset'])].append(row)
    doc_tables = fetch_doc_tables(args)
    replay_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_rows in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            replay_rows.extend(evaluate_dataset(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                rows=dataset_rows,
            ))
    most_useful = sorted(
        replay_rows,
        key=lambda row: (
            row['tail_minus_direct_delta']['map_at_100']
            + row['tail_minus_direct_delta']['ndcg_at_10']
            + row['tail_minus_direct_delta']['mrr_at_20'],
            row['tail_minus_direct_delta']['recall_at_100'],
        ),
        reverse=True,
    )[:25]
    most_harmful = sorted(
        replay_rows,
        key=lambda row: (
            row['tail_minus_direct_delta']['ndcg_at_10'],
            row['tail_minus_direct_delta']['map_at_100'],
            row['tail_minus_direct_delta']['recall_at_100'],
        ),
    )[:25]
    return {
        'most_harmful_rows': most_harmful,
        'most_useful_rows': most_useful,
        'rows': replay_rows,
        'schema': 'm1174_tail_doc_teacher_movement_v1',
        'summary': summarize(replay_rows),
    }


def metric_row(metrics: dict[str, float]) -> str:
    return (
        f'{metrics["candidate_upper_bound"]:+.6f} | '
        f'{metrics["recall_at_100"]:+.6f} | '
        f'{metrics["map_at_100"]:+.6f} | '
        f'{metrics["ndcg_at_10"]:+.6f} | '
        f'{metrics["mrr_at_20"]:+.6f}'
    )


def write_group_table(
    lines: list[str],
    *,
    title: str,
    groups: dict[str, dict[str, Any]],
) -> None:
    lines.extend([
        '',
        f'## {title}',
        '',
        '| Group | Count | Teacher classes | Rel entrants | Rel exits | '
        'Rel rank gains | Rel rank losses | Pair targets | Tail-Direct dCUB | '
        'dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: | ---: |',
    ])
    for label, row in groups.items():
        lines.append(
            f'| `{label}` | {row["count"]} | '
            f'`{row["teacher_class_counts"]}` | '
            f'{row["direct_to_tail_relevant_entrant_count"]} | '
            f'{row["direct_to_tail_relevant_exit_count"]} | '
            f'{row["direct_to_tail_relevant_rank_gain_count"]} | '
            f'{row["direct_to_tail_relevant_rank_loss_count"]} | '
            f'{row["direct_to_tail_pair_target_count"]} | '
            f'{metric_row(row["tail_minus_direct_mean"])} |'
        )


def write_rows_table(
    lines: list[str],
    *,
    title: str,
    rows: list[dict[str, Any]],
) -> None:
    lines.extend([
        '',
        f'## {title}',
        '',
        '| Dataset | Query | M1166 class | Teacher class | Rel entrants | '
        'Rel exits | Pair targets | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for row in rows[:12]:
        delta = row['tail_minus_direct_delta']
        lines.append(
            f'| `{row["dataset"]}` | `{row["query_id"]}` | '
            f'`{row["m1166_class"]}` | `{row["teacher_class"]}` | '
            f'{row["direct_to_tail_entrant_relevant_count"]} | '
            f'{row["direct_to_tail_exit_relevant_count"]} | '
            f'{row["direct_to_tail_pair_target_count"]} | '
            f'{delta["recall_at_100"]:+.6f} | '
            f'{delta["map_at_100"]:+.6f} | '
            f'{delta["ndcg_at_10"]:+.6f} | '
            f'{delta["mrr_at_20"]:+.6f} |'
        )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    overall = summary['overall']
    lines = [
        '# M1174 Tail Doc-Teacher Movement Audit',
        '',
        'M1174 treats full M1137 tail as a teacher/reference surface, not as a',
        'runtime route.  It extracts doc-level movements against the protected',
        'direct action to decide whether tail can supervise a future listwise or',
        'pairwise objective.',
        '',
        f'- query_count: `{summary["query_count"]}`',
        f'- teacher_class_counts: `{summary["teacher_class_counts"]}`',
        f'- direct_to_tail_pair_target_count: '
        f'`{overall["direct_to_tail_pair_target_count"]}`',
        f'- direct_to_tail_relevant_rank_gain_count: '
        f'`{overall["direct_to_tail_relevant_rank_gain_count"]}`',
        f'- direct_to_tail_relevant_rank_loss_count: '
        f'`{overall["direct_to_tail_relevant_rank_loss_count"]}`',
        f'- direct_to_tail_relevant_entrant_count: '
        f'`{overall["direct_to_tail_relevant_entrant_count"]}`',
        f'- direct_to_tail_relevant_exit_count: '
        f'`{overall["direct_to_tail_relevant_exit_count"]}`',
        '',
        '## Overall',
        '',
        '| View | dCUB | dRecall | dMAP | dNDCG | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        f'| direct_protect | {metric_row(overall["direct_delta_mean"])} |',
        f'| tail_full | {metric_row(overall["tail_delta_mean"])} |',
        (
            '| tail_minus_direct | '
            f'{metric_row(overall["tail_minus_direct_mean"])} |'
        ),
    ]
    write_group_table(
        lines,
        title='By Teacher Class',
        groups=summary['by_teacher_class'],
    )
    write_group_table(
        lines,
        title='By Dataset',
        groups=summary['by_dataset'],
    )
    write_group_table(
        lines,
        title='By M1166 Witness Class',
        groups=summary['by_m1166_class'],
    )
    write_rows_table(
        lines,
        title='Most Useful Tail Teacher Rows',
        rows=payload['most_useful_rows'],
    )
    write_rows_table(
        lines,
        title='Most Harmful Tail Teacher Rows',
        rows=payload['most_harmful_rows'],
    )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `tail_clean_teacher` rows are valid positive movement targets: tail',
        '  brings relevant docs into top100 without dropping relevant docs from',
        '  the protected direct route.',
        '- `tail_rank_teacher` rows are ranking-only positives and should not be',
        '  mixed with Recall@100 boundary training.',
        '- `tail_harm` rows define explicit negative/harm penalties, especially',
        '  where tail drops relevant docs or hurts top-rank metrics.',
        '- If clean/rank teacher counts and pair targets are substantial, the',
        '  next branch should train from this typed teacher instead of routing',
        '  raw tail_full at inference time.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'tail_doc_teacher_movement.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'query_count': payload['summary']['query_count'],
        'overall': payload['summary']['overall'],
        'teacher_class_counts': payload['summary']['teacher_class_counts'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
