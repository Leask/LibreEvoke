#!/usr/bin/env python3
"""Build the M734 teacher/interface audit surface.

M734A is a read-only native replay.  It does not train a compiler.  It
evaluates whether a retrieval-conditioned unified-posting delta has a
deployable teacher surface: for every canary query, policy, and tiny scale, it
mutates the query atoms, runs the native DB scorer, and records retrieval plus
dense-equivalence deltas.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m733d_accepted_delta_failure as m733d
import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m733b_source_risk_calibrated_delta_canary as m733b
import train_m733c_atom_head_risk_selection_canary as m733c


DEFAULT_OUTPUT_ROOT = Path('runs/m734a_teacher_interface_audit_v1')
DEFAULT_ROOT_REPORT = Path('docs/research-reports/m0700-m0799/ii42-m734a-teacher-interface-audit-report.md')
DEFAULT_ROOT_JSON = Path('ii42-m734a-teacher-interface-audit.json')
DEFAULT_ROOT_ROWS = Path('ii42-m734a-teacher-interface-rows.jsonl')
POLICIES = ('source_atoms', 'head_risk_atoms')
DEFAULT_DELTA_SCALES = '0.005,0.01'
TOLERANCE = 1.0e-12

Selector = Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M734A native teacher/interface audit rows.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=m733a.DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=m733a.CANARY_DATASETS)
    parser.add_argument('--dense-root', type=Path, default=m733a.DEFAULT_DENSE_ROOT)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=m733a.DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--output-rows', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_REPORT)
    parser.add_argument('--root-rows', type=Path, default=DEFAULT_ROOT_ROWS)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--split-buckets', type=int, default=5)
    parser.add_argument('--holdout-bucket', type=int, default=0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=512)
    parser.add_argument('--selected-atom-count', type=int, default=8)
    parser.add_argument('--shared-boost', type=float, default=1.15)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--policies', default=','.join(POLICIES))
    parser.add_argument('--delta-scales', default=DEFAULT_DELTA_SCALES)
    return parser.parse_args()


def parse_floats(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one delta scale')
    return parsed


def policy_selector(policy: str) -> tuple[Selector, int]:
    if policy == 'source_atoms':
        return m733a.select_source_aware_atoms, 8
    if policy == 'head_risk_atoms':
        return m733c.select_head_risk_atoms, 4
    raise ValueError(f'unknown M734 policy: {policy}')


def copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def split_name(args: argparse.Namespace, dataset: str, query_id: str) -> str:
    return m733a.split_for_query(args, dataset=dataset, query_id=query_id)


def metric_summary_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in m733a.METRIC_KEYS
    }


def dense_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    keys = (
        'dense_overlap_at_10',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    )
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in keys
    }


def label_row(
    metric_delta: dict[str, float],
    overlap_delta: dict[str, float],
) -> dict[str, Any]:
    dense_safe = (
        overlap_delta['dense_overlap_at_100'] >= -TOLERANCE
        and overlap_delta['dense_overlap_at_256'] >= -1.0e-6
    )
    retrieval_safe = all(
        metric_delta[key] >= -1.0e-6
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    cub_safe = metric_delta['candidate_upper_bound'] >= -TOLERANCE
    retrieval_gain = any(
        metric_delta[key] > 1.0e-12
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    hard_safe = dense_safe and retrieval_safe and cub_safe
    return {
        'cub_safe': cub_safe,
        'dense_safe': dense_safe,
        'hard_safe': hard_safe,
        'productive_safe': hard_safe and retrieval_gain,
        'retrieval_gain': retrieval_gain,
        'retrieval_safe': retrieval_safe,
        'o100_loss': overlap_delta['dense_overlap_at_100'] < -TOLERANCE,
        'o256_loss': overlap_delta['dense_overlap_at_256'] < -1.0e-6,
    }


def enriched_features(
    *,
    feature_rows: list[dict[str, Any]],
    query: Any,
    selected: list[dict[str, Any]],
    source_stats: dict[str, Any],
) -> dict[str, float]:
    features = dict(m733a.gate_features(
        feature_rows=feature_rows,
        query=query,
        selected=selected,
        source_stats=source_stats,
    ))
    atom_summary = m733d.atom_summary(selected)
    atom_count = max(1.0, float(atom_summary['atom_count']))
    boundary_share = float(atom_summary['boundary_count']) / atom_count
    unsupported_share = (
        float(atom_summary['unsupported_new_count']) / atom_count
    )
    min_visible = min(
        float(atom_summary['p1_visible_mean']),
        float(atom_summary['bm25_visible_mean']),
    )
    risk_score = m733b.source_risk_score(features)
    features.update({
        'm734_atom_count': float(atom_summary['atom_count']),
        'm734_atom_count_log': math.log1p(float(atom_summary['atom_count'])),
        'm734_bm25_visible_mean': float(atom_summary['bm25_visible_mean']),
        'm734_boundary_count': float(atom_summary['boundary_count']),
        'm734_boundary_share': boundary_share,
        'm734_head_risk_max': float(atom_summary['head_risk_max']),
        'm734_head_risk_mean': float(atom_summary['head_risk_mean']),
        'm734_in_query_share': float(atom_summary['in_query_share']),
        'm734_min_visible_mean': min_visible,
        'm734_negative_share_mean': float(
            atom_summary['negative_share_mean'],
        ),
        'm734_opposite_share_mean': float(
            atom_summary['opposite_share_mean'],
        ),
        'm734_p1_bm25_visible_gap': (
            float(atom_summary['p1_visible_mean'])
            - float(atom_summary['bm25_visible_mean'])
        ),
        'm734_p1_visible_mean': float(atom_summary['p1_visible_mean']),
        'm734_risk_boundary_product': risk_score * boundary_share,
        'm734_risk_low_visible_product': risk_score * (1.0 - min_visible),
        'm734_risk_score': risk_score,
        'm734_same_minus_opposite': float(
            atom_summary['same_minus_opposite'],
        ),
        'm734_same_minus_opposite_per_atom': (
            float(atom_summary['same_minus_opposite']) / atom_count
        ),
        'm734_unsupported_new_count': float(
            atom_summary['unsupported_new_count'],
        ),
        'm734_unsupported_share': unsupported_share,
    })
    return {key: float(value) for key, value in features.items()}


def evaluate_query_surface(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    dense_docs: list[str],
    doc_ord_map_table: str,
    eval_args: argparse.Namespace,
    feature_rows: list[dict[str, Any]],
    policy: str,
    qrels: dict[str, float],
    query: Any,
    query_id: str,
    scale: float,
    selected: list[dict[str, Any]],
    source_stats: dict[str, Any],
) -> dict[str, Any]:
    baseline_docs = [str(row['doc_id']) for row in m733a.baseline_order(
        feature_rows,
    )]
    baseline_metrics = m733a.metrics_for_query(
        baseline_docs,
        qrels,
        candidate_k=args.candidate_k,
    )
    baseline_dense = m733a.dense_overlap_metrics(dense_docs, baseline_docs)
    generated = m733a.generated_query_from_atoms(
        args=copy_args(args, expansion_scale=scale),
        query=query,
        selected=selected,
    )
    generated_rows = m733a.query_native_hybrid_feature_rows(
        conn,
        args=eval_args,
        doc_ord_map_table=doc_ord_map_table,
        query=generated,
    )
    candidate_docs = [
        str(row['doc_id']) for row in m733a.baseline_order(generated_rows)
    ]
    candidate_metrics = m733a.metrics_for_query(
        candidate_docs,
        qrels,
        candidate_k=args.candidate_k,
    )
    candidate_dense = m733a.dense_overlap_metrics(dense_docs, candidate_docs)
    metric_delta = metric_summary_delta(baseline_metrics, candidate_metrics)
    overlap_delta = dense_delta(baseline_dense, candidate_dense)
    labels = label_row(metric_delta, overlap_delta)
    failure_class = m733a.classify_delta(
        baseline_dense=baseline_dense,
        baseline_metrics=baseline_metrics,
        candidate_dense=candidate_dense,
        candidate_metrics=candidate_metrics,
        gate_applied=True,
        selected=selected,
    )
    return {
        'baseline_dense': baseline_dense,
        'baseline_metrics': baseline_metrics,
        'candidate_dense': candidate_dense,
        'candidate_metrics': candidate_metrics,
        'dataset': dataset,
        'dense_delta': overlap_delta,
        'failure_class': failure_class,
        'features': enriched_features(
            feature_rows=feature_rows,
            query=query,
            selected=selected,
            source_stats=source_stats,
        ),
        'holdout': split_name(args, dataset, query_id) == 'holdout',
        'labels': labels,
        'metric_delta': metric_delta,
        'policy': policy,
        'query_id': query_id,
        'scale': scale,
        'selected_atom_count': len(selected),
        'selected_atom_ids': [
            int(row['atom_id']) for row in selected
        ],
        'split': split_name(args, dataset, query_id),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'query_rows': 0}
    summary: dict[str, Any] = {
        'failure_classes': dict(sorted(Counter(
            row['failure_class'] for row in rows
        ).items())),
        'hard_safe_rows': sum(int(row['labels']['hard_safe']) for row in rows),
        'holdout_rows': sum(int(row['holdout']) for row in rows),
        'productive_safe_rows': sum(
            int(row['labels']['productive_safe']) for row in rows
        ),
        'query_rows': len(rows),
    }
    for key in m733a.METRIC_KEYS:
        summary[f'd_{key}'] = m733a.mean([
            float(row['metric_delta'][key]) for row in rows
        ])
    for key in (
        'dense_overlap_at_10',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    ):
        summary[f'd_{key}'] = m733a.mean([
            float(row['dense_delta'][key]) for row in rows
        ])
    summary['hard_safe_rate'] = (
        summary['hard_safe_rows'] / len(rows) if rows else 0.0
    )
    summary['productive_safe_rate'] = (
        summary['productive_safe_rows'] / len(rows) if rows else 0.0
    )
    return summary


def grouped_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in rows:
        surface = f"{row['policy']}_s{float(row['scale']):g}"
        grouped[surface]['full'].append(row)
        if row['holdout']:
            grouped[surface]['holdout'].append(row)
    return {
        surface: {
            split: summarize_rows(split_rows)
            for split, split_rows in by_split.items()
        }
        for surface, by_split in sorted(grouped.items())
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M734A Teacher/Interface Audit',
        '',
        'M734A replays source-aware and head-risk atom interfaces through the',
        'native unified-posting scorer at tiny fixed scales.  It creates the',
        'teacher surface used by M734B; it does not train a compiler.',
        '',
        '## Outputs',
        '',
        f"- Rows: `{payload['outputs']['rows']}`",
        f"- JSON: `{payload['outputs']['json']}`",
        '',
        '## Surface Summary',
        '',
        '| Surface | Split | Rows | Hard Safe | Productive Safe | dRecall | '
        'dMAP | dNDCG | dMRR | dCUB | dO@100 | dO@256 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for surface, by_split in payload['surfaces'].items():
        for split in ('full', 'holdout'):
            row = by_split.get(split)
            if not row:
                continue
            lines.append(
                f"| `{surface}` | `{split}` | "
                f"{row['query_rows']} | "
                f"{row['hard_safe_rate']:.6f} | "
                f"{row['productive_safe_rate']:.6f} | "
                f"{row['d_recall_at_100']:+.6f} | "
                f"{row['d_map_at_100']:+.6f} | "
                f"{row['d_ndcg_at_10']:+.6f} | "
                f"{row['d_mrr_at_20']:+.6f} | "
                f"{row['d_candidate_upper_bound']:+.6f} | "
                f"{row['d_dense_overlap_at_100']:+.6f} | "
                f"{row['d_dense_overlap_at_256']:+.6f} |"
            )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    holdout_rows = [
        row['holdout']
        for row in payload['surfaces'].values()
        if row.get('holdout')
    ]
    if not holdout_rows:
        return 'No holdout surface was produced; M734B cannot train.'
    best = max(row['hard_safe_rate'] for row in holdout_rows)
    if best <= 0.0:
        return (
            'No hard-safe holdout deltas were observed.  Redesign the teacher '
            'interface before selector training.'
        )
    return (
        'M734A produced a native delta teacher surface.  Proceed to M734B '
        'only to test whether hard-safe deltas are separable; do not treat '
        'mean retrieval deltas as a promotion signal.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = m733a.parse_csv(args.datasets)
    policies = m733a.parse_csv(args.policies)
    scales = parse_floats(args.delta_scales)
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            m733a.ensure_eval_compat_args(args)
            eval_args = m733a.build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            queries = m733a.query_map_for_dataset(args, dataset)
            qrels = m733a.load_qrels(
                conn,
                schema=eval_args.base_schema,
                dataset=dataset,
            )
            query_ids = m733a.query_ids_for_dataset(
                limit_queries=args.limit_queries,
                qrels=qrels,
                queries=queries,
            )
            dense_rankings = m733a.load_dense_rankings(
                args.dense_root / dataset / 'dense_rankings.jsonl',
            )
            eval_args, doc_ord_map_table, contexts = m733a.load_query_contexts(
                conn,
                args=args,
                dataset=dataset,
                query_ids=query_ids,
                queries=queries,
            )
            for query_id in query_ids:
                boundary, feature_rows, query, doc_atoms = contexts[query_id]
                dense_docs = dense_rankings.get(query_id, [])
                for policy in policies:
                    selector, selected_count = policy_selector(policy)
                    policy_args = copy_args(
                        args,
                        selected_atom_count=selected_count,
                    )
                    selected, source_stats = selector(
                        args=policy_args,
                        boundary=boundary,
                        doc_atoms=doc_atoms,
                        feature_rows=feature_rows,
                        query=query,
                    )
                    for scale in scales:
                        rows.append(evaluate_query_surface(
                            conn,
                            args=policy_args,
                            dataset=dataset,
                            dense_docs=dense_docs,
                            doc_ord_map_table=doc_ord_map_table,
                            eval_args=eval_args,
                            feature_rows=feature_rows,
                            policy=policy,
                            qrels=qrels[query_id],
                            query=query,
                            query_id=query_id,
                            scale=scale,
                            selected=selected,
                            source_stats=source_stats,
                        ))
    output_json = args.output_json or args.output_root / 'm734a_summary.json'
    output_md = args.output_md or args.output_root / 'm734a_report.md'
    output_rows = args.output_rows or args.output_root / 'm734a_rows.jsonl'
    payload = {
        'config': {
            'datasets': datasets,
            'delta_scales': scales,
            'policies': policies,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'root_json': str(args.root_json),
            'root_markdown': str(args.root_md),
            'root_rows': str(args.root_rows),
            'rows': str(output_rows),
        },
        'schema': 'm734a_teacher_interface_audit_v1',
        'surfaces': grouped_summary(rows),
    }
    payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, rows)
    write_jsonl(args.root_rows, rows)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.root_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    render_markdown(args.root_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
