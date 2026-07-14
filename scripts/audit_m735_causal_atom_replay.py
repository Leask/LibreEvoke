#!/usr/bin/env python3
"""Build M735A atom-level causal native replay rows.

M735A changes the supervision unit from a whole query delta to a single atom.
For each sampled canary query, it replays tiny one-atom query-local posting
deltas through the native scorer and records retrieval/dense boundary effects.
It is a teacher/interface audit only; no compiler is trained here.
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

import audit_m734_teacher_interface as m734
import train_m733a_source_aware_fixed_delta_canary as m733a
import train_m733c_atom_head_risk_selection_canary as m733c


DEFAULT_OUTPUT_ROOT = Path('runs/m735a_causal_atom_replay_v1')
DEFAULT_ROOT_JSON = Path('ii42-m735a-causal-atom-replay.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m735a-causal-atom-replay-report.md')
DEFAULT_ROOT_ROWS = Path('ii42-m735a-causal-atom-replay-rows.jsonl')
DEFAULT_DELTA_SCALES = '0.005'
DEFAULT_LIMIT_QUERIES = 20
POLICIES = ('source_atoms', 'head_risk_atoms')

Selector = Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M735A atom-level causal native replay rows.',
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
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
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
    parser.add_argument('--limit-queries', type=int, default=DEFAULT_LIMIT_QUERIES)
    parser.add_argument('--policies', default=','.join(POLICIES))
    parser.add_argument('--delta-scales', default=DEFAULT_DELTA_SCALES)
    return parser.parse_args()


def parse_floats(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(',') if item.strip()]
    if not parsed:
        raise ValueError('expected at least one scale')
    return parsed


def policy_selector(policy: str) -> tuple[Selector, int]:
    if policy == 'source_atoms':
        return m733a.select_source_aware_atoms, 8
    if policy == 'head_risk_atoms':
        return m733c.select_head_risk_atoms, 4
    raise ValueError(f'unknown M735 policy: {policy}')


def copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def doc_set_delta(
    baseline_docs: list[str],
    candidate_docs: list[str],
    *,
    k: int,
) -> dict[str, list[str]]:
    baseline = set(baseline_docs[:k])
    candidate = set(candidate_docs[:k])
    return {
        f'top{k}_pulled_in': sorted(candidate - baseline),
        f'top{k}_pushed_out': sorted(baseline - candidate),
    }


def dense_overlap_doc_delta(
    baseline_docs: list[str],
    candidate_docs: list[str],
    dense_docs: list[str],
    *,
    k: int,
) -> dict[str, list[str]]:
    dense = set(dense_docs[:k])
    baseline = set(baseline_docs[:k]) & dense
    candidate = set(candidate_docs[:k]) & dense
    return {
        f'dense_top{k}_overlap_gained': sorted(candidate - baseline),
        f'dense_top{k}_overlap_lost': sorted(baseline - candidate),
    }


def metric_delta(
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
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in (
            'dense_overlap_at_10',
            'dense_overlap_at_50',
            'dense_overlap_at_100',
            'dense_overlap_at_256',
        )
    }


def label_row(
    metric_deltas: dict[str, float],
    dense_deltas: dict[str, float],
) -> dict[str, Any]:
    dense_safe = (
        dense_deltas['dense_overlap_at_100'] >= -1.0e-12
        and dense_deltas['dense_overlap_at_256'] >= -1.0e-6
    )
    cub_safe = metric_deltas['candidate_upper_bound'] >= -1.0e-12
    retrieval_safe = all(
        metric_deltas[key] >= -1.0e-6
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    retrieval_gain = any(
        metric_deltas[key] > 1.0e-12
        for key in ('map_at_100', 'mrr_at_20', 'ndcg_at_10', 'recall_at_100')
    )
    safe_atom = dense_safe and cub_safe
    productive_atom = safe_atom and retrieval_safe and retrieval_gain
    danger_atom = (
        dense_deltas['dense_overlap_at_100'] < -1.0e-12
        or dense_deltas['dense_overlap_at_256'] < -1.0e-6
        or metric_deltas['candidate_upper_bound'] < -1.0e-12
    )
    return {
        'cub_safe': cub_safe,
        'danger_atom': danger_atom,
        'dense_safe': dense_safe,
        'productive_atom': productive_atom,
        'retrieval_gain': retrieval_gain,
        'retrieval_safe': retrieval_safe,
        'safe_atom': safe_atom,
    }


def atom_features(
    *,
    atom_row: dict[str, Any],
    feature_rows: list[dict[str, Any]],
    policy: str,
    query: Any,
    scale: float,
    source_stats: dict[str, Any],
) -> dict[str, float]:
    selected = [atom_row]
    features = dict(m734.enriched_features(
        feature_rows=feature_rows,
        query=query,
        selected=selected,
        source_stats=source_stats,
    ))
    raw = atom_row.get('features', {})
    for name, value in raw.items():
        if isinstance(value, int | float):
            features[f'atom_{name}'] = float(value)
    p1_visible = float(raw.get('p1_visible_share', 0.0))
    bm25_visible = float(raw.get('bm25_visible_share', 0.0))
    visible = max(p1_visible, bm25_visible, 1.0e-6)
    features.update({
        'atom_id_mod_17': float(int(atom_row['atom_id']) % 17),
        'atom_id_mod_31': float(int(atom_row['atom_id']) % 31),
        'delta_scale': float(scale),
        'fanout_proxy': visible,
        'idf_proxy': -math.log(visible),
        'policy_head_risk': float(policy == 'head_risk_atoms'),
        'policy_source': float(policy == 'source_atoms'),
    })
    return {name: float(value) for name, value in features.items()}


def replay_atom(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    atom_row: dict[str, Any],
    baseline_dense: dict[str, float],
    baseline_docs: list[str],
    baseline_metrics: dict[str, float],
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
    source_stats: dict[str, Any],
) -> dict[str, Any]:
    generated = m733a.generated_query_from_atoms(
        args=copy_args(args, expansion_scale=scale),
        query=query,
        selected=[atom_row],
    )
    candidate_rows = m733a.query_native_hybrid_feature_rows(
        conn,
        args=eval_args,
        doc_ord_map_table=doc_ord_map_table,
        query=generated,
    )
    candidate_docs = [
        str(row['doc_id']) for row in m733a.baseline_order(candidate_rows)
    ]
    candidate_metrics = m733a.metrics_for_query(
        candidate_docs,
        qrels,
        candidate_k=args.candidate_k,
    )
    candidate_dense = m733a.dense_overlap_metrics(dense_docs, candidate_docs)
    metric_deltas = metric_delta(baseline_metrics, candidate_metrics)
    dense_deltas = dense_delta(baseline_dense, candidate_dense)
    labels = label_row(metric_deltas, dense_deltas)
    row = {
        'atom_id': int(atom_row['atom_id']),
        'baseline_dense': baseline_dense,
        'baseline_metrics': baseline_metrics,
        'candidate_dense': candidate_dense,
        'candidate_metrics': candidate_metrics,
        'dataset': dataset,
        'dense_delta': dense_deltas,
        'features': atom_features(
            atom_row=atom_row,
            feature_rows=feature_rows,
            policy=policy,
            query=query,
            scale=scale,
            source_stats=source_stats,
        ),
        'holdout': (
            m733a.split_for_query(args, dataset=dataset, query_id=query_id)
            == 'holdout'
        ),
        'labels': labels,
        'metric_delta': metric_deltas,
        'policy': policy,
        'query_id': query_id,
        'scale': scale,
        'split': m733a.split_for_query(
            args,
            dataset=dataset,
            query_id=query_id,
        ),
    }
    for k in (100, 256):
        row.update(doc_set_delta(baseline_docs, candidate_docs, k=k))
        row.update(dense_overlap_doc_delta(
            baseline_docs,
            candidate_docs,
            dense_docs,
            k=k,
        ))
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'rows': 0}
    summary: dict[str, Any] = {
        'danger_atoms': sum(int(row['labels']['danger_atom']) for row in rows),
        'holdout_rows': sum(int(row['holdout']) for row in rows),
        'productive_atoms': sum(
            int(row['labels']['productive_atom']) for row in rows
        ),
        'rows': len(rows),
        'safe_atoms': sum(int(row['labels']['safe_atom']) for row in rows),
    }
    for key in m733a.METRIC_KEYS:
        summary[f'd_{key}'] = m733a.mean([
            float(row['metric_delta'][key]) for row in rows
        ])
    for key in (
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    ):
        summary[f'd_{key}'] = m733a.mean([
            float(row['dense_delta'][key]) for row in rows
        ])
    summary['danger_rate'] = summary['danger_atoms'] / len(rows)
    summary['productive_rate'] = summary['productive_atoms'] / len(rows)
    summary['safe_rate'] = summary['safe_atoms'] / len(rows)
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
        '# M735A Causal Atom Replay',
        '',
        'M735A replays single-atom query-local posting deltas through the',
        'native scorer.  The purpose is to test atom-level causal signal before',
        'training any deeper compiler.',
        '',
        '## Outputs',
        '',
        f"- Rows: `{payload['outputs']['rows']}`",
        f"- JSON: `{payload['outputs']['json']}`",
        '',
        '## Surface Summary',
        '',
        '| Surface | Split | Rows | Safe | Productive | Danger | dRecall | '
        'dMAP | dNDCG | dMRR | dCUB | dO@100 | dO@256 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: | ---: |',
    ]
    for surface, by_split in payload['surfaces'].items():
        for split in ('full', 'holdout'):
            row = by_split.get(split)
            if not row:
                continue
            lines.append(
                f"| `{surface}` | `{split}` | {row['rows']} | "
                f"{row['safe_rate']:.6f} | "
                f"{row['productive_rate']:.6f} | "
                f"{row['danger_rate']:.6f} | "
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
    productive = sum(
        split.get('productive_atoms', 0)
        for surface in payload['surfaces'].values()
        for split in surface.values()
    )
    if productive <= 0:
        return (
            'No productive atom rows were observed.  Stop before M735B or '
            'redesign the atom proposal interface.'
        )
    return (
        'M735A produced atom-level causal rows.  Proceed to M735B to test '
        'safe/productive/danger separability; do not infer deployability from '
        'mean deltas.'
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
                baseline_docs = [
                    str(row['doc_id'])
                    for row in m733a.baseline_order(feature_rows)
                ]
                baseline_metrics = m733a.metrics_for_query(
                    baseline_docs,
                    qrels[query_id],
                    candidate_k=args.candidate_k,
                )
                baseline_dense = m733a.dense_overlap_metrics(
                    dense_docs,
                    baseline_docs,
                )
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
                    seen_atoms = set()
                    for atom_row in selected:
                        atom_id = int(atom_row['atom_id'])
                        if atom_id in seen_atoms:
                            continue
                        seen_atoms.add(atom_id)
                        for scale in scales:
                            rows.append(replay_atom(
                                conn,
                                args=policy_args,
                                atom_row=atom_row,
                                baseline_dense=baseline_dense,
                                baseline_docs=baseline_docs,
                                baseline_metrics=baseline_metrics,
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
                                source_stats=source_stats,
                            ))
    output_json = args.output_json or args.output_root / 'm735a_summary.json'
    output_md = args.output_md or args.output_root / 'm735a_report.md'
    output_rows = args.output_rows or args.output_root / 'm735a_rows.jsonl'
    payload = {
        'config': {
            'datasets': datasets,
            'delta_scales': scales,
            'limit_queries': args.limit_queries,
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
        'schema': 'm735a_causal_atom_replay_v1',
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
