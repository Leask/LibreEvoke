#!/usr/bin/env python3
"""Audit expanded atom visibility on M653 dense-boundary targets.

M697 found that source-specific atom quota expansion recovers most M691
oracle target atoms, but M691 is qrels-derived. M698-D brings the mechanism
back to the first-stage dense-equivalence objective by using M653 dense
boundary rows only:

* positive document: dense top100 document missing from P1 top100;
* negative document: false P1 top100 document not in dense top100;
* target atoms: top atoms from the positive dense-boundary document;
* no qrels, no BM25/reranker objective, no document geometry changes.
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

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m695_corpus_positive_source import corpus_source_pools
from audit_m695_corpus_positive_source import quota_atoms
from build_m675_retrieval_posting_teacher import load_doc_atoms
from build_m653_dense_boundary_training_rows import iter_jsonl
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m685_boundary_proposal_delta_compiler import row_rank
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_ROWS = (
    Path('runs/m653_dense_boundary_training_rows_canary_v1')
    / 'm653_dense_boundary_training_rows.jsonl'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m698_dense_boundary_atom_visibility_v1')

QUOTA_MODES: dict[str, dict[str, int]] = {
    'support_atoms48': {
        'current_tail': 48,
        'corpus_support_tail': 48,
    },
    'support_atoms96': {
        'current_tail': 48,
        'corpus_support_tail': 96,
    },
    'support_atoms192': {
        'current_tail': 48,
        'corpus_support_tail': 192,
    },
    'support_atoms384': {
        'current_tail': 48,
        'corpus_support_tail': 384,
    },
    'support_only384': {
        'corpus_support_tail': 384,
    },
    'composite_atoms192': {
        'current_tail': 48,
        'corpus_composite_tail': 192,
    },
    'inference_heads24': {
        'current_tail': 24,
        'current_plus_bm25_head': 24,
        'current_plus_p1_head': 24,
        'current_plus_fused_head': 24,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M698 dense-boundary atom visibility.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='sum')
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=48)
    parser.add_argument('--doc-atom-head', type=int, default=12)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=96)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=96)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def share(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def load_boundary_rows(
    path: Path,
    *,
    datasets: set[str] | None,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    for row in iter_jsonl(path):
        dataset = str(row['dataset'])
        if datasets is not None and dataset not in datasets:
            continue
        grouped[dataset][str(row['query_id'])].append(row)
    return {
        dataset: {
            query_id: sorted(
                rows,
                key=lambda row: (
                    -float(row['target_dense_margin']),
                    int(row['positive_dense_rank']),
                    str(row['positive_doc_id']),
                ),
            )
            for query_id, rows in by_query.items()
        }
        for dataset, by_query in grouped.items()
    }


def target_atoms_for_rows(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> set[int]:
    atoms: set[int] = set()
    for row in rows[:args.max_pairs_per_query]:
        atom_row = doc_atoms.get(str(row['positive_doc_id']))
        if not atom_row:
            continue
        atoms.update(
            int(atom_id)
            for atom_id, _impact in top_doc_pairs(
                atom_row,
                append_count=args.target_doc_atom_head,
            )
        )
    return atoms


def add_counts(
    counter: Counter[str],
    *,
    mode: str,
    target_atoms: set[int],
    visible_atoms: set[int],
) -> None:
    hits = len(target_atoms & visible_atoms)
    counter[f'{mode}.rows'] += 1
    counter[f'{mode}.target_atoms'] += len(target_atoms)
    counter[f'{mode}.visible_target_atoms'] += hits
    counter[f'{mode}.any_hit_rows'] += int(hits > 0)
    counter[f'{mode}.full_hit_rows'] += int(hits == len(target_atoms))


def summarize(counter: Counter[str], mode: str) -> dict[str, Any]:
    rows = int(counter[f'{mode}.rows'])
    target_atoms = int(counter[f'{mode}.target_atoms'])
    visible_atoms = int(counter[f'{mode}.visible_target_atoms'])
    return {
        'any_hit_rows': int(counter[f'{mode}.any_hit_rows']),
        'any_hit_share': share(counter[f'{mode}.any_hit_rows'], rows),
        'atom_visibility_share': share(visible_atoms, target_atoms),
        'full_hit_rows': int(counter[f'{mode}.full_hit_rows']),
        'full_hit_share': share(counter[f'{mode}.full_hit_rows'], rows),
        'rows': rows,
        'target_atoms': target_atoms,
        'visible_target_atoms': visible_atoms,
    }


def source_doc_stats(
    *,
    feature_rows: list[dict[str, Any]],
    positive_doc_ids: set[str],
    support_pool: list[dict[str, Any]],
) -> Counter[str]:
    by_doc_id = {str(row['doc_id']): row for row in feature_rows}
    support_ids = {str(row['doc_id']) for row in support_pool}
    counter: Counter[str] = Counter()
    for doc_id in positive_doc_ids:
        row = by_doc_id.get(doc_id)
        counter['positive_docs'] += 1
        counter['in_feature_rows'] += int(row is not None)
        counter['in_support_pool'] += int(doc_id in support_ids)
        if row is None:
            counter['missing_feature_rows'] += 1
            continue
        if row_rank(row, 'p1_rank') <= 100:
            counter['p1_le_100'] += 1
        if row_rank(row, 'p1_rank') <= 256:
            counter['p1_le_256'] += 1
        if row_rank(row, 'fused_rank') <= 100:
            counter['fused_le_100'] += 1
        if row_rank(row, 'fused_rank') <= 256:
            counter['fused_le_256'] += 1
    return counter


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    rows_by_query: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    ensure_eval_compat_args(args)
    eval_args = build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=args.preserve_top_k,
    )
    queries = query_map_for_dataset(args, dataset)
    query_ids = sorted(rows_by_query)
    if args.limit_queries > 0:
        query_ids = query_ids[:args.limit_queries]
    doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=eval_args)
    payloads = {}
    doc_ids = set()
    for query_id in query_ids:
        query = queries.get(query_id)
        if query is None:
            continue
        feature_rows = query_native_hybrid_feature_rows(
            conn,
            args=eval_args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
        current = proposal_pool(
            feature_rows,
            bm25_tail_size=args.bm25_tail_size,
            native_tail_size=args.native_tail_size,
            p1_tail_size=args.p1_tail_size,
            pool_size=args.proposal_pool_size,
            preserve_top_k=args.preserve_top_k,
        )
        base_pools = source_pools(
            args=args,
            current=current,
            events=[],
            feature_rows=feature_rows,
        )
        boundary = boundary_row(feature_rows)
        dense_rows = rows_by_query[query_id]
        payloads[query_id] = (
            boundary,
            base_pools,
            dense_rows,
            feature_rows,
            query,
        )
        for pool in base_pools.values():
            doc_ids.update(str(row['doc_id']) for row in pool)
        doc_ids.update(str(row['doc_id']) for row in feature_rows)
        doc_ids.update(str(row['positive_doc_id']) for row in dense_rows)
        doc_ids.update(str(row['negative_doc_id']) for row in dense_rows)
        if boundary:
            doc_ids.add(str(boundary['doc_id']))
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids,
    )
    counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    for _query_id, (
        boundary,
        base_pools,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms = target_atoms_for_rows(
            args=args,
            doc_atoms=doc_atoms,
            rows=dense_rows,
        )
        if not target_atoms:
            continue
        pools = corpus_source_pools(
            args=args,
            base_pools=base_pools,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        source_counter.update(source_doc_stats(
            feature_rows=feature_rows,
            positive_doc_ids={
                str(row['positive_doc_id'])
                for row in dense_rows[:args.max_pairs_per_query]
            },
            support_pool=pools['corpus_support_tail'],
        ))
        for mode_name, mode in QUOTA_MODES.items():
            visible_atoms = quota_atoms(
                args=args,
                boundary=boundary,
                doc_atoms=doc_atoms,
                mode=mode,
                pools=pools,
                query=query,
            )
            add_counts(
                counter,
                mode=mode_name,
                target_atoms=target_atoms,
                visible_atoms=visible_atoms,
            )
    return {
        'counter': dict(counter),
        'dataset': dataset,
        'source_doc_summary': dict(source_counter),
        'source_summary': {
            mode: summarize(counter, mode)
            for mode in QUOTA_MODES
        },
    }


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter()
    source_counter = Counter()
    for row in dataset_rows:
        counter.update(row['counter'])
        source_counter.update(row['source_doc_summary'])
    return {
        'source_doc_summary': dict(source_counter),
        'source_summary': {
            mode: summarize(counter, mode)
            for mode in QUOTA_MODES
        },
    }


def interpretation(payload: dict[str, Any]) -> str:
    summary = payload['aggregate']['source_summary']
    baseline = summary['support_atoms48']['atom_visibility_share']
    expanded = summary['support_atoms384']['atom_visibility_share']
    if expanded >= 0.80 and expanded > baseline + 0.20:
        return (
            'M698-D validates the M697 interface on dense-boundary targets: '
            f'support_atoms384 lifts visibility from {baseline:.6f} to '
            f'{expanded:.6f}. Use the expanded atom interface for a '
            'dense-equivalence compiler next.'
        )
    if expanded > baseline + 0.10:
        return (
            'M698-D shows a partial dense-boundary visibility lift, but not '
            'enough to justify training without further atom admission work.'
        )
    return (
        'M698-D does not transfer the M697 visibility signal to dense-boundary '
        'targets. Do not train on this interface yet.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M698-D Dense Boundary Atom Visibility',
        '',
        (
            'M698-D checks whether the M697 expanded atom interface also helps '
            'the first-stage qrels-free dense-boundary target from M653.'
        ),
        '',
        '## Aggregate Coverage',
        '',
        '| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | '
        'Visible atoms | Target atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for mode in QUOTA_MODES:
        item = payload['aggregate']['source_summary'][mode]
        lines.append(
            f"| `{mode}` | "
            f"{item['rows']} | "
            f"{item['atom_visibility_share']:.6f} | "
            f"{item['any_hit_rows']} | "
            f"{item['full_hit_rows']} | "
            f"{item['visible_target_atoms']} | "
            f"{item['target_atoms']} |"
        )
    doc_summary = payload['aggregate']['source_doc_summary']
    lines.extend([
        '',
        '## Dense Positive Source Docs',
        '',
        f"- Positive docs: `{int(doc_summary.get('positive_docs', 0))}`",
        f"- In native feature rows: `{int(doc_summary.get('in_feature_rows', 0))}`",
        f"- In support source pool: `{int(doc_summary.get('in_support_pool', 0))}`",
        f"- P1 rank <= 256: `{int(doc_summary.get('p1_le_256', 0))}`",
        f"- Fused rank <= 256: `{int(doc_summary.get('fused_le_256', 0))}`",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Decision',
        '',
    ])
    if 'validates' in payload['interpretation']:
        lines.append(
            'Proceed to a dense-equivalence compiler that uses expanded '
            'source-specific atom candidates and dense-boundary labels only.'
        )
    else:
        lines.append(
            'Do not train yet; improve dense-boundary atom admission first.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    with psycopg.connect(args.dsn) as conn:
        dataset_rows = [
            evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            )
            for dataset in sorted(rows_by_dataset)
        ]
    output_json = args.output_json or args.output_root / 'm698_summary.json'
    output_md = args.output_md or args.output_root / 'm698_report.md'
    payload = {
        'aggregate': aggregate(dataset_rows),
        'config': {
            'max_pairs_per_query': args.max_pairs_per_query,
            'quota_modes': QUOTA_MODES,
            'target_doc_atom_head': args.target_doc_atom_head,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm698_dense_boundary_atom_visibility_v1',
    }
    payload['interpretation'] = interpretation(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'source_summary': payload['aggregate']['source_summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
