#!/usr/bin/env python3
"""Attribute missing dense-boundary target atoms for M701.

M700 found that the current atom-admission interface has an eval
label-visible ceiling below the compiler-training gate. M701 diagnoses whether
the missing target atoms are caused by source-document breadth, doc-atom head
width, candidate-atom cap, or target construction.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m695_corpus_positive_source import corpus_source_pools
from audit_m700_dense_boundary_atom_admission import DEFAULT_OUTPUT_ROOT
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m700_dense_boundary_atom_admission import target_and_risk_atoms
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_map_for_dataset


M701_OUTPUT_ROOT = Path('runs/m701_dense_boundary_target_attribution_v1')


@dataclass(frozen=True)
class ModeSpec:
    name: str
    source_size: int
    doc_atom_head: int
    cap: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Attribute missing dense-boundary target atoms for M701.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=M701_OUTPUT_ROOT)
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
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--bm25-head-size', type=int, default=64)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--source-sizes', default='384,768,1000')
    parser.add_argument('--doc-atom-heads', default='12,24,48')
    parser.add_argument('--candidate-caps', default='384,768,1536,4096')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def mode_specs(args: argparse.Namespace) -> list[ModeSpec]:
    result = []
    for source_size in parse_ints(args.source_sizes):
        for doc_atom_head in parse_ints(args.doc_atom_heads):
            for cap in parse_ints(args.candidate_caps):
                result.append(ModeSpec(
                    cap=cap,
                    doc_atom_head=doc_atom_head,
                    name=(
                        f'source{source_size}_head{doc_atom_head}_cap{cap}'
                    ),
                    source_size=source_size,
                ))
    return result


def atom_set_from_docs(
    *,
    doc_atoms: dict[str, dict[str, Any]],
    doc_ids: set[str],
    head: int,
) -> set[int]:
    atoms = set()
    for doc_id in doc_ids:
        atom_row = doc_atoms.get(str(doc_id))
        if not atom_row:
            continue
        for atom_id, _impact in top_doc_pairs(atom_row, append_count=head):
            atoms.add(int(atom_id))
    return atoms


def add_visibility_counts(
    counter: Counter[str],
    *,
    mode: str,
    negative_only_atoms: set[int],
    selected_atoms: set[int],
    target_atoms: set[int],
) -> None:
    visible = target_atoms & selected_atoms
    counter[f'{mode}.rows'] += 1
    counter[f'{mode}.target_atoms'] += len(target_atoms)
    counter[f'{mode}.visible_target_atoms'] += len(visible)
    counter[f'{mode}.selected_atoms'] += len(selected_atoms)
    counter[f'{mode}.negative_only_selected'] += len(
        selected_atoms & negative_only_atoms
    )
    counter[f'{mode}.any_hit_rows'] += int(bool(visible))
    counter[f'{mode}.full_hit_rows'] += int(len(visible) == len(target_atoms))


def summarize(counter: Counter[str], mode: str) -> dict[str, Any]:
    rows = int(counter[f'{mode}.rows'])
    target_atoms = int(counter[f'{mode}.target_atoms'])
    selected_atoms = int(counter[f'{mode}.selected_atoms'])
    visible = int(counter[f'{mode}.visible_target_atoms'])
    return {
        'any_hit_rows': int(counter[f'{mode}.any_hit_rows']),
        'any_hit_share': share(counter[f'{mode}.any_hit_rows'], rows),
        'atom_visibility_share': share(visible, target_atoms),
        'full_hit_rows': int(counter[f'{mode}.full_hit_rows']),
        'full_hit_share': share(counter[f'{mode}.full_hit_rows'], rows),
        'negative_only_selected': int(counter[f'{mode}.negative_only_selected']),
        'negative_only_selected_share': share(
            counter[f'{mode}.negative_only_selected'],
            selected_atoms,
        ),
        'rows': rows,
        'selected_atoms': selected_atoms,
        'target_atoms': target_atoms,
        'visible_target_atoms': visible,
    }


def source_doc_summary(
    *,
    dense_rows: list[dict[str, Any]],
    support_pool: list[dict[str, Any]],
) -> Counter[str]:
    positive_doc_ids = {
        str(row['positive_doc_id'])
        for row in dense_rows
    }
    negative_doc_ids = {
        str(row['negative_doc_id'])
        for row in dense_rows
    }
    support_doc_ids = {
        str(row['doc_id'])
        for row in support_pool
    }
    return Counter({
        'negative_docs': len(negative_doc_ids),
        'negative_docs_in_support': len(negative_doc_ids & support_doc_ids),
        'positive_docs': len(positive_doc_ids),
        'positive_docs_in_support': len(positive_doc_ids & support_doc_ids),
    })


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    modes: list[ModeSpec],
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
    counters: Counter[str] = Counter()
    source_counters: dict[int, Counter[str]] = defaultdict(Counter)
    per_query_rows = []

    source_sizes = sorted({mode.source_size for mode in modes})
    modes_by_source: dict[int, list[ModeSpec]] = defaultdict(list)
    for mode in modes:
        modes_by_source[mode.source_size].append(mode)

    for query_id, (
        boundary,
        base_pools,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms, negative_only_atoms, _shared_atoms = target_and_risk_atoms(
            args=args,
            doc_atoms=doc_atoms,
            rows=dense_rows,
        )
        if not target_atoms:
            continue
        query_result = {
            'dataset': dataset,
            'query_id': query_id,
            'target_atoms': len(target_atoms),
            'modes': {},
        }
        for source_size in source_sizes:
            local_source_args = copy.copy(args)
            local_source_args.corpus_source_size = source_size
            pools = corpus_source_pools(
                args=local_source_args,
                base_pools=base_pools,
                doc_atoms=doc_atoms,
                feature_rows=feature_rows,
                query=query,
            )
            support_pool = pools['corpus_support_tail']
            source_counters[source_size].update(source_doc_summary(
                dense_rows=dense_rows[:args.max_pairs_per_query],
                support_pool=support_pool,
            ))
            for doc_atom_head in sorted({
                mode.doc_atom_head for mode in modes_by_source[source_size]
            }):
                local_candidate_args = copy.copy(args)
                local_candidate_args.corpus_source_size = source_size
                local_candidate_args.doc_atom_head = doc_atom_head
                local_candidate_args.max_atom_candidates_per_query = max(
                    mode.cap
                    for mode in modes_by_source[source_size]
                    if mode.doc_atom_head == doc_atom_head
                )
                candidate_rows = atom_candidate_rows(
                    args=local_candidate_args,
                    boundary=boundary,
                    doc_atoms=doc_atoms,
                    pool=support_pool,
                    query=query,
                )
                for mode in modes_by_source[source_size]:
                    if mode.doc_atom_head != doc_atom_head:
                        continue
                    selected = {
                        int(row['atom_id'])
                        for row in candidate_rows[:mode.cap]
                    }
                    add_visibility_counts(
                        counters,
                        mode=mode.name,
                        negative_only_atoms=negative_only_atoms,
                        selected_atoms=selected,
                        target_atoms=target_atoms,
                    )
                    query_result['modes'][mode.name] = {
                        'selected_atoms': len(selected),
                        'visible_target_atoms': len(target_atoms & selected),
                    }
        per_query_rows.append(query_result)

    return {
        'dataset': dataset,
        'mode_summary': {
            mode.name: summarize(counters, mode.name)
            for mode in modes
        },
        'per_query': per_query_rows,
        'source_doc_summary': {
            str(source_size): dict(counter)
            for source_size, counter in source_counters.items()
        },
    }


def aggregate(
    dataset_payloads: list[dict[str, Any]],
    *,
    modes: list[ModeSpec],
) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    source_counters: dict[str, Counter[str]] = defaultdict(Counter)
    for payload in dataset_payloads:
        for mode in modes:
            summary = payload['mode_summary'][mode.name]
            counters[f'{mode.name}.rows'] += int(summary['rows'])
            counters[f'{mode.name}.target_atoms'] += int(summary['target_atoms'])
            counters[f'{mode.name}.visible_target_atoms'] += int(
                summary['visible_target_atoms']
            )
            counters[f'{mode.name}.selected_atoms'] += int(
                summary['selected_atoms']
            )
            counters[f'{mode.name}.negative_only_selected'] += int(
                summary['negative_only_selected']
            )
            counters[f'{mode.name}.any_hit_rows'] += int(
                summary['any_hit_rows']
            )
            counters[f'{mode.name}.full_hit_rows'] += int(
                summary['full_hit_rows']
            )
        for source_size, source_summary in payload['source_doc_summary'].items():
            source_counters[source_size].update(source_summary)
    return {
        'mode_summary': {
            mode.name: summarize(counters, mode.name)
            for mode in modes
        },
        'source_doc_summary': {
            source_size: dict(counter)
            for source_size, counter in source_counters.items()
        },
    }


def best_modes(summary: dict[str, Any], *, limit: int = 8) -> list[tuple[str, Any]]:
    rows = list(summary['mode_summary'].items())
    rows.sort(
        key=lambda item: (
            -float(item[1]['atom_visibility_share']),
            float(item[1]['negative_only_selected_share']),
            item[0],
        ),
    )
    return rows[:limit]


def interpretation(payload: dict[str, Any]) -> str:
    aggregate_summary = payload['aggregate']
    best_name, best = best_modes(aggregate_summary, limit=1)[0]
    baseline = aggregate_summary['mode_summary'].get('source384_head12_cap384')
    best_visibility = float(best['atom_visibility_share'])
    baseline_visibility = (
        float(baseline['atom_visibility_share'])
        if baseline is not None
        else 0.0
    )
    if best_visibility >= 0.80:
        return (
            f'M701 finds an interface path over the compiler gate: {best_name} '
            f'reaches {best_visibility:.6f} visibility vs baseline '
            f'{baseline_visibility:.6f}. Test admission risk and compiler '
            'training on this expanded interface next.'
        )
    return (
        f'M701 does not find a qrels-free atom interface above 0.80. Best mode '
        f'{best_name} reaches {best_visibility:.6f} vs baseline '
        f'{baseline_visibility:.6f}. The next design must change target '
        'construction or source scoring, not merely train longer.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M701 Dense-Boundary Target Attribution',
        '',
        (
            'M701 diagnoses why M700 could not expose enough dense-boundary '
            'target atoms. It varies source-document breadth, doc-atom head '
            'width, and candidate-atom cap without using qrels, BM25 as an '
            'objective, rerankers, or learned gates.'
        ),
        '',
        '## Aggregate Best Modes',
        '',
        '| Mode | Rows | Visibility | Negative-only share | Full-hit rows |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for mode, summary in best_modes(payload['aggregate'], limit=12):
        lines.append(
            f"| `{mode}` | {summary['rows']} | "
            f"{summary['atom_visibility_share']:.6f} | "
            f"{summary['negative_only_selected_share']:.6f} | "
            f"{summary['full_hit_rows']} |"
        )
    lines.extend([
        '',
        '## Source-Doc Coverage',
        '',
        '| Source size | Positive docs in support | Negative docs in support |',
        '| ---: | ---: | ---: |',
    ])
    for source_size, summary in sorted(
        payload['aggregate']['source_doc_summary'].items(),
        key=lambda item: int(item[0]),
    ):
        positive = int(summary.get('positive_docs', 0))
        positive_hit = int(summary.get('positive_docs_in_support', 0))
        negative = int(summary.get('negative_docs', 0))
        negative_hit = int(summary.get('negative_docs_in_support', 0))
        lines.append(
            f'| {source_size} | {positive_hit} / {positive} | '
            f'{negative_hit} / {negative} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Dataset Summaries',
        '',
    ])
    for dataset_payload in payload['datasets']:
        lines.extend([
            f"### {dataset_payload['dataset']}",
            '',
            '| Mode | Visibility | Negative-only share | Full-hit rows |',
            '| --- | ---: | ---: | ---: |',
        ])
        dataset_summary = {
            'mode_summary': dataset_payload['mode_summary'],
        }
        for mode, summary in best_modes(dataset_summary, limit=6):
            lines.append(
                f"| `{mode}` | {summary['atom_visibility_share']:.6f} | "
                f"{summary['negative_only_selected_share']:.6f} | "
                f"{summary['full_hit_rows']} |"
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    modes = mode_specs(args)
    dataset_payloads = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            dataset_payloads.append(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                modes=modes,
                rows_by_query=rows_by_dataset[dataset],
            ))
    payload = {
        'aggregate': aggregate(dataset_payloads, modes=modes),
        'config': {
            'candidate_caps': list(parse_ints(args.candidate_caps)),
            'doc_atom_heads': list(parse_ints(args.doc_atom_heads)),
            'max_pairs_per_query': args.max_pairs_per_query,
            'source_sizes': list(parse_ints(args.source_sizes)),
            'target_doc_atom_head': args.target_doc_atom_head,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': dataset_payloads,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm701_dense_boundary_target_attribution_v1',
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm701_summary.json'
    output_md = args.output_md or args.output_root / 'm701_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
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
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
