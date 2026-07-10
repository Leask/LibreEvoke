#!/usr/bin/env python3
"""Audit source-attribution aware compression on the expanded interface.

M710 showed the wide source exposes target atoms, but current ordering cannot
compress them into a practical budget.  M1286 rebuilds expanded atom candidates
with source-document attribution and tests whether setwise source coverage
improves target recovery before any native replay or learned training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m700_dense_boundary_atom_admission import target_and_risk_atoms
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import native_rows_to_feature_rows
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from audit_m695_corpus_positive_source import corpus_source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import boundary_atom_map
from train_m686_atom_delta_compiler import doc_atom_vote_weight
from train_m686_atom_delta_compiler import log1p_nonnegative
from train_m686_atom_delta_compiler import query_atom_map
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m1286_source_attribution_compression_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    mode: str
    name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit source-attribution aware atom compression.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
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
    parser.add_argument('--coverage-pool-limit', type=int, default=512)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budgets', default='96,192,384')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    modes = (
        'abs_vote',
        'coverage_l025',
        'coverage_l05',
        'coverage_l1',
        'coverage_l2',
        'band_balanced',
    )
    return [
        Variant(
            budget=budget,
            mode=mode,
            name=f'{mode}_b{budget}',
        )
        for budget in parse_ints(args.budgets)
        for mode in modes
    ]


def atom_rows_with_sources(
    *,
    args: argparse.Namespace,
    boundary: dict[str, Any] | None,
    doc_atoms: dict[str, dict[str, Any]],
    pool: list[dict[str, Any]],
    query: Any,
) -> list[dict[str, Any]]:
    query_atoms = query_atom_map(query)
    boundary_atoms = boundary_atom_map(
        doc_atoms,
        boundary,
        head=args.doc_atom_head,
    )
    stats: dict[int, dict[str, Any]] = defaultdict(lambda: {
        'abs_vote_sum': 0.0,
        'bm25_docs': set(),
        'fused_head_docs': set(),
        'p1_docs': set(),
        'score_weight_sum': 0.0,
        'signed_vote_sum': 0.0,
        'source_docs': set(),
        'tail_docs': set(),
        'vote_count': 0.0,
    })
    for row in pool:
        doc_id = str(row['doc_id'])
        atom_row = doc_atoms.get(doc_id)
        if not atom_row:
            continue
        weight = doc_atom_vote_weight(row)
        for atom_id, impact in top_doc_pairs(
            atom_row,
            append_count=args.doc_atom_head,
        ):
            atom_id = int(atom_id)
            impact = float(impact)
            item = stats[atom_id]
            item['abs_vote_sum'] += abs(impact) * weight
            item['score_weight_sum'] += weight
            item['signed_vote_sum'] += impact * weight
            item['source_docs'].add(doc_id)
            item['vote_count'] += 1.0
            if row.get('bm25_rank') is not None:
                item['bm25_docs'].add(doc_id)
            if row.get('p1_rank') is not None:
                item['p1_docs'].add(doc_id)
            if row.get('fused_rank') is not None and float(row['fused_rank']) <= 95:
                item['fused_head_docs'].add(doc_id)
            else:
                item['tail_docs'].add(doc_id)
    rows = []
    for atom_id, item in stats.items():
        weight_sum = max(1.0e-12, float(item['score_weight_sum']))
        vote_count = max(1.0, float(item['vote_count']))
        query_impact = query_atoms.get(atom_id, 0.0)
        boundary_impact = boundary_atoms.get(atom_id, 0.0)
        rows.append({
            'atom_id': atom_id,
            'features': {
                'abs_vote_sum': float(item['abs_vote_sum']),
                'bm25_doc_count': float(len(item['bm25_docs'])),
                'boundary_abs_impact': abs(boundary_impact),
                'boundary_atom': 1.0 if boundary_impact else 0.0,
                'fused_head_doc_count': float(len(item['fused_head_docs'])),
                'in_query': 1.0 if query_impact else 0.0,
                'p1_doc_count': float(len(item['p1_docs'])),
                'query_abs_impact': abs(query_impact),
                'score_weight_sum': float(item['score_weight_sum']),
                'signed_vote_mean': float(item['signed_vote_sum']) / weight_sum,
                'source_doc_count': float(len(item['source_docs'])),
                'source_doc_count_log': log1p_nonnegative(len(item['source_docs'])),
                'tail_doc_count': float(len(item['tail_docs'])),
                'vote_count': vote_count,
            },
            'impact': float(item['signed_vote_sum']) / weight_sum,
            'source_docs': set(item['source_docs']),
            'source_groups': {
                'bm25': set(item['bm25_docs']),
                'fused_head': set(item['fused_head_docs']),
                'p1': set(item['p1_docs']),
                'tail': set(item['tail_docs']),
            },
        })
    rows.sort(
        key=lambda row: (
            -float(row['features']['abs_vote_sum']),
            int(row['atom_id']),
        ),
    )
    return rows[:args.max_atom_candidates_per_query]


def abs_vote(row: dict[str, Any]) -> float:
    return float(row['features'].get('abs_vote_sum') or 0.0)


def select_abs(rows: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (-abs_vote(row), int(row['atom_id'])))[:budget]


def select_coverage(
    rows: list[dict[str, Any]],
    *,
    budget: int,
    diversity_weight: float,
    pool_limit: int,
) -> list[dict[str, Any]]:
    remaining = select_abs(rows, min(len(rows), max(budget, pool_limit)))
    selected = []
    covered_docs: set[str] = set()
    max_abs = max([abs_vote(row) for row in rows] or [1.0])
    max_docs = max([len(row['source_docs']) for row in rows] or [1])
    for _ in range(min(budget, len(remaining))):
        best_index = 0
        best_key = None
        for index, row in enumerate(remaining):
            new_docs = len(set(row['source_docs']) - covered_docs)
            score = (
                abs_vote(row) / max(1.0e-12, max_abs)
                + diversity_weight * new_docs / max(1, max_docs)
            )
            row_abs = float(row['features']['abs_vote_sum'])
            key = (score, row_abs, -int(row['atom_id']))
            if best_key is None or key > best_key:
                best_key = key
                best_index = index
        row = remaining.pop(best_index)
        selected.append(row)
        covered_docs.update(row['source_docs'])
    return selected


def select_band_balanced(
    rows: list[dict[str, Any]],
    *,
    budget: int,
) -> list[dict[str, Any]]:
    buckets = {
        'bm25': [],
        'fused_head': [],
        'p1': [],
        'tail': [],
    }
    for row in rows:
        for name, docs in row['source_groups'].items():
            if docs:
                buckets[name].append(row)
    for name in buckets:
        buckets[name].sort(key=lambda row: (-abs_vote(row), int(row['atom_id'])))
    selected = []
    seen = set()
    order = ('p1', 'bm25', 'fused_head', 'tail')
    cursor = {name: 0 for name in order}
    while len(selected) < budget:
        progressed = False
        for name in order:
            rows_for_name = buckets[name]
            while cursor[name] < len(rows_for_name):
                row = rows_for_name[cursor[name]]
                cursor[name] += 1
                atom_id = int(row['atom_id'])
                if atom_id in seen:
                    continue
                selected.append(row)
                seen.add(atom_id)
                progressed = True
                break
            if len(selected) >= budget:
                break
        if not progressed:
            break
    if len(selected) < budget:
        for row in select_abs(rows, budget=len(rows)):
            atom_id = int(row['atom_id'])
            if atom_id in seen:
                continue
            selected.append(row)
            seen.add(atom_id)
            if len(selected) >= budget:
                break
    return selected


def select_rows(
    rows: list[dict[str, Any]],
    variant: Variant,
    *,
    coverage_pool_limit: int,
) -> list[dict[str, Any]]:
    if variant.mode == 'abs_vote':
        return select_abs(rows, variant.budget)
    if variant.mode == 'coverage_l025':
        return select_coverage(
            rows,
            budget=variant.budget,
            diversity_weight=0.25,
            pool_limit=coverage_pool_limit,
        )
    if variant.mode == 'coverage_l05':
        return select_coverage(
            rows,
            budget=variant.budget,
            diversity_weight=0.5,
            pool_limit=coverage_pool_limit,
        )
    if variant.mode == 'coverage_l1':
        return select_coverage(
            rows,
            budget=variant.budget,
            diversity_weight=1.0,
            pool_limit=coverage_pool_limit,
        )
    if variant.mode == 'coverage_l2':
        return select_coverage(
            rows,
            budget=variant.budget,
            diversity_weight=2.0,
            pool_limit=coverage_pool_limit,
        )
    if variant.mode == 'band_balanced':
        return select_band_balanced(rows, budget=variant.budget)
    raise ValueError(f'unknown variant mode: {variant.mode}')


def update_counter(
    counter: Counter[str],
    *,
    all_rows: list[dict[str, Any]],
    negative_only_atoms: set[int],
    selected_rows: list[dict[str, Any]],
    target_atoms: set[int],
) -> None:
    selected = {int(row['atom_id']) for row in selected_rows}
    visible = {int(row['atom_id']) for row in all_rows}
    source_docs = set()
    for row in selected_rows:
        source_docs.update(row['source_docs'])
    counter['queries'] += 1
    counter['selected_atoms'] += len(selected)
    counter['selected_negative_only'] += len(selected & negative_only_atoms)
    counter['selected_source_docs'] += len(source_docs)
    counter['selected_target_atoms'] += len(selected & target_atoms)
    counter['target_atoms'] += len(target_atoms)
    counter['visible_target_atoms'] += len(visible & target_atoms)


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    selected = int(counter['selected_atoms'])
    target = int(counter['target_atoms'])
    return {
        'mean_selected_source_docs': share(
            counter['selected_source_docs'],
            counter['queries'],
        ),
        'queries': int(counter['queries']),
        'selected_atoms': selected,
        'selected_negative_only_share': share(
            counter['selected_negative_only'],
            selected,
        ),
        'selected_target_share': share(
            counter['selected_target_atoms'],
            selected,
        ),
        'target_atoms': target,
        'target_visibility_share': share(
            counter['visible_target_atoms'],
            target,
        ),
        'target_recall': share(
            counter['selected_target_atoms'],
            target,
        ),
        'visible_target_recall': share(
            counter['selected_target_atoms'],
            counter['visible_target_atoms'],
        ),
    }


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    rows_by_query: dict[str, list[dict[str, Any]]],
    variant_rows: list[Variant],
) -> dict[str, dict[str, Counter[str]]]:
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
    doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
    payloads = {}
    doc_ids_to_load = set()
    for query_id in query_ids:
        query = queries.get(query_id)
        if query is None:
            continue
        baseline_rows = native_ranked_rows(
            conn,
            doc_ord_map=doc_ord_map,
            eval_args=eval_args,
            query=query,
        )
        feature_rows = native_rows_to_feature_rows(baseline_rows)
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
        dense_rows = rows_by_query[query_id][:args.max_pairs_per_query]
        payloads[query_id] = (
            base_pools,
            boundary_row(feature_rows),
            dense_rows,
            feature_rows,
            query,
        )
        doc_ids_to_load.update(str(row['doc_id']) for row in feature_rows)
        doc_ids_to_load.update(str(row['positive_doc_id']) for row in dense_rows)
        doc_ids_to_load.update(str(row['negative_doc_id']) for row in dense_rows)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    for query_id, (
        base_pools,
        boundary,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        target_atoms, negative_only_atoms, _shared = target_and_risk_atoms(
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
        candidate_rows = atom_rows_with_sources(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pools['corpus_support_tail'],
            query=query,
        )
        split = str(dense_rows[0].get('split') or 'train')
        surfaces = ['all', 'train' if split == 'train' else 'eval']
        surfaces.append('dataset:' + dataset)
        for variant in variant_rows:
            selected = select_rows(
                candidate_rows,
                variant,
                coverage_pool_limit=args.coverage_pool_limit,
            )
            for surface in surfaces:
                update_counter(
                    counters[surface][variant.name],
                    all_rows=candidate_rows,
                    negative_only_atoms=negative_only_atoms,
                    selected_rows=selected,
                    target_atoms=target_atoms,
                )
        if sum(counter['queries'] for counter in counters['all'].values()) % 20 == 0:
            print(json.dumps({
                'dataset': dataset,
                'processed_variant_queries': sum(
                    counter['queries']
                    for counter in counters['all'].values()
                ),
                'stage': 'm1286_progress',
            }, sort_keys=True), flush=True)
    return counters


def merge_counters(
    target: dict[str, dict[str, Counter[str]]],
    source: dict[str, dict[str, Counter[str]]],
) -> None:
    for surface, rows in source.items():
        for name, counter in rows.items():
            target[surface][name].update(counter)


def score_summary(row: dict[str, Any], baseline: dict[str, Any]) -> float:
    target_gain = row['target_recall'] - baseline['target_recall']
    risk_gain = (
        baseline['selected_negative_only_share']
        - row['selected_negative_only_share']
    )
    return target_gain + 0.5 * risk_gain


def best_rows(rows: dict[str, Any], *, baseline_name: str) -> list[tuple[str, Any]]:
    baseline = rows[baseline_name]
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -score_summary(item[1], baseline),
            -float(item[1]['target_recall']),
            float(item[1]['selected_negative_only_share']),
            item[0],
        ),
    )
    return ranked


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    baseline = rows[baseline_name]
    best_name, best = best_rows(rows, baseline_name=baseline_name)[0]
    recall_gain = best['target_recall'] - baseline['target_recall']
    risk_gain = (
        baseline['selected_negative_only_share']
        - best['selected_negative_only_share']
    )
    if best_name != baseline_name and recall_gain >= 0.05 and risk_gain >= -0.01:
        return (
            f'M1286 finds a promising source-attribution compression: '
            f'{best_name} improves target recall by {recall_gain:+.4f} with '
            f'negative-only delta {risk_gain:+.4f}.  This can proceed to a '
            f'small native replay gate.'
        )
    return (
        'M1286 does not find enough source-attribution compression lift.  '
        'Source-document coverage alone does not recover the M704 oracle gap; '
        'the next compression model needs richer pair/set supervision, not '
        'only coverage-aware heuristics.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1286 Source-Attribution Compression Audit',
        '',
        'M1286 rebuilds expanded atom candidates with source-document',
        'attribution and tests setwise coverage compression before native',
        'replay.',
        '',
        '## Eval Frontier',
        '',
        '| Variant | TargetRecall | VisibleTargetRecall | TargetVis | '
        'NegOnly | SourceDocs |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    for name, row in best_rows(rows, baseline_name=baseline_name)[:16]:
        lines.append(
            f"| `{name}` | {row['target_recall']:.6f} | "
            f"{row['visible_target_recall']:.6f} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} | "
            f"{row['mean_selected_source_docs']:.2f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    variant_rows = variants(args)
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            dataset_counters = collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
                variant_rows=variant_rows,
            )
            merge_counters(counters, dataset_counters)
    surfaces = {
        surface: {
            name: summarize_counter(counter)
            for name, counter in rows.items()
        }
        for surface, rows in counters.items()
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': sorted(rows_by_dataset),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm1286_source_attribution_compression_v1',
        'surfaces': {
            key: value
            for key, value in surfaces.items()
            if key in {'all', 'eval', 'train'}
        },
    }
    payload['datasets'] = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm1286_source_attribution_compression.json'
    output_md = args.output_md or args.output_root / 'm1286_source_attribution_compression.md'
    payload = evaluate(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    best_name, best = best_rows(rows, baseline_name=baseline_name)[0]
    print(json.dumps({
        'best_eval_target_recall': best['target_recall'],
        'best_eval_variant': best_name,
        'interpretation': payload['interpretation'],
        'output_json': str(output_json),
        'output_md': str(output_md),
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
