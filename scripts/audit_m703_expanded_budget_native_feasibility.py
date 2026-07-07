#!/usr/bin/env python3
"""Evaluate expanded atom budgets on M653 dense-boundary native pairs.

M701 showed that dense-boundary target atoms are visible under a wider
qrels-free interface. M702 showed the current linear admission model cannot
compress that interface back to top384. M703 asks whether the wider interface
can move dense-boundary pairs through the native semantic posting scorer while
preserving the baseline head.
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
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from evaluate_p1_native_atoms_pg import query_native_index
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_atom_map
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m703_expanded_budget_native_feasibility_v1')


@dataclass(frozen=True)
class Variant:
    append_count: int
    name: str
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate expanded budgets on M653 boundary pairs.',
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
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int, default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--append-counts', default='384,768,1536')
    parser.add_argument('--scales', default='0.005,0.01,0.02,0.05')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for append_count in parse_ints(args.append_counts):
        for scale in parse_floats(args.scales):
            result.append(Variant(
                append_count=append_count,
                name=f'append{append_count}_s{scale:g}',
                scale=scale,
            ))
    return result


def top_overlap(left: list[str], right: list[str], k: int) -> float:
    return share(len(set(left[:k]) & set(right[:k])), k)


def ranking_maps(rows: list[tuple[str, float]]) -> tuple[dict[str, int], dict[str, float]]:
    ranks = {}
    scores = {}
    for rank, (doc_id, score) in enumerate(rows, start=1):
        ranks[str(doc_id)] = rank
        scores[str(doc_id)] = float(score)
    return ranks, scores


def native_rows_to_feature_rows(rows: list[tuple[str, float]]) -> list[dict[str, Any]]:
    feature_rows = []
    for rank, (doc_id, score) in enumerate(rows, start=1):
        feature_rows.append({
            'bm25_rank': None,
            'bm25_score': None,
            'doc_id': str(doc_id),
            'fused_rank': rank,
            'fused_score': float(score),
            'p1_rank': rank,
            'p1_score': float(score),
            'score': float(score),
            'source_count': 1,
        })
    return feature_rows


def native_ranked_rows(
    conn: psycopg.Connection[Any],
    *,
    doc_ord_map: list[str],
    eval_args: argparse.Namespace,
    query: QueryAtoms,
) -> list[tuple[str, float]]:
    native_rows = query_native_index(
        conn,
        index_regclass=eval_args.index_regclass,
        query=query,
        k=eval_args.k,
    )
    return [
        (doc_ord_map[doc_ord], score)
        for doc_ord, score in native_rows
        if 0 <= doc_ord < len(doc_ord_map)
    ]


def expanded_query(
    *,
    args: argparse.Namespace,
    candidate_rows: list[dict[str, Any]],
    query: QueryAtoms,
    variant: Variant,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    for row in candidate_rows[:variant.append_count]:
        atom_id = int(row['atom_id'])
        impact = float(row.get('impact') or 0.0)
        if atom_id in weights:
            continue
        weights[atom_id] = variant.scale * impact
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if args.max_query_atoms > 0:
        ordered = ordered[:args.max_query_atoms]
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _impact in ordered],
        atom_impacts=[impact for _atom_id, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def pair_counts_for_rows(
    *,
    baseline_ranks: dict[str, int],
    baseline_scores: dict[str, float],
    rows: list[dict[str, Any]],
    variant_ranks: dict[str, int],
    variant_scores: dict[str, float],
) -> Counter[str]:
    counter: Counter[str] = Counter()
    missing_rank = 1_000_000
    for row in rows:
        positive_doc_id = str(row['positive_doc_id'])
        negative_doc_id = str(row['negative_doc_id'])
        baseline_positive_rank = baseline_ranks.get(positive_doc_id, missing_rank)
        baseline_negative_rank = baseline_ranks.get(negative_doc_id, missing_rank)
        variant_positive_rank = variant_ranks.get(positive_doc_id, missing_rank)
        variant_negative_rank = variant_ranks.get(negative_doc_id, missing_rank)
        baseline_success = baseline_positive_rank < baseline_negative_rank
        variant_success = variant_positive_rank < variant_negative_rank
        counter['pairs'] += 1
        counter['baseline_success'] += int(baseline_success)
        counter['variant_success'] += int(variant_success)
        counter['fixed_pairs'] += int((not baseline_success) and variant_success)
        counter['regressed_pairs'] += int(baseline_success and not variant_success)
        counter['positive_rank_delta_sum'] += (
            baseline_positive_rank - variant_positive_rank
        )
        counter['negative_rank_delta_sum'] += (
            baseline_negative_rank - variant_negative_rank
        )
        baseline_margin = (
            baseline_scores.get(positive_doc_id, -1.0e9)
            - baseline_scores.get(negative_doc_id, -1.0e9)
        )
        variant_margin = (
            variant_scores.get(positive_doc_id, -1.0e9)
            - variant_scores.get(negative_doc_id, -1.0e9)
        )
        counter['score_margin_delta_sum'] += variant_margin - baseline_margin
    return counter


def add_variant_counts(
    counter: Counter[str],
    *,
    mode: str,
    pair_counts: Counter[str],
    query_atom_count: int,
    top95_overlap: float,
    top100_overlap: float,
    top256_overlap: float,
) -> None:
    prefix = f'{mode}.'
    counter[prefix + 'queries'] += 1
    counter[prefix + 'query_atom_count_sum'] += query_atom_count
    counter[prefix + 'top95_overlap_sum'] += top95_overlap
    counter[prefix + 'top100_overlap_sum'] += top100_overlap
    counter[prefix + 'top256_overlap_sum'] += top256_overlap
    for key, value in pair_counts.items():
        counter[prefix + key] += value


def summarize(counter: Counter[str], mode: str) -> dict[str, Any]:
    prefix = f'{mode}.'
    queries = int(counter[prefix + 'queries'])
    pairs = int(counter[prefix + 'pairs'])
    return {
        'baseline_pair_success_share': share(
            counter[prefix + 'baseline_success'],
            pairs,
        ),
        'fixed_pair_share': share(counter[prefix + 'fixed_pairs'], pairs),
        'fixed_pairs': int(counter[prefix + 'fixed_pairs']),
        'mean_negative_rank_delta': share(
            counter[prefix + 'negative_rank_delta_sum'],
            pairs,
        ),
        'mean_positive_rank_delta': share(
            counter[prefix + 'positive_rank_delta_sum'],
            pairs,
        ),
        'mean_query_atom_count': share(
            counter[prefix + 'query_atom_count_sum'],
            queries,
        ),
        'mean_score_margin_delta': share(
            counter[prefix + 'score_margin_delta_sum'],
            pairs,
        ),
        'mean_top95_overlap': share(
            counter[prefix + 'top95_overlap_sum'],
            queries,
        ),
        'mean_top100_overlap': share(
            counter[prefix + 'top100_overlap_sum'],
            queries,
        ),
        'mean_top256_overlap': share(
            counter[prefix + 'top256_overlap_sum'],
            queries,
        ),
        'pair_count': pairs,
        'queries': queries,
        'regressed_pair_share': share(
            counter[prefix + 'regressed_pairs'],
            pairs,
        ),
        'regressed_pairs': int(counter[prefix + 'regressed_pairs']),
        'variant_pair_success_share': share(
            counter[prefix + 'variant_success'],
            pairs,
        ),
    }


def collect_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    rows_by_query: dict[str, list[dict[str, Any]]],
    variant_rows: list[Variant],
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
    doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
    doc_ids_to_load = set()
    payloads = {}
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
            baseline_rows,
            dense_rows,
            feature_rows,
            query,
        )
        doc_ids_to_load.update(str(row['doc_id']) for row in feature_rows)
    doc_atoms = load_doc_atoms(
        conn,
        relation=eval_args.doc_atom_table,
        doc_ids=doc_ids_to_load,
    )
    counter: Counter[str] = Counter()
    for _query_id, (
        base_pools,
        boundary,
        baseline_rows,
        dense_rows,
        feature_rows,
        query,
    ) in payloads.items():
        pools = corpus_source_pools(
            args=args,
            base_pools=base_pools,
            doc_atoms=doc_atoms,
            feature_rows=feature_rows,
            query=query,
        )
        candidate_rows = atom_candidate_rows(
            args=args,
            boundary=boundary,
            doc_atoms=doc_atoms,
            pool=pools['corpus_support_tail'],
            query=query,
        )
        baseline_docs = [doc_id for doc_id, _score in baseline_rows]
        baseline_ranks, baseline_scores = ranking_maps(baseline_rows)
        for variant in variant_rows:
            generated = expanded_query(
                args=args,
                candidate_rows=candidate_rows,
                query=query,
                variant=variant,
            )
            variant_rows_native = native_ranked_rows(
                conn,
                doc_ord_map=doc_ord_map,
                eval_args=eval_args,
                query=generated,
            )
            variant_docs = [doc_id for doc_id, _score in variant_rows_native]
            variant_ranks, variant_scores = ranking_maps(variant_rows_native)
            pair_counts = pair_counts_for_rows(
                baseline_ranks=baseline_ranks,
                baseline_scores=baseline_scores,
                rows=dense_rows,
                variant_ranks=variant_ranks,
                variant_scores=variant_scores,
            )
            add_variant_counts(
                counter,
                mode=variant.name,
                pair_counts=pair_counts,
                query_atom_count=len(generated.atom_ids),
                top95_overlap=top_overlap(baseline_docs, variant_docs, 95),
                top100_overlap=top_overlap(baseline_docs, variant_docs, 100),
                top256_overlap=top_overlap(baseline_docs, variant_docs, 256),
            )
    return {
        'dataset': dataset,
        'variants': {
            variant.name: summarize(counter, variant.name)
            for variant in variant_rows
        },
    }


def aggregate(
    dataset_payloads: list[dict[str, Any]],
    *,
    variant_rows: list[Variant],
) -> dict[str, Any]:
    counter: Counter[str] = Counter()
    for payload in dataset_payloads:
        for variant in variant_rows:
            row = payload['variants'][variant.name]
            prefix = f'{variant.name}.'
            counter[prefix + 'queries'] += int(row['queries'])
            counter[prefix + 'pairs'] += int(row['pair_count'])
            counter[prefix + 'baseline_success'] += (
                row['baseline_pair_success_share'] * row['pair_count']
            )
            counter[prefix + 'variant_success'] += (
                row['variant_pair_success_share'] * row['pair_count']
            )
            counter[prefix + 'fixed_pairs'] += int(row['fixed_pairs'])
            counter[prefix + 'regressed_pairs'] += int(row['regressed_pairs'])
            counter[prefix + 'positive_rank_delta_sum'] += (
                row['mean_positive_rank_delta'] * row['pair_count']
            )
            counter[prefix + 'negative_rank_delta_sum'] += (
                row['mean_negative_rank_delta'] * row['pair_count']
            )
            counter[prefix + 'score_margin_delta_sum'] += (
                row['mean_score_margin_delta'] * row['pair_count']
            )
            counter[prefix + 'query_atom_count_sum'] += (
                row['mean_query_atom_count'] * row['queries']
            )
            counter[prefix + 'top95_overlap_sum'] += (
                row['mean_top95_overlap'] * row['queries']
            )
            counter[prefix + 'top100_overlap_sum'] += (
                row['mean_top100_overlap'] * row['queries']
            )
            counter[prefix + 'top256_overlap_sum'] += (
                row['mean_top256_overlap'] * row['queries']
            )
    return {
        variant.name: summarize(counter, variant.name)
        for variant in variant_rows
    }


def best_variants(aggregate_rows: dict[str, Any], *, limit: int = 8) -> list[tuple[str, Any]]:
    rows = list(aggregate_rows.items())
    rows.sort(
        key=lambda item: (
            -float(item[1]['variant_pair_success_share']),
            float(item[1]['regressed_pair_share']),
            -float(item[1]['mean_top95_overlap']),
            item[0],
        ),
    )
    return rows[:limit]


def interpretation(payload: dict[str, Any]) -> str:
    best_name, best = best_variants(payload['aggregate'], limit=1)[0]
    baseline_success = float(best['baseline_pair_success_share'])
    variant_success = float(best['variant_pair_success_share'])
    lift = variant_success - baseline_success
    top95 = float(best['mean_top95_overlap'])
    fixed = int(best['fixed_pairs'])
    regressed = int(best['regressed_pairs'])
    if lift >= 0.01 and fixed >= 2 * max(1, regressed) and top95 >= 0.95:
        return (
            f'M703 finds a native feasible expanded-budget signal: {best_name} '
            f'raises pair success {baseline_success:.6f}->{variant_success:.6f} '
            f'with top95 overlap {top95:.6f}. Proceed to a budgeted set '
            'selection objective around this variant.'
        )
    if lift > 0.0 and top95 >= 0.95:
        return (
            f'M703 finds only a weak native movement signal: {best_name} raises '
            f'pair success {baseline_success:.6f}->{variant_success:.6f}, but '
            f'fixed/regressed pairs are {fixed}/{regressed}. This is not enough '
            'for compiler training; design a safer budgeted set selector first.'
        )
    if lift > 0.0:
        return (
            f'M703 can move boundary pairs with {best_name}, but top95 overlap '
            f'is only {top95:.6f}. The expanded budget needs stronger head '
            'preservation before compiler training.'
        )
    return (
        f'M703 does not improve native boundary pair success. Best {best_name} '
        f'has success {variant_success:.6f} vs baseline {baseline_success:.6f}. '
        'Expanded atom visibility alone is insufficient.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M703 Expanded-Budget Native Feasibility',
        '',
        (
            'M703 evaluates expanded qrels-free atom budgets through the native '
            'semantic posting scorer on M653 dense-boundary pairs. It does not '
            'use BM25, qrels, rerankers, or learned gates.'
        ),
        '',
        '## Aggregate Best Variants',
        '',
        '| Variant | Pair success | Baseline success | Fixed | Regressed | '
        'Top95 overlap | Query atoms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in best_variants(payload['aggregate'], limit=12):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['mean_query_atom_count']:.2f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Dataset Best Variants',
        '',
    ])
    for dataset_payload in payload['datasets']:
        lines.extend([
            f"### {dataset_payload['dataset']}",
            '',
            '| Variant | Pair success | Baseline success | Fixed | Regressed | '
            'Top95 overlap |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_variants(dataset_payload['variants'], limit=5):
            lines.append(
                f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
                f"{row['baseline_pair_success_share']:.6f} | "
                f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
                f"{row['mean_top95_overlap']:.6f} |"
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    variant_rows = variants(args)
    dataset_payloads = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            dataset_payloads.append(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
                variant_rows=variant_rows,
            ))
    payload = {
        'aggregate': aggregate(dataset_payloads, variant_rows=variant_rows),
        'config': {
            'append_counts': list(parse_ints(args.append_counts)),
            'corpus_source_size': args.corpus_source_size,
            'doc_atom_head': args.doc_atom_head,
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_pairs_per_query': args.max_pairs_per_query,
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': dataset_payloads,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm703_expanded_budget_native_feasibility_v1',
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm703_summary.json'
    output_md = args.output_md or args.output_root / 'm703_report.md'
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
