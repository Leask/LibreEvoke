#!/usr/bin/env python3
"""Test budgeted set-selection upper bounds for expanded atom interfaces.

M703 showed raw expanded append is too weak and unsafe. M704 tests whether a
label-aware dense-boundary selector can produce a stronger native movement
signal before we train a real selector.
"""

from __future__ import annotations

import argparse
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

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m700_dense_boundary_atom_admission import target_and_risk_atoms
from audit_m703_expanded_budget_native_feasibility import add_variant_counts
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import native_rows_to_feature_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import summarize
from audit_m703_expanded_budget_native_feasibility import top_overlap
from audit_m695_corpus_positive_source import corpus_source_pools
from audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m685_boundary_proposal_delta_compiler import boundary_row
from train_m685_boundary_proposal_delta_compiler import proposal_pool
from train_m686_atom_delta_compiler import atom_candidate_rows
from train_m686_atom_delta_compiler import query_atom_map
from train_m686_atom_delta_compiler import query_map_for_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m704_budgeted_set_selection_feasibility_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    impact_source: str
    mode: str
    name: str
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M704 budgeted atom set-selection feasibility.',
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
    parser.add_argument('--budgets', default='48,96,192,384')
    parser.add_argument('--scales', default='0.01,0.02,0.05,0.1')
    parser.add_argument('--modes', default='target_delta,safe_fill_delta')
    parser.add_argument('--impact-sources', default='candidate,target')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for mode in parse_csv(args.modes):
        for impact_source in parse_csv(args.impact_sources):
            for budget in parse_ints(args.budgets):
                for scale in parse_floats(args.scales):
                    result.append(Variant(
                        budget=budget,
                        impact_source=impact_source,
                        mode=mode,
                        name=(
                            f'{mode}_{impact_source}_b{budget}_s{scale:g}'
                        ),
                        scale=scale,
                    ))
    return result


def target_atom_impacts(
    *,
    args: argparse.Namespace,
    doc_atoms: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[int, float]:
    impacts: dict[int, float] = defaultdict(float)
    selected = rows[:args.max_pairs_per_query]
    for row in selected:
        positive = doc_atoms.get(str(row['positive_doc_id']))
        if positive:
            for atom_id, impact in top_doc_pairs(
                positive,
                append_count=args.target_doc_atom_head,
            ):
                impacts[int(atom_id)] += float(impact)
        negative = doc_atoms.get(str(row['negative_doc_id']))
        if negative:
            for atom_id, impact in top_doc_pairs(
                negative,
                append_count=args.target_doc_atom_head,
            ):
                impacts[int(atom_id)] -= 0.5 * float(impact)
    return dict(impacts)


def row_abs_vote(row: dict[str, Any]) -> float:
    features = row.get('features') or {}
    return float(features.get('abs_vote_sum') or 0.0)


def select_rows(
    *,
    candidate_rows: list[dict[str, Any]],
    negative_only_atoms: set[int],
    target_atoms: set[int],
    variant: Variant,
) -> list[dict[str, Any]]:
    if variant.mode == 'target_delta':
        rows = [
            row for row in candidate_rows
            if int(row['atom_id']) in target_atoms
        ]
        rows.sort(key=lambda row: (-row_abs_vote(row), int(row['atom_id'])))
        return rows[:variant.budget]
    if variant.mode == 'safe_fill_delta':
        rows = list(candidate_rows)
        rows.sort(key=lambda row: (
            int(row['atom_id']) not in target_atoms,
            int(row['atom_id']) in negative_only_atoms,
            -row_abs_vote(row),
            int(row['atom_id']),
        ))
        return rows[:variant.budget]
    raise ValueError(f'unknown selector mode: {variant.mode}')


def apply_selected_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected_rows: list[dict[str, Any]],
    target_impacts: dict[int, float],
    variant: Variant,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    for row in selected_rows:
        atom_id = int(row['atom_id'])
        if variant.impact_source == 'target':
            impact = target_impacts.get(atom_id)
            if impact is None:
                continue
        elif variant.impact_source == 'candidate':
            impact = float(row.get('impact') or 0.0)
        else:
            raise ValueError(f'unknown impact source: {variant.impact_source}')
        weights[atom_id] = weights.get(atom_id, 0.0) + variant.scale * impact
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


def add_label_counts(
    counter: Counter[str],
    *,
    mode: str,
    negative_only_atoms: set[int],
    selected_rows: list[dict[str, Any]],
    target_atoms: set[int],
) -> None:
    selected = {int(row['atom_id']) for row in selected_rows}
    prefix = f'{mode}.'
    counter[prefix + 'selected_atoms'] += len(selected)
    counter[prefix + 'selected_negative_only'] += len(selected & negative_only_atoms)
    counter[prefix + 'selected_target_atoms'] += len(selected & target_atoms)
    counter[prefix + 'target_atoms'] += len(target_atoms)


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
        doc_ids_to_load.update(str(row['positive_doc_id']) for row in dense_rows)
        doc_ids_to_load.update(str(row['negative_doc_id']) for row in dense_rows)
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
        target_atoms, negative_only_atoms, _shared = target_and_risk_atoms(
            args=args,
            doc_atoms=doc_atoms,
            rows=dense_rows,
        )
        if not target_atoms:
            continue
        target_impacts = target_atom_impacts(
            args=args,
            doc_atoms=doc_atoms,
            rows=dense_rows,
        )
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
            selected_rows = select_rows(
                candidate_rows=candidate_rows,
                negative_only_atoms=negative_only_atoms,
                target_atoms=target_atoms,
                variant=variant,
            )
            generated = apply_selected_atoms(
                args=args,
                query=query,
                selected_rows=selected_rows,
                target_impacts=target_impacts,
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
            add_label_counts(
                counter,
                mode=variant.name,
                negative_only_atoms=negative_only_atoms,
                selected_rows=selected_rows,
                target_atoms=target_atoms,
            )
    return {
        'dataset': dataset,
        'variants': {
            variant.name: summarize_with_labels(counter, variant.name)
            for variant in variant_rows
        },
    }


def summarize_with_labels(counter: Counter[str], mode: str) -> dict[str, Any]:
    row = summarize(counter, mode)
    prefix = f'{mode}.'
    selected = int(counter[prefix + 'selected_atoms'])
    row['selected_negative_only_share'] = share(
        counter[prefix + 'selected_negative_only'],
        selected,
    )
    row['selected_target_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        selected,
    )
    row['target_visibility_share'] = share(
        counter[prefix + 'selected_target_atoms'],
        counter[prefix + 'target_atoms'],
    )
    return row


def aggregate(
    dataset_payloads: list[dict[str, Any]],
    *,
    variant_rows: list[Variant],
) -> dict[str, Any]:
    counter: Counter[str] = Counter()
    label_sums: Counter[str] = Counter()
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
            selected = row['selected_target_share']
            risk = row['selected_negative_only_share']
            visibility = row['target_visibility_share']
            label_sums[prefix + 'selected_target_share'] += (
                selected * row['queries']
            )
            label_sums[prefix + 'selected_negative_only_share'] += (
                risk * row['queries']
            )
            label_sums[prefix + 'target_visibility_share'] += (
                visibility * row['queries']
            )
    result = {}
    for variant in variant_rows:
        row = summarize(counter, variant.name)
        queries = max(1, int(row['queries']))
        prefix = f'{variant.name}.'
        row['selected_negative_only_share'] = (
            label_sums[prefix + 'selected_negative_only_share'] / queries
        )
        row['selected_target_share'] = (
            label_sums[prefix + 'selected_target_share'] / queries
        )
        row['target_visibility_share'] = (
            label_sums[prefix + 'target_visibility_share'] / queries
        )
        result[variant.name] = row
    return result


def min_dataset_top95(payload: dict[str, Any], name: str) -> float:
    values = [
        float(dataset_payload['variants'][name]['mean_top95_overlap'])
        for dataset_payload in payload['datasets']
    ]
    return min(values) if values else 0.0


def gate_passing_variants(
    payload: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    aggregate_rows = payload['aggregate']
    passed = []
    for name, row in best_variants(aggregate_rows, limit=len(aggregate_rows)):
        baseline = float(row['baseline_pair_success_share'])
        variant = float(row['variant_pair_success_share'])
        lift = variant - baseline
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        min_top95 = min_dataset_top95(payload, name)
        if (
            lift >= 0.01
            and fixed >= 2 * max(1, regressed)
            and top95 >= 0.95
            and min_top95 >= 0.95
        ):
            passed.append((name, row))
    return passed


def interpretation(payload: dict[str, Any]) -> str:
    ranked = best_variants(payload['aggregate'], limit=len(payload['aggregate']))
    gated = gate_passing_variants(payload)
    best_name, best = (gated or ranked)[0]
    baseline = float(best['baseline_pair_success_share'])
    variant = float(best['variant_pair_success_share'])
    lift = variant - baseline
    fixed = int(best['fixed_pairs'])
    regressed = int(best['regressed_pairs'])
    top95 = float(best['mean_top95_overlap'])
    if lift >= 0.01 and fixed >= 2 * max(1, regressed) and top95 >= 0.95:
        return (
            f'M704 validates budgeted set selection: {best_name} raises pair '
            f'success {baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}, min-dataset top95 '
            f'{min_dataset_top95(payload, best_name):.6f}. Train a selector '
            'to approximate this oracle next.'
        )
    if lift > 0.0:
        return (
            f'M704 gives only weak set-selection movement: {best_name} raises '
            f'pair success {baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}. This is not enough for '
            'compiler training.'
        )
    return (
        f'M704 does not improve native pair success. Best {best_name} has '
        f'{variant:.6f} vs baseline {baseline:.6f}. The selected target atoms '
        'do not translate into useful native score movement.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M704 Budgeted Set-Selection Feasibility',
        '',
        (
            'M704 tests a label-aware dense-boundary set-selection upper bound '
            'over the expanded interface. It still uses no qrels, BM25 '
            'objective, reranker, or learned gate.'
        ),
        '',
        '## Aggregate Best Variants',
        '',
        '| Variant | Pair success | Baseline success | Fixed | Regressed | '
        'Top95 | Target visibility | Negative-only selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in best_variants(payload['aggregate'], limit=14):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    gated = gate_passing_variants(payload)
    lines.extend([
        '',
        '## Gate-Passing Variants',
        '',
        '| Variant | Pair success | Baseline success | Fixed | Regressed | '
        'Top95 | Min dataset Top95 | Target visibility | Negative-only selected |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in gated[:14]:
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{min_dataset_top95(payload, name):.6f} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    if not gated:
        lines.append('| _none_ | - | - | - | - | - | - | - | - |')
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
            'Top95 |',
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
            'budgets': list(parse_ints(args.budgets)),
            'corpus_source_size': args.corpus_source_size,
            'doc_atom_head': args.doc_atom_head,
            'impact_sources': parse_csv(args.impact_sources),
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_pairs_per_query': args.max_pairs_per_query,
            'modes': parse_csv(args.modes),
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': dataset_payloads,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm704_budgeted_set_selection_feasibility_v1',
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm704_summary.json'
    output_md = args.output_md or args.output_root / 'm704_report.md'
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
