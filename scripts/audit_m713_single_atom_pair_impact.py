#!/usr/bin/env python3
"""Audit single-atom native pair impact for dense-boundary recovery.

M710-M712 showed that dense-boundary target atoms are visible but hard to
compress into the current b384 query budget. M713 asks a more direct question:
if we add or boost one candidate atom at a time, is its native scorer impact
separable into useful vs harmful movement?

This is intentionally not a training run. It is a bounded first-stage audit:
no BM25, no reranker, no qrels loss, no learned gate.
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

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m686_atom_delta_compiler import query_atom_map
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m713_single_atom_pair_impact_v1')
GROUPS = (
    'missed_target',
    'captured_target',
    'selected_non_target',
    'head_other',
    'all',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M713 single-atom native pair impact.',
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
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--capture-budget', type=int, default=384)
    parser.add_argument('--head-sample', type=int, default=24)
    parser.add_argument('--captured-target-sample', type=int, default=8)
    parser.add_argument('--missed-target-sample', type=int, default=24)
    parser.add_argument('--non-target-sample', type=int, default=24)
    parser.add_argument('--max-atoms-per-query', type=int, default=48)
    parser.add_argument('--scale', type=float, default=0.02)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def collect_entries(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    for dataset in sorted(rows_by_dataset):
        entries.extend(collect_dataset(
            conn,
            args=args,
            dataset=dataset,
            rows_by_query=rows_by_dataset[dataset],
        ))
    return entries


def single_atom_query(
    *,
    args: argparse.Namespace,
    atom_id: int,
    impact: float,
    query: QueryAtoms,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    weights[atom_id] = weights.get(atom_id, 0.0) + args.scale * impact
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
        atom_ids=[atom for atom, _impact in ordered],
        atom_impacts=[value for _atom, value in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def take_rows(
    rows: list[tuple[int, dict[str, Any]]],
    count: int,
) -> list[tuple[int, dict[str, Any]]]:
    if count <= 0:
        return []
    return rows[:count]


def sampled_atoms(
    entry: QueryEntry,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    ranked_rows = list(enumerate(entry.candidate_rows, start=1))
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)

    captured_target = []
    missed_target = []
    selected_non_target = []
    head_other = []
    for rank, row in ranked_rows:
        atom_id = int(row['atom_id'])
        is_target = atom_id in target_atoms
        if is_target and rank <= args.capture_budget:
            captured_target.append((rank, row))
        elif is_target:
            missed_target.append((rank, row))
        elif rank <= args.capture_budget:
            selected_non_target.append((rank, row))
        if rank <= args.head_sample:
            head_other.append((rank, row))

    choices: list[tuple[str, int, dict[str, Any]]] = []
    choices.extend(
        ('missed_target', rank, row)
        for rank, row in take_rows(missed_target, args.missed_target_sample)
    )
    choices.extend(
        ('captured_target', rank, row)
        for rank, row in take_rows(captured_target, args.captured_target_sample)
    )
    choices.extend(
        ('selected_non_target', rank, row)
        for rank, row in take_rows(selected_non_target, args.non_target_sample)
    )
    choices.extend(
        ('head_other', rank, row)
        for rank, row in take_rows(head_other, args.head_sample)
    )

    samples = []
    seen = set()
    for group, rank, row in choices:
        atom_id = int(row['atom_id'])
        if atom_id in seen:
            continue
        seen.add(atom_id)
        samples.append({
            'atom_id': atom_id,
            'group': group,
            'impact': float(row.get('impact') or 0.0),
            'is_negative_only': atom_id in negative_only,
            'is_target': atom_id in target_atoms,
            'rank': rank,
        })
        if len(samples) >= args.max_atoms_per_query:
            break
    return samples


def atom_outcome(pair_counts: Counter[str]) -> str:
    fixed = int(pair_counts['fixed_pairs'])
    regressed = int(pair_counts['regressed_pairs'])
    if fixed > regressed:
        return 'useful'
    if regressed > fixed:
        return 'harmful'
    return 'neutral'


def add_counts(
    counter: Counter[str],
    *,
    atom: dict[str, Any],
    outcome: str,
    pair_counts: Counter[str],
    top95: float,
    top100: float,
    top256: float,
) -> None:
    counter['tested_atoms'] += 1
    counter[f'{outcome}_atoms'] += 1
    counter['target_atoms'] += int(atom['is_target'])
    counter['negative_only_atoms'] += int(atom['is_negative_only'])
    counter['rank_sum'] += float(atom['rank'])
    counter['abs_impact_sum'] += abs(float(atom['impact']))
    counter['top95_overlap_sum'] += top95
    counter['top100_overlap_sum'] += top100
    counter['top256_overlap_sum'] += top256
    for key, value in pair_counts.items():
        counter[key] += value


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    tested = int(counter['tested_atoms'])
    pairs = int(counter['pairs'])
    return {
        'baseline_pair_success_share': share(
            counter['baseline_success'],
            pairs,
        ),
        'fixed_pair_share': share(counter['fixed_pairs'], pairs),
        'fixed_pairs': int(counter['fixed_pairs']),
        'harmful_atom_share': share(counter['harmful_atoms'], tested),
        'harmful_atoms': int(counter['harmful_atoms']),
        'mean_abs_impact': share(counter['abs_impact_sum'], tested),
        'mean_positive_rank_delta': share(
            counter['positive_rank_delta_sum'],
            pairs,
        ),
        'mean_rank': share(counter['rank_sum'], tested),
        'mean_score_margin_delta': share(
            counter['score_margin_delta_sum'],
            pairs,
        ),
        'mean_top95_overlap': share(counter['top95_overlap_sum'], tested),
        'mean_top100_overlap': share(counter['top100_overlap_sum'], tested),
        'mean_top256_overlap': share(counter['top256_overlap_sum'], tested),
        'negative_only_share': share(counter['negative_only_atoms'], tested),
        'neutral_atom_share': share(counter['neutral_atoms'], tested),
        'neutral_atoms': int(counter['neutral_atoms']),
        'pair_count': pairs,
        'regressed_pair_share': share(counter['regressed_pairs'], pairs),
        'regressed_pairs': int(counter['regressed_pairs']),
        'target_share': share(counter['target_atoms'], tested),
        'tested_atoms': tested,
        'useful_atom_share': share(counter['useful_atoms'], tested),
        'useful_atoms': int(counter['useful_atoms']),
        'variant_pair_success_share': share(
            counter['variant_success'],
            pairs,
        ),
    }


def evaluate_entry(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map: list[str],
    entry: QueryEntry,
    eval_args: argparse.Namespace,
    counters: dict[str, dict[str, Counter[str]]],
) -> None:
    baseline_docs = entry.baseline_docs
    for atom in sampled_atoms(entry, args):
        generated = single_atom_query(
            args=args,
            atom_id=int(atom['atom_id']),
            impact=float(atom['impact']),
            query=entry.query,
        )
        variant_rows = native_ranked_rows(
            conn,
            doc_ord_map=doc_ord_map,
            eval_args=eval_args,
            query=generated,
        )
        variant_docs = [doc_id for doc_id, _score in variant_rows]
        variant_ranks, variant_scores = ranking_maps(variant_rows)
        pair_counts = pair_counts_for_rows(
            baseline_ranks=entry.baseline_ranks,
            baseline_scores=entry.baseline_scores,
            rows=entry.dense_rows,
            variant_ranks=variant_ranks,
            variant_scores=variant_scores,
        )
        outcome = atom_outcome(pair_counts)
        surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
        surfaces.append('dataset:' + entry.dataset)
        for surface in surfaces:
            for group in (str(atom['group']), 'all'):
                add_counts(
                    counters[surface][group],
                    atom=atom,
                    outcome=outcome,
                    pair_counts=pair_counts,
                    top95=top_overlap(baseline_docs, variant_docs, 95),
                    top100=top_overlap(baseline_docs, variant_docs, 100),
                    top256=top_overlap(baseline_docs, variant_docs, 256),
                )


def summarize_surface(
    counters: dict[str, Counter[str]],
) -> dict[str, dict[str, Any]]:
    return {
        group: summarize_counter(counters[group])
        for group in GROUPS
    }


def interpret(payload: dict[str, Any]) -> str:
    missed = payload['surfaces']['eval']['missed_target']
    selected = payload['surfaces']['eval']['selected_non_target']
    missed_useful = float(missed['useful_atom_share'])
    missed_harmful = float(missed['harmful_atom_share'])
    selected_useful = float(selected['useful_atom_share'])
    fixed = int(missed['fixed_pairs'])
    regressed = int(missed['regressed_pairs'])
    top95 = float(missed['mean_top95_overlap'])
    if missed_useful > selected_useful and fixed > regressed and top95 >= 0.95:
        return (
            'M713 finds a separable single-atom signal: missed target atoms '
            f'are more useful than selected non-targets '
            f'({missed_useful:.6f} vs {selected_useful:.6f}), with '
            f'fixed/regressed {fixed}/{regressed} and top95 {top95:.6f}. '
            'Proceed to a pair-impact selector, but keep dense-overlap gates.'
        )
    if fixed > regressed:
        return (
            'M713 finds weak missed-target movement, but it is not cleanly '
            f'separable enough yet: useful share {missed_useful:.6f}, '
            f'harmful share {missed_harmful:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}. The next step should '
            'improve labels/features before scaling training.'
        )
    return (
        'M713 does not find a reliable single-atom pair-impact signal for '
        f'missed targets: useful share {missed_useful:.6f}, harmful share '
        f'{missed_harmful:.6f}, fixed/regressed {fixed}/{regressed}, top95 '
        f'{top95:.6f}. Larger training is not justified from this interface.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    with psycopg.connect(args.dsn) as conn:
        entries = collect_entries(conn, args)
        eval_args_by_dataset: dict[str, argparse.Namespace] = {}
        doc_ord_by_dataset: dict[str, list[str]] = {}
        for entry in entries:
            if entry.dataset not in eval_args_by_dataset:
                eval_args = build_eval_args(
                    args,
                    dataset=entry.dataset,
                    preserve_top_k=args.preserve_top_k,
                )
                eval_args_by_dataset[entry.dataset] = eval_args
                doc_ord_by_dataset[entry.dataset] = load_doc_ord_map(
                    conn,
                    eval_args.doc_atom_table,
                )
            evaluate_entry(
                conn,
                args=args,
                doc_ord_map=doc_ord_by_dataset[entry.dataset],
                entry=entry,
                eval_args=eval_args_by_dataset[entry.dataset],
                counters=counters,
            )

    surface_names = ['eval', 'train', 'all']
    surfaces = {
        surface: summarize_surface(counters[surface])
        for surface in surface_names
    }
    datasets = {}
    for surface in sorted(counters):
        if surface.startswith('dataset:'):
            datasets[surface[8:]] = summarize_surface(counters[surface])
    payload = {
        'config': {
            'capture_budget': args.capture_budget,
            'datasets': parse_csv(args.datasets),
            'head_sample': args.head_sample,
            'limit_queries': args.limit_queries,
            'max_atoms_per_query': args.max_atoms_per_query,
            'max_atom_candidates_per_query': args.max_atom_candidates_per_query,
            'max_pairs_per_query': args.max_pairs_per_query,
            'scale': args.scale,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm713_single_atom_pair_impact_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def render_group_table(lines: list[str], rows: dict[str, Any]) -> None:
    lines.extend([
        '| Group | Tested | Useful | Harmful | Fixed | Regressed | '
        'Pair success | Top95 | Mean rank | Target share |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for group in GROUPS:
        row = rows[group]
        lines.append(
            f"| `{group}` | {row['tested_atoms']} | "
            f"{row['useful_atom_share']:.6f} | "
            f"{row['harmful_atom_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['variant_pair_success_share']:.6f} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['mean_rank']:.2f} | {row['target_share']:.6f} |"
        )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M713 Single-Atom Pair-Impact Audit',
        '',
        (
            'M713 tests whether individual candidate atoms have separable '
            'native scorer impact on dense-boundary pairs. It is a bounded '
            'first-stage audit: no BM25, no reranker, no qrels loss, and no '
            'learned gate.'
        ),
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
        ])
        render_group_table(lines, payload['surfaces'][surface])
        lines.append('')
    lines.extend([
        '## Dataset Eval Surfaces',
        '',
    ])
    for dataset, rows in sorted(payload['datasets'].items()):
        lines.extend([
            f'### {dataset}',
            '',
        ])
        render_group_table(lines, rows)
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm713_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm713_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
