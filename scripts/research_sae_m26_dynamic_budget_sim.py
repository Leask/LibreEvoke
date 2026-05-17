#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from research_sae_common import tokenize, write_json
from research_sae_milestone2_deep_fusion import (
    QueryAtoms,
    Rankings,
    base_query_atoms,
    evaluate_run,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    COMPACT_MAGIC,
    EvidencePayload,
    MAGIC,
    build_payload,
    build_rows_for_dataset,
    limit_bundle_queries,
    prune_doc_rows,
)


DEFAULT_OUTPUT_DIR = (
    Path('results') / 'sae' / 'm26' / 'dynamic-budget-sim'
)
DEFAULT_DATA_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
)
DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run post-hoc adaptive query/doc/head budget simulation over '
            'existing evidence-atom artifacts. This does not train a model.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='shared_sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--query-budgets', default='32,48,64,80,96,128')
    parser.add_argument('--doc-budgets', default='64,80,88,96,128,160')
    parser.add_argument('--head-sizes', default='8,12,16,24')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--fixed-sweep',
        action='store_true',
        help='Also evaluate every fixed query/doc/head combination.',
    )
    parser.add_argument('--fanout-cap', type=int, default=900)
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def pick(values: list[int], index: int) -> int:
    return values[min(max(index, 0), len(values) - 1)]


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[min(len(ordered) - 1, max(0, index))]


def query_entropy(query_atoms: QueryAtoms) -> float:
    values = [abs(float(value)) for value in query_atoms.values() if value != 0.0]
    total = sum(values)
    if total <= 0.0:
        return 0.0
    return -sum((value / total) * math.log(value / total) for value in values)


def top_mass_ratio(query_atoms: QueryAtoms) -> float:
    values = sorted(
        (abs(float(value)) for value in query_atoms.values() if value != 0.0),
        reverse=True,
    )
    total = sum(values)
    if total <= 0.0:
        return 0.0
    return values[0] / total


def clip_query_atoms(query_atoms: QueryAtoms, budget: int) -> QueryAtoms:
    if budget <= 0 or len(query_atoms) <= budget:
        return dict(query_atoms)
    selected = sorted(
        query_atoms.items(),
        key=lambda item: (-abs(float(item[1])), item[0]),
    )[:budget]
    return {
        atom: float(weight)
        for atom, weight in selected
        if weight != 0.0
    }


def predicted_postings(
    *,
    payload: EvidencePayload,
    query_atoms: QueryAtoms,
    budget: int,
) -> int:
    atom_to_ord = payload.atom_to_ord
    total = 0
    for atom in clip_query_atoms(query_atoms, budget):
        atom_ord = atom_to_ord.get(atom)
        if atom_ord is None:
            continue
        total += payload.head_starts[atom_ord + 1] - payload.head_starts[atom_ord]
    return total


def choose_complexity_policy(
    *,
    query_text: str,
    query_atoms: QueryAtoms,
    query_budgets: list[int],
    doc_budgets: list[int],
    head_sizes: list[int],
) -> tuple[int, int, int]:
    token_count = len(tokenize(query_text))
    entropy = query_entropy(query_atoms)
    top_mass = top_mass_ratio(query_atoms)
    complexity = 0
    complexity += 1 if token_count >= 8 else 0
    complexity += 1 if entropy >= 3.0 else 0
    complexity += 1 if top_mass <= 0.35 else 0

    if complexity <= 0:
        return pick(query_budgets, 0), pick(doc_budgets, 1), pick(head_sizes, 0)
    if complexity == 1:
        return pick(query_budgets, 2), pick(doc_budgets, 3), pick(head_sizes, 1)
    return pick(query_budgets, 4), pick(doc_budgets, -2), pick(head_sizes, 2)


def choose_fanout_policy(
    *,
    reference_payload: EvidencePayload,
    query_atoms: QueryAtoms,
    fanout_cap: int,
    query_budgets: list[int],
    doc_budgets: list[int],
    head_sizes: list[int],
) -> tuple[int, int, int]:
    selected = query_budgets[0]
    for budget in query_budgets:
        if predicted_postings(
            payload=reference_payload,
            query_atoms=query_atoms,
            budget=budget,
        ) <= fanout_cap:
            selected = budget
        else:
            break
    if selected <= pick(query_budgets, 1):
        return selected, pick(doc_budgets, 1), pick(head_sizes, 0)
    if selected <= pick(query_budgets, 3):
        return selected, pick(doc_budgets, 3), pick(head_sizes, 1)
    return selected, pick(doc_budgets, -2), pick(head_sizes, 2)


def run_policy_queries(
    *,
    bundle: Any,
    payloads: dict[tuple[int, int], EvidencePayload],
    policy_name: str,
    query_budgets: list[int],
    doc_budgets: list[int],
    head_sizes: list[int],
    top_k: int,
    fanout_cap: int,
    fixed: tuple[int, int, int] | None = None,
) -> tuple[Rankings, dict[str, float], dict[str, Any]]:
    rankings: Rankings = {}
    counters: dict[str, list[float]] = defaultdict(list)
    reference_payload = payloads[(head_sizes[2], doc_budgets[-2])]

    for query in bundle.queries:
        raw_atoms = base_query_atoms(bundle, query)
        if fixed is not None:
            query_budget, doc_budget, head_size = fixed
        elif policy_name == 'adaptive_complexity':
            query_budget, doc_budget, head_size = choose_complexity_policy(
                query_text=query.text,
                query_atoms=raw_atoms,
                query_budgets=query_budgets,
                doc_budgets=doc_budgets,
                head_sizes=head_sizes,
            )
        elif policy_name == 'adaptive_fanout':
            query_budget, doc_budget, head_size = choose_fanout_policy(
                reference_payload=reference_payload,
                query_atoms=raw_atoms,
                fanout_cap=fanout_cap,
                query_budgets=query_budgets,
                doc_budgets=doc_budgets,
                head_sizes=head_sizes,
            )
        else:
            raise ValueError(f'unknown policy: {policy_name}')

        payload = payloads[(head_size, doc_budget)]
        query_atoms = clip_query_atoms(raw_atoms, query_budget)
        ranking, query_counters = payload.query(query_atoms, top_k=top_k)
        rankings[query.record_id] = ranking
        counters['query_budget'].append(float(query_budget))
        counters['doc_budget'].append(float(doc_budget))
        counters['head_size'].append(float(head_size))
        counters['query_entropy'].append(query_entropy(raw_atoms))
        counters['top_mass_ratio'].append(top_mass_ratio(raw_atoms))
        counters['token_count'].append(float(len(tokenize(query.text))))
        counters['predicted_postings'].append(float(
            predicted_postings(
                payload=payload,
                query_atoms=query_atoms,
                budget=query_budget,
            )
        ))
        for key, value in query_counters.items():
            counters[key].append(float(value))

    performance = {
        f'mean_{key}': mean(values)
        for key, values in sorted(counters.items())
    }
    performance.update({
        f'p95_{key}': percentile(values, 95.0)
        for key, values in sorted(counters.items())
    })
    return rankings, performance, {'queries': len(bundle.queries)}


def build_payload_grid(
    *,
    rows: Any,
    doc_ids: list[str],
    head_sizes: list[int],
    doc_budgets: list[int],
) -> dict[tuple[int, int], EvidencePayload]:
    payloads: dict[tuple[int, int], EvidencePayload] = {}
    for head_size in head_sizes:
        for doc_budget in doc_budgets:
            payloads[(head_size, doc_budget)] = build_payload(
                rows=prune_doc_rows(rows, doc_budget),
                candidate_rows=rows,
                doc_ids=doc_ids,
                head_size=head_size,
                doc_row_budget=doc_budget,
                magic=COMPACT_MAGIC if doc_budget > 0 else MAGIC,
            )
    return payloads


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    bundle, rows, config = build_rows_for_dataset(dataset, args)
    query_bundle = limit_bundle_queries(bundle, args.max_queries)
    query_budgets = sorted(parse_int_csv(args.query_budgets))
    doc_budgets = sorted(parse_int_csv(args.doc_budgets))
    head_sizes = sorted(parse_int_csv(args.head_sizes))
    payloads = build_payload_grid(
        rows=rows,
        doc_ids=bundle.doc_ids,
        head_sizes=head_sizes,
        doc_budgets=doc_budgets,
    )

    runs: dict[str, Any] = {}
    policy_specs: list[tuple[str, tuple[int, int, int] | None]] = [
        ('adaptive_complexity', None),
        ('adaptive_fanout', None),
    ]
    guardrails = [
        (96, 128, 16),
        (64, 96, 12),
        (32, 80, 8),
    ]
    for query_budget, doc_budget, head_size in guardrails:
        if (
            query_budget in query_budgets
            and doc_budget in doc_budgets
            and head_size in head_sizes
        ):
            policy_specs.append((
                f'fixed_q{query_budget}_d{doc_budget}_h{head_size}',
                (query_budget, doc_budget, head_size),
            ))
    if args.fixed_sweep:
        for query_budget in query_budgets:
            for doc_budget in doc_budgets:
                for head_size in head_sizes:
                    policy_specs.append((
                        f'fixed_q{query_budget}_d{doc_budget}_h{head_size}',
                        (query_budget, doc_budget, head_size),
                    ))

    for policy_name, fixed in policy_specs:
        rankings, performance, profile = run_policy_queries(
            bundle=query_bundle,
            payloads=payloads,
            policy_name=policy_name,
            query_budgets=query_budgets,
            doc_budgets=doc_budgets,
            head_sizes=head_sizes,
            top_k=args.top_k,
            fanout_cap=args.fanout_cap,
            fixed=fixed,
        )
        evaluated = evaluate_run(
            bundle=query_bundle,
            rankings=rankings,
            performance=performance,
            top_k=args.top_k,
        )
        runs[policy_name] = {
            'metrics': evaluated.metrics,
            'performance': evaluated.performance,
            'profile': profile,
        }

    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(query_bundle.queries),
            **config,
        },
        'runs': runs,
    }


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result['runs']
    })
    summary: dict[str, Any] = {}
    for name in names:
        metric_rows: dict[str, list[float]] = defaultdict(list)
        perf_rows: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['runs'].get(name)
            if row is None:
                continue
            for key, value in row['metrics'].items():
                metric_rows[key].append(float(value))
            for key, value in row['performance'].items():
                perf_rows[key].append(float(value))
        summary[name] = {
            'metrics': {
                key: mean(values)
                for key, values in sorted(metric_rows.items())
            },
            'performance': {
                key: mean(values)
                for key, values in sorted(perf_rows.items())
            },
        }
    return summary


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M26 Dynamic Budget Simulation Report',
        '',
        'This is a post-hoc simulation only. It does not train a model.',
        '',
        '## Configuration',
        '',
        f"- `data_root`: `{payload['config']['data_root']}`",
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `query_budgets`: `{payload['config']['query_budgets']}`",
        f"- `doc_budgets`: `{payload['config']['doc_budgets']}`",
        f"- `head_sizes`: `{payload['config']['head_sizes']}`",
        f"- `fixed_sweep`: `{payload['config']['fixed_sweep']}`",
        '',
        '## Mean Quality And Cost',
        '',
        '| Run | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Query budget | Doc budget | Head | Postings | Candidates | Rerank terms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['summary'].items():
        metrics = row['metrics']
        perf = row['performance']
        lines.append(
            f'| `{name}` | '
            f"{format_float(metrics.get('recall_at_100', 0.0))} | "
            f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
            f"{format_float(metrics.get('ndcg_at_10', 0.0))} | "
            f"{format_float(metrics.get('map_at_100', 0.0))} | "
            f"{format_float(perf.get('mean_query_budget', 0.0))} | "
            f"{format_float(perf.get('mean_doc_budget', 0.0))} | "
            f"{format_float(perf.get('mean_head_size', 0.0))} | "
            f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(perf.get('mean_rerank_doc_terms', 0.0))} |"
        )

    lines.extend(['', '## Dataset Details', ''])
    for dataset, result in payload['results'].items():
        lines.extend([
            f'### `{dataset}`',
            '',
            '| Run | Recall@100 | MRR@20 | Candidates | Rerank terms |',
            '| --- | ---: | ---: | ---: | ---: |',
        ])
        for name, row in sorted(result['runs'].items()):
            lines.append(
                f'| `{name}` | '
                f"{format_float(row['metrics'].get('recall_at_100', 0.0))} | "
                f"{format_float(row['metrics'].get('mrr_at_20', 0.0))} | "
                f"{format_float(row['performance'].get('mean_candidate_docs', 0.0))} | "
                f"{format_float(row['performance'].get('mean_rerank_doc_terms', 0.0))} |"
            )
        lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] M26 dynamic budget simulation start', flush=True)
        results[dataset] = run_dataset(dataset, args)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'query_budgets': args.query_budgets,
            'doc_budgets': args.doc_budgets,
            'head_sizes': args.head_sizes,
            'max_queries': args.max_queries,
            'fixed_sweep': args.fixed_sweep,
            'fanout_cap': args.fanout_cap,
        },
        'results': results,
        'summary': summarize(results),
    }
    write_json(args.output_dir / 'm26_dynamic_budget_sim.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M26 dynamic budget simulation -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
