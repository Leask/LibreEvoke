#!/usr/bin/env python3
"""M1200 candidate-boundary guard for consensus atom proposal.

M1199 found a rank-stable consensus atom proposal that fixes much of the hard
row top100 damage, but it still loses CUB on scidocs.  M1200 tests a
candidate-k overlap guard: if the generated query changes the top1000
candidate set too much, skip the delta and keep the baseline query.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1199_consensus_atom_proposal_smoke import context_variants
from audit_m1199_consensus_atom_proposal_smoke import docs_and_rows_for_atom_variant
from audit_m1199_consensus_atom_proposal_smoke import proposal_variants
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import summarize_query_rows
from audit_m676_generated_posting_delta_feasibility import top_overlap
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1200_candidate_boundary_guard_v1')
FOCUS_DATASETS = ('cqadupstack', 'scidocs', 'webis-touche2020')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Candidate-k overlap guard for M1199 consensus proposal.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--focus-datasets', default=','.join(FOCUS_DATASETS))
    parser.add_argument('--guard-thresholds', default='0.98,0.99,0.995,0.999')
    parser.add_argument('--proposal-name', default='consensus2_mean_s0.10')
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(',') if item.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def selected_variant(name: str) -> Any:
    for variant in proposal_variants():
        if variant.name == name:
            return variant
    raise ValueError(f'unknown proposal: {name}')


def query_row(
    *,
    applied: bool,
    candidate_docs: list[str],
    candidate_metrics: dict[str, float],
    overlap1000: float,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    return {
        'event_count': 0,
        'gate_take': 1.0 if applied else 0.0,
        'metrics': candidate_metrics,
        'query_id': query_id,
        'target_hit_at_100': 0.0,
        'top1000_overlap': overlap1000,
        'top95_overlap': top_overlap(candidate_docs, candidate_docs, 95),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_query_rows(rows)
    summary['gate_take_rate'] = mean([
        float(row['gate_take']) for row in rows
    ])
    summary['mean_top1000_overlap'] = mean([
        float(row['top1000_overlap']) for row in rows
    ])
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
    thresholds: list[float],
) -> dict[str, Any]:
    variant = selected_variant(args.proposal_name)
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=context_variants(),
    )
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    rows_by_source: dict[str, list[dict[str, Any]]] = {
        'baseline': [],
        args.proposal_name: [],
        **{f'guard_t{threshold:g}': [] for threshold in thresholds},
    }
    for query_id, context in prepared['contexts'].items():
        baseline_docs = context['baseline_docs']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        candidate_docs, _candidate_rows, _query = docs_and_rows_for_atom_variant(
            conn,
            args=args,
            context=context,
            doc_atoms=doc_atoms,
            doc_ord_map_table=doc_ord_map_table,
            variant=variant,
        )
        if not candidate_docs:
            candidate_docs = baseline_docs
            counters['candidate_missing_atoms'] += 1
        candidate_metrics = metrics_for_query(
            candidate_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        overlap1000 = top_overlap(
            baseline_docs,
            candidate_docs,
            args.candidate_k,
        )
        rows_by_source['baseline'].append(query_row(
            applied=False,
            candidate_docs=baseline_docs,
            candidate_metrics=baseline_metrics,
            overlap1000=1.0,
            qrels=context['qrels'],
            query_id=query_id,
        ))
        rows_by_source[args.proposal_name].append(query_row(
            applied=True,
            candidate_docs=candidate_docs,
            candidate_metrics=candidate_metrics,
            overlap1000=overlap1000,
            qrels=context['qrels'],
            query_id=query_id,
        ))
        for threshold in thresholds:
            source = f'guard_t{threshold:g}'
            applied = overlap1000 >= threshold
            docs = candidate_docs if applied else baseline_docs
            metrics = candidate_metrics if applied else baseline_metrics
            rows_by_source[source].append(query_row(
                applied=applied,
                candidate_docs=docs,
                candidate_metrics=metrics,
                overlap1000=overlap1000,
                qrels=context['qrels'],
                query_id=query_id,
            ))
    baseline = summarize(rows_by_source['baseline'])
    sources = {}
    for name, rows in rows_by_source.items():
        if name == 'baseline':
            continue
        summary = summarize(rows)
        delta = metric_delta(baseline, summary)
        sources[name] = {
            'delta_vs_baseline': delta,
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'baseline': baseline,
        'counters': dict(counters),
        'dataset': dataset,
        'sources': sources,
    }


def score_delta(delta: dict[str, float]) -> float:
    score = (
        5.0 * delta['recall_at_100']
        + 4.0 * delta['map_at_100']
        + 3.0 * delta['ndcg_at_10']
        + 3.0 * delta['mrr_at_20']
        + 2.0 * delta['candidate_upper_bound']
    )
    if delta['candidate_upper_bound'] < 0.0:
        score -= 40.0 * abs(delta['candidate_upper_bound'])
    return score


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(dataset_rows[0]['sources'])
    total_queries = sum(row['baseline']['query_count'] for row in dataset_rows)
    sources = {}
    for name in names:
        delta = {}
        summary = {}
        for key in METRIC_KEYS:
            delta[key] = sum(
                row['sources'][name]['delta_vs_baseline'][key]
                * row['baseline']['query_count']
                for row in dataset_rows
            ) / total_queries
            summary[key] = sum(
                row['sources'][name]['summary'][key]
                * row['baseline']['query_count']
                for row in dataset_rows
            ) / total_queries
        summary['gate_take_rate'] = sum(
            row['sources'][name]['summary']['gate_take_rate']
            * row['baseline']['query_count']
            for row in dataset_rows
        ) / total_queries
        summary['mean_top1000_overlap'] = sum(
            row['sources'][name]['summary']['mean_top1000_overlap']
            * row['baseline']['query_count']
            for row in dataset_rows
        ) / total_queries
        summary['query_count'] = total_queries
        sources[name] = {
            'delta_vs_baseline': delta,
            'score': score_delta(delta),
            'summary': summary,
        }
    return {
        'query_count': total_queries,
        'sources': sources,
    }


def fmt_delta(delta: dict[str, float]) -> str:
    return (
        f'{delta["recall_at_100"]:+.6f} | '
        f'{delta["map_at_100"]:+.6f} | '
        f'{delta["ndcg_at_10"]:+.6f} | '
        f'{delta["mrr_at_20"]:+.6f} | '
        f'{delta["candidate_upper_bound"]:+.6f}'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1200 Candidate-Boundary Guard',
        '',
        'M1200 tests whether top1000 candidate overlap can protect CUB for',
        'the M1199 consensus atom proposal. If overlap is below threshold,',
        'the query keeps the baseline P1 postings.',
        '',
        f'- Proposal: `{payload["proposal_name"]}`',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["query_count"]}`',
        '',
        '## Focus Macro',
        '',
        '| Source | Take | O1000 | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    ):
        summary = row['summary']
        lines.append(
            f'| `{name}` | {summary["gate_take_rate"]:.3f} | '
            f'{summary["mean_top1000_overlap"]:.6f} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | {row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | Take | O1000 | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for name, row in dataset_row['sources'].items():
            summary = row['summary']
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{name}` | '
                f'{summary["gate_take_rate"]:.3f} | '
                f'{summary["mean_top1000_overlap"]:.6f} | '
                f'{fmt_delta(row["delta_vs_baseline"])} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    proposal = payload['proposal_name']
    sources = payload['surface']['sources']
    proposal_delta = sources[proposal]['delta_vs_baseline']
    best_name, best = max(sources.items(), key=lambda item: item[1]['score'])
    best_delta = best['delta_vs_baseline']
    if (
        best_name != proposal
        and best_delta['candidate_upper_bound'] >= 0.0
        and best_delta['map_at_100'] >= 0.0
        and best_delta['ndcg_at_10'] >= 0.0
        and best_delta['mrr_at_20'] >= 0.0
        and best_delta['recall_at_100'] > 0.0
    ):
        return (
            f'`{best_name}` repairs the candidate-boundary loss while keeping '
            'all ranking metrics non-negative. Expand this guarded proposal '
            'to full shared15.'
        )
    if proposal_delta['candidate_upper_bound'] < 0.0:
        return (
            'Top1000 overlap guard does not cleanly repair CUB without giving '
            'back too much gain. The consensus proposal remains promising for '
            'rank stability, but needs a better CUB-safe proposal source.'
        )
    return (
        'The unguarded consensus proposal is already candidate-safe on this '
        'surface. Expand cautiously to full shared15.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.focus_datasets)
    thresholds = parse_floats(args.guard_thresholds)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
                thresholds=thresholds,
            ))
    surface = aggregate(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1200_candidate_boundary_guard.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1200_candidate_boundary_guard.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'dataset_rows': dataset_rows,
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'proposal_name': args.proposal_name,
        'schema': 'm1200_candidate_boundary_guard_v1',
        'surface': surface,
        'thresholds': thresholds,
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
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'surface': payload['surface'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
