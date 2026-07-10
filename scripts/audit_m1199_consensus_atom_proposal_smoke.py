#!/usr/bin/env python3
"""M1199 consensus atom proposal smoke.

M1197/M1198 showed that BM25-top document deltas move useful candidates but
damage score shape on hard rows.  M1199 changes the proposal shape rather than
the gate: it tests smaller atom-level deltas derived from BM25-top documents.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1187_context_candidate_delta_replay import ContextVariant
from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1189_context_delta_overlap_gate import built_in_variants
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1197_candidate_movement_audit import query_analysis
from audit_m1197_candidate_movement_audit import summarize_group
from audit_m676_generated_posting_delta_feasibility import DeltaVariant
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path('runs/m1199_consensus_atom_proposal_smoke_v1')
FOCUS_DATASETS = ('cqadupstack', 'scidocs', 'webis-touche2020')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


@dataclass(frozen=True)
class AtomProposalVariant:
    append_count: int
    max_added_atoms: int
    min_count: int
    name: str
    scale: float
    source_doc_count: int
    strategy: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Hard-row smoke for consensus atom proposal deltas.',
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def proposal_variants() -> list[AtomProposalVariant]:
    return [
        AtomProposalVariant(
            append_count=8,
            max_added_atoms=8,
            min_count=2,
            name='consensus2_mean_s0.10',
            scale=0.10,
            source_doc_count=3,
            strategy='consensus_mean',
        ),
        AtomProposalVariant(
            append_count=8,
            max_added_atoms=8,
            min_count=2,
            name='consensus2_mean_s0.05',
            scale=0.05,
            source_doc_count=3,
            strategy='consensus_mean',
        ),
        AtomProposalVariant(
            append_count=8,
            max_added_atoms=3,
            min_count=1,
            name='compact3_sum_s0.05',
            scale=0.05,
            source_doc_count=3,
            strategy='aggregate_sum',
        ),
    ]


def context_variants() -> list[ContextVariant]:
    return [
        ContextVariant(
            delta=DeltaVariant(
                append_count=8,
                delta_scale=0.10,
                name='append8_s0.1_shared1',
                shared_boost=1.0,
            ),
            name='bm25_top_docs3_append8_s0.1_shared1',
            proposal_doc_count=3,
            proposal_source='bm25_top',
        ),
    ]


def signed_groups(
    proposal_atoms: list[dict[str, Any]],
    *,
    append_count: int,
) -> dict[int, dict[str, list[float]]]:
    groups: dict[int, dict[str, list[float]]] = {}
    for atoms in proposal_atoms:
        for atom_id, impact in top_doc_pairs(atoms, append_count=append_count):
            atom_id = int(atom_id)
            bucket = 'pos' if float(impact) >= 0.0 else 'neg'
            groups.setdefault(atom_id, {'neg': [], 'pos': []})
            groups[atom_id][bucket].append(float(impact))
    return groups


def choose_added_atoms(
    *,
    proposal_atoms: list[dict[str, Any]],
    query: QueryAtoms,
    variant: AtomProposalVariant,
) -> list[tuple[int, float]]:
    original_ids = {int(atom_id) for atom_id in query.atom_ids}
    candidates = []
    for atom_id, buckets in signed_groups(
        proposal_atoms,
        append_count=variant.append_count,
    ).items():
        if atom_id in original_ids:
            continue
        options = []
        for values in buckets.values():
            if len(values) < variant.min_count:
                continue
            if variant.strategy == 'consensus_mean':
                impact = sum(values) / len(values)
            elif variant.strategy == 'aggregate_sum':
                impact = sum(values)
            else:
                raise ValueError(f'unknown strategy: {variant.strategy}')
            options.append(impact)
        if not options:
            continue
        impact = max(options, key=lambda value: abs(value))
        candidates.append((atom_id, impact, len(options), abs(impact)))
    candidates.sort(key=lambda row: row[3], reverse=True)
    return [
        (atom_id, variant.scale * impact)
        for atom_id, impact, _count, _abs_impact
        in candidates[:variant.max_added_atoms]
    ]


def generated_atom_proposal_query(
    *,
    max_query_atoms: int,
    proposal_atoms: list[dict[str, Any]],
    query: QueryAtoms,
    variant: AtomProposalVariant,
) -> QueryAtoms:
    weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }
    for atom_id, impact in choose_added_atoms(
        proposal_atoms=proposal_atoms,
        query=query,
        variant=variant,
    ):
        weights[atom_id] = weights.get(atom_id, 0.0) + impact
    ordered = sorted(
        weights.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:max_query_atoms]
    ordered.sort(key=lambda item: item[0])
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _impact in ordered],
        atom_impacts=[impact for _atom_id, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def docs_and_rows_for_atom_variant(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    context: dict[str, Any],
    doc_atoms: dict[str, Any],
    doc_ord_map_table: str,
    variant: AtomProposalVariant,
) -> tuple[list[str], list[dict[str, Any]], QueryAtoms | None]:
    proposal_doc_ids = context['proposal_docs']['bm25_top'][
        :variant.source_doc_count
    ]
    proposal_atoms = [
        doc_atoms[doc_id]
        for doc_id in proposal_doc_ids
        if doc_id in doc_atoms
    ]
    if not proposal_atoms:
        return [], [], None
    delta_query = generated_atom_proposal_query(
        max_query_atoms=args.max_query_atoms,
        proposal_atoms=proposal_atoms,
        query=context['query'],
        variant=variant,
    )
    rows = query_native_hybrid_feature_rows(
        conn,
        args=context['eval_args'],
        doc_ord_map_table=doc_ord_map_table,
        query=delta_query,
    )
    docs = [str(row['doc_id']) for row in baseline_order(rows)]
    return docs, rows, delta_query


def query_row(
    *,
    baseline_docs: list[str],
    baseline_metrics: dict[str, float],
    baseline_rows: list[dict[str, Any]],
    candidate_docs: list[str],
    candidate_metrics: dict[str, float],
    candidate_rows: list[dict[str, Any]],
    dataset: str,
    qrels: dict[str, float],
    query_id: str,
) -> dict[str, Any]:
    analysis = query_analysis(
        baseline_docs=baseline_docs,
        baseline_metrics=baseline_metrics,
        baseline_row_map={str(row['doc_id']): row for row in baseline_rows},
        candidate_docs=candidate_docs,
        candidate_metrics=candidate_metrics,
        candidate_row_map={str(row['doc_id']): row for row in candidate_rows},
        qrels=qrels,
    )
    return {
        'actual_harm': any(
            analysis['delta_vs_baseline'][key] < 0.0
            for key in METRIC_KEYS
        ),
        'bucket': 'all',
        'dataset': dataset,
        'harm_probability': 0.0,
        'query_id': query_id,
        'threshold': 0.0,
        'variants': {
            'aggressive': {
                'metrics': candidate_metrics,
                **analysis,
            },
            'baseline': {
                'metrics': baseline_metrics,
            },
            'conservative': {
                'metrics': candidate_metrics,
                **analysis,
            },
            'veto': {
                'metrics': candidate_metrics,
                **analysis,
            },
        },
        'veto': False,
    }


def source_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_group(rows)
    source = summary['sources']['aggressive']
    return {
        'delta_vs_baseline': source['delta_vs_baseline'],
        'mechanism_counts': summary['mechanism_counts'],
        'movement_means': summary['movement_means']['aggressive'],
        'query_count': summary['query_count'],
        'summary': source['summary'],
    }


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    builtins = built_in_variants()
    atom_variants = proposal_variants()
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(builtins.values()) + context_variants(),
    )
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    rows_by_source = {
        'top3': [],
        'top1': [],
        **{variant.name: [] for variant in atom_variants},
    }
    counters = Counter(prepared['counters'])
    for query_id, context in prepared['contexts'].items():
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        baseline_docs = context['baseline_docs']
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        for name, variant in (
            ('top3', builtins['aggressive']),
            ('top1', builtins['conservative']),
        ):
            docs, rows, _query = docs_and_rows_for_variant(
                conn,
                args=args,
                context=context,
                doc_atoms=doc_atoms,
                doc_ord_map_table=doc_ord_map_table,
                variant=variant,
            )
            if not docs:
                docs = baseline_docs
                rows = baseline_rows
                counters[f'{name}_missing_atoms'] += 1
            metrics = metrics_for_query(
                docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            )
            rows_by_source[name].append(query_row(
                baseline_docs=baseline_docs,
                baseline_metrics=baseline_metrics,
                baseline_rows=baseline_rows,
                candidate_docs=docs,
                candidate_metrics=metrics,
                candidate_rows=rows,
                dataset=dataset,
                qrels=context['qrels'],
                query_id=query_id,
            ))
        for variant in atom_variants:
            docs, rows, _query = docs_and_rows_for_atom_variant(
                conn,
                args=args,
                context=context,
                doc_atoms=doc_atoms,
                doc_ord_map_table=doc_ord_map_table,
                variant=variant,
            )
            if not docs:
                docs = baseline_docs
                rows = baseline_rows
                counters[f'{variant.name}_missing_atoms'] += 1
            metrics = metrics_for_query(
                docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            )
            rows_by_source[variant.name].append(query_row(
                baseline_docs=baseline_docs,
                baseline_metrics=baseline_metrics,
                baseline_rows=baseline_rows,
                candidate_docs=docs,
                candidate_metrics=metrics,
                candidate_rows=rows,
                dataset=dataset,
                qrels=context['qrels'],
                query_id=query_id,
            ))
    return {
        'counters': dict(counters),
        'dataset': dataset,
        'sources': {
            name: source_summary(rows)
            for name, rows in rows_by_source.items()
        },
    }


def aggregate(dataset_rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(dataset_rows[0]['sources'])
    total_queries = sum(
        row['sources'][names[0]]['query_count'] for row in dataset_rows
    )
    sources = {}
    for name in names:
        delta = {}
        for key in METRIC_KEYS:
            delta[key] = sum(
                row['sources'][name]['delta_vs_baseline'][key]
                * row['sources'][name]['query_count']
                for row in dataset_rows
            ) / total_queries
        mechanisms = Counter()
        movement = Counter()
        for row in dataset_rows:
            mechanisms.update(row['sources'][name]['mechanism_counts'])
            for key, value in row['sources'][name]['movement_means'].items():
                movement[key] += (
                    float(value) * row['sources'][name]['query_count']
                )
        sources[name] = {
            'delta_vs_baseline': delta,
            'mechanism_counts': dict(mechanisms),
            'movement_means': {
                key: value / total_queries
                for key, value in movement.items()
            },
            'query_count': total_queries,
            'score': score_delta(delta),
        }
    return {
        'query_count': total_queries,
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
    for key in ('map_at_100', 'ndcg_at_10', 'mrr_at_20'):
        if delta[key] < 0.0:
            score -= 12.0 * abs(delta[key])
    return score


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
        '# M1199 Consensus Atom Proposal Smoke',
        '',
        'M1199 changes proposal shape instead of the veto.  It compares fixed',
        'atom-level BM25-top deltas against the existing top3/top1 document',
        'deltas on the M1197 hard-row surface.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["query_count"]}`',
        '',
        '## Focus Macro',
        '',
        '| Source | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['surface']['sources'].items(),
        key=lambda item: item[1]['score'],
        reverse=True,
    ):
        lines.append(
            f'| `{name}` | {fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
        )
    lines.extend([
        '',
        '## Per Dataset',
        '',
        '| Dataset | Source | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset_row in payload['dataset_rows']:
        for name, row in dataset_row['sources'].items():
            lines.append(
                f'| `{dataset_row["dataset"]}` | `{name}` | '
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
    sources = payload['surface']['sources']
    best_name, best = max(
        sources.items(),
        key=lambda item: item[1]['score'],
    )
    top1 = sources['top1']['delta_vs_baseline']
    if (
        best_name not in ('top1', 'top3')
        and best['delta_vs_baseline']['map_at_100'] >= top1['map_at_100']
        and best['delta_vs_baseline']['ndcg_at_10'] >= top1['ndcg_at_10']
        and best['delta_vs_baseline']['candidate_upper_bound'] >= 0.0
    ):
        return (
            f'`{best_name}` improves the conservative frontier on hard rows. '
            'Expand this proposal to full shared15 before adding a gate.'
        )
    return (
        'Consensus/compact atom proposals do not improve the hard-row '
        'frontier.  Do not scale this proposal family without a stronger '
        'source of atom-level supervision.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.focus_datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
            ))
    surface = aggregate(dataset_rows)
    output_json = args.output_json or (
        args.output_root / 'm1199_consensus_atom_proposal_smoke.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1199_consensus_atom_proposal_smoke.md'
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
        'schema': 'm1199_consensus_atom_proposal_smoke_v1',
        'surface': surface,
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
