#!/usr/bin/env python3
"""M1224 CUB-specific atom observability.

M1223 made the M1222 selector macro-safe, but per-dataset breakdown showed row
fragility and residual CUB/support risk.  M1224 changes the teacher label
surface before any replay:

* target: atoms from oracle-winning actions that do not reduce CUB
* harm: atoms from actions that reduce CUB

The audit asks whether retrieval-conditioned candidate atoms can separate this
CUB-specific target/harm surface on held-out datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import metric_utility
from audit_m1213_fused_tail_fallback_policy import policy_variants
from audit_m1215_oracle_delta_atom_structure import atom_delta_rows
from audit_m1215_oracle_delta_atom_structure import best_action
from audit_m1220_retrieval_conditioned_atom_observability import candidate_atom_ids
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_model
from audit_m1220_retrieval_conditioned_atom_observability import evaluate_rules
from audit_m1220_retrieval_conditioned_atom_observability import feature_row
from audit_m1219_proposal_observability import finalize_stats
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1224_cub_specific_atom_observability_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit CUB-specific atom target/harm observability.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--fallback-scale', type=float, default=0.10)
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


def empty_query_copy(base_query: QueryAtoms) -> QueryAtoms:
    return QueryAtoms(
        atom_ids=list(base_query.atom_ids),
        atom_impacts=list(base_query.atom_impacts),
        query_id=base_query.query_id,
        text=base_query.text,
    )


def collect_cub_examples(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    action_variants = policy_variants(args.fallback_scale)
    prepared = build_dataset_contexts(
        conn,
        args=args,
        dataset=dataset,
        variants=list(action_variants.values()),
    )
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    examples = []
    atom_rows = []
    for query_id, context in prepared['contexts'].items():
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        baseline_docs = [
            str(row['doc_id']) for row in baseline_order(baseline_rows)
        ]
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        action_queries = {}
        action_deltas = {}
        utilities = {'baseline': metric_utility(baseline_metrics)}
        for action, variant in action_variants.items():
            docs, _rows, query = docs_and_rows_for_variant(
                conn,
                args=args,
                context=context,
                doc_atoms=doc_atoms,
                doc_ord_map_table=doc_ord_map_table,
                variant=variant,
            )
            if not docs or query is None:
                counters[f'{action}_missing_atoms'] += 1
                docs = baseline_docs
                query = empty_query_copy(context['query'])
            metrics = metrics_for_query(
                docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            )
            delta = metric_delta(baseline_metrics, metrics)
            action_queries[action] = query
            action_deltas[action] = delta
            utilities[action] = metric_utility(metrics)
        best = best_action(utilities)
        counters[f'best_{best}'] += 1
        query_delta_rows = {}
        for action in ACTION_NAMES:
            cub_delta = float(action_deltas[action]['candidate_upper_bound'])
            label = 'other_nonwinner'
            if action == best and action != 'baseline' and cub_delta >= 0.0:
                label = 'positive_cub_target'
            elif cub_delta < 0.0:
                label = 'negative_cub_harm'
            rows, _instance = atom_delta_rows(
                action=action,
                action_query=action_queries[action],
                base_query=context['query'],
                dataset=dataset,
                label=label,
                protected_score_delta=cub_delta,
                query_id=str(query_id),
            )
            atom_rows.extend(rows)
            query_delta_rows[action] = rows
        examples.append({
            'baseline_docs': baseline_docs,
            'baseline_metrics': baseline_metrics,
            'context': context,
            'dataset': dataset,
            'doc_ord_map_table': doc_ord_map_table,
            'query_delta_rows': query_delta_rows,
            'query_id': str(query_id),
            'winner': best,
        })
    return {
        'atom_rows': atom_rows,
        'counters': dict(counters),
        'dataset': dataset,
        'examples': examples,
    }


def atom_contrast(rows: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    stats: dict[int, dict[str, float]] = defaultdict(lambda: {
        'negative_abs': 0.0,
        'negative_count': 0.0,
        'positive_abs': 0.0,
        'positive_count': 0.0,
    })
    for row in rows:
        atom_id = int(row['atom_id'])
        abs_delta = float(row['abs_delta'])
        if row['label'] == 'positive_cub_target':
            stats[atom_id]['positive_abs'] += abs_delta
            stats[atom_id]['positive_count'] += 1.0
        elif row['label'] == 'negative_cub_harm':
            stats[atom_id]['negative_abs'] += abs_delta
            stats[atom_id]['negative_count'] += 1.0
    for atom_id, row in stats.items():
        row['atom_id'] = float(atom_id)
        row['contrast_abs'] = row['positive_abs'] - row['negative_abs']
        row['contrast_ratio'] = (
            row['positive_abs'] / (row['negative_abs'] + 1.0e-9)
        )
    return dict(stats)


def allowed_atoms(
    contrast: dict[int, dict[str, float]],
    *,
    min_positive_count: int = 2,
    min_ratio: float = 1.5,
) -> set[int]:
    out = set()
    for atom_id, row in contrast.items():
        if row['positive_count'] < min_positive_count:
            continue
        if row['contrast_ratio'] < min_ratio:
            continue
        if row['contrast_abs'] <= 0.0:
            continue
        out.add(atom_id)
    return out


def top_cub_target_rows(
    example: dict[str, Any],
    allowed: set[int],
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    winner = str(example['winner'])
    if winner == 'baseline':
        return []
    rows = [
        row for row in example['query_delta_rows'][winner]
        if row['label'] == 'positive_cub_target'
        and int(row['atom_id']) in allowed
    ]
    return sorted(
        rows,
        key=lambda row: (-float(row['abs_delta']), int(row['atom_id'])),
    )[:top_n]


def cub_harm_atoms(example: dict[str, Any], allowed: set[int]) -> set[int]:
    atoms = set()
    for rows in example['query_delta_rows'].values():
        for row in rows:
            atom_id = int(row['atom_id'])
            if atom_id in allowed and row['label'] == 'negative_cub_harm':
                atoms.add(atom_id)
    return atoms


def target_harm_by_examples(
    examples: list[dict[str, Any]],
    allowed: set[int],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    targets = {}
    harms = {}
    for example in examples:
        query_key = f'{example["dataset"]}:{example["query_id"]}'
        targets[query_key] = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harms[query_key] = cub_harm_atoms(example, allowed)
    return targets, harms


def candidate_rows(
    examples: list[dict[str, Any]],
    allowed: set[int],
    contrast: dict[int, dict[str, float]],
) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        target = {
            int(row['atom_id'])
            for row in top_cub_target_rows(example, allowed, top_n=8)
        }
        harm = cub_harm_atoms(example, allowed)
        for atom_id in sorted(candidate_atom_ids(example, allowed)):
            rows.append({
                'atom_id': atom_id,
                'dataset': example['dataset'],
                'features': feature_row(example, atom_id, contrast),
                'harm': atom_id in harm,
                'query_id': example['query_id'],
                'target': atom_id in target,
            })
    return rows


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['summary'].items(),
        key=lambda item: (
            item[1]['precision'] - item[1]['harm_precision'],
            item[1]['target_recall'],
        ),
        reverse=True,
    )
    lines = [
        '# M1224 CUB-Specific Atom Observability',
        '',
        'M1224 changes the teacher label surface to CUB-specific target/harm',
        'atoms before doing any native replay.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        '',
        '## Macro',
        '',
        '| Variant | TargetRecall | Precision | HarmPrecision | Gap | AnyHit | HarmQuery | PredCount |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in rows:
        gap = row['precision'] - row['harm_precision']
        lines.append(
            f'| `{name}` | '
            f'{row["target_recall"]:.4f} | '
            f'{row["precision"]:.4f} | '
            f'{row["harm_precision"]:.4f} | '
            f'{gap:.4f} | '
            f'{row["any_hit_rate"]:.4f} | '
            f'{row["harm_query_rate"]:.4f} | '
            f'{row["mean_pred_count"]:.3f} |'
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
    best = max(
        payload['summary'].values(),
        key=lambda row: (
            row['precision'] - row['harm_precision'],
            row['target_recall'],
        ),
        default=None,
    )
    if best is None:
        return 'No CUB-specific candidate rows were generated.'
    gap = best['precision'] - best['harm_precision']
    if best['target_recall'] >= 0.20 and gap >= 0.02:
        return (
            'CUB-specific target atoms are separable enough to justify a '
            'bounded native replay.'
        )
    return (
        'CUB-specific target atoms are not separable enough.  Do not replay '
        'this teacher without changing the candidate source.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(
                collect_cub_examples(conn, args=args, dataset=dataset),
            )
    stats: dict[str, dict[str, float]] = {}
    folds = []
    for heldout in datasets:
        train_rows = [row for row in dataset_rows if row['dataset'] != heldout]
        train_atoms = [
            row
            for dataset_row in train_rows
            for row in dataset_row['atom_rows']
        ]
        train_examples = [
            row
            for dataset_row in train_rows
            for row in dataset_row['examples']
        ]
        test_examples = [
            row
            for dataset_row in dataset_rows
            if dataset_row['dataset'] == heldout
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(train_atoms)
        allowed = allowed_atoms(contrast)
        train_candidates = candidate_rows(train_examples, allowed, contrast)
        test_candidates = candidate_rows(test_examples, allowed, contrast)
        targets, harms = target_harm_by_examples(test_examples, allowed)
        evaluate_rules(
            test_candidates,
            prefix='rule',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        model_info = evaluate_model(
            train_candidates,
            test_candidates,
            prefix='model',
            stats=stats,
            targets=targets,
            harms=harms,
        )
        folds.append({
            'allowed_atom_count': len(allowed),
            'heldout_dataset': heldout,
            'model': model_info,
            'query_count': len(test_examples),
            'test_candidate_count': len(test_candidates),
            'train_candidate_count': len(train_candidates),
        })
    output_json = args.output_json or (
        args.output_root / 'm1224_cub_specific_atom_observability.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1224_cub_specific_atom_observability.md'
    )
    payload = {
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'folds': folds,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1224_cub_specific_atom_observability_v1',
        'summary': finalize_stats(stats),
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
        'summary': payload['summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
