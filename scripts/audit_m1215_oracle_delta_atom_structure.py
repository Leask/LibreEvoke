#!/usr/bin/env python3
"""M1215 oracle-delta atom structure audit.

M1214 rejected another local selector.  M1215 checks whether the oracle-winning
M1213 actions expose a trainable generated-posting target before starting a
larger model:

- positive rows: non-baseline action chosen by oracle_best4_with_baseline
- negative rows: non-baseline action with negative protected score delta
- atoms: query-atom deltas relative to baseline query atoms

If positive atom deltas are not more concentrated/reused than negative deltas,
the next generated-posting model would likely be another blind search.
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1188_context_delta_full_shared15 import build_dataset_contexts
from audit_m1190_qrels_free_risk_feature_gate import docs_and_rows_for_variant
from audit_m1191_damage_veto_gate import parse_csv
from audit_m1210_ordered_risk_scale_policy import ACTION_NAMES
from audit_m1210_ordered_risk_scale_policy import metric_utility
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1213_fused_tail_fallback_policy import policy_variants
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1215_oracle_delta_atom_structure_v1')
ALL_ACTIONS = ('baseline', *ACTION_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit atom structure in M1213 oracle-winning deltas.',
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


def query_atom_map(query: QueryAtoms | None) -> dict[int, float]:
    if query is None:
        return {}
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(query.atom_ids, query.atom_impacts)
        if float(impact) != 0.0
    }


def atom_delta_rows(
    *,
    action: str,
    action_query: QueryAtoms | None,
    base_query: QueryAtoms,
    dataset: str,
    query_id: str,
    label: str,
    protected_score_delta: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = query_atom_map(base_query)
    moved = query_atom_map(action_query)
    rows = []
    abs_values = []
    added = 0
    removed = 0
    changed = 0
    for atom_id in sorted(set(base) | set(moved)):
        delta = moved.get(atom_id, 0.0) - base.get(atom_id, 0.0)
        if delta == 0.0:
            continue
        if atom_id not in base:
            kind = 'added'
            added += 1
        elif atom_id not in moved:
            kind = 'removed'
            removed += 1
        else:
            kind = 'changed'
            changed += 1
        abs_delta = abs(delta)
        abs_values.append(abs_delta)
        rows.append({
            'abs_delta': abs_delta,
            'action': action,
            'atom_id': atom_id,
            'dataset': dataset,
            'delta': delta,
            'kind': kind,
            'label': label,
            'protected_score_delta': protected_score_delta,
            'query_id': query_id,
        })
    abs_values.sort(reverse=True)
    total_abs = sum(abs_values)
    instance = {
        'action': action,
        'added_count': added,
        'changed_count': changed,
        'dataset': dataset,
        'delta_atom_count': len(abs_values),
        'label': label,
        'protected_score_delta': protected_score_delta,
        'query_id': query_id,
        'removed_count': removed,
        'top1_abs_share': abs_values[0] / total_abs if total_abs else 0.0,
        'top3_abs_share': sum(abs_values[:3]) / total_abs if total_abs else 0.0,
        'top8_abs_share': sum(abs_values[:8]) / total_abs if total_abs else 0.0,
        'total_abs_delta': total_abs,
    }
    return rows, instance


def best_action(utilities: dict[str, float]) -> str:
    return max(ALL_ACTIONS, key=lambda action: utilities[action])


def action_label(
    *,
    action: str,
    best: str,
    protected_score_delta: float,
) -> str:
    if action == best and action != 'baseline':
        return 'positive_winner'
    if protected_score_delta < 0.0:
        return 'negative_harm'
    return 'other_nonwinner'


def evaluate_dataset(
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
    atom_rows = []
    instance_rows = []
    counters = Counter(prepared['counters'])
    doc_atoms = prepared['doc_atoms']
    doc_ord_map_table = prepared['doc_ord_map_table']
    for query_id, context in prepared['contexts'].items():
        baseline_rows = query_native_hybrid_feature_rows(
            conn,
            args=context['eval_args'],
            doc_ord_map_table=doc_ord_map_table,
            query=context['query'],
        )
        baseline_docs = [str(row['doc_id']) for row in baseline_rows]
        baseline_metrics = metrics_for_query(
            baseline_docs,
            context['qrels'],
            candidate_k=args.candidate_k,
        )
        action_queries: dict[str, QueryAtoms | None] = {}
        action_metrics: dict[str, dict[str, float]] = {}
        utilities = {'baseline': metric_utility(baseline_metrics)}
        protected_scores = {'baseline': 0.0}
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
                query = context['query']
            metrics = metrics_for_query(
                docs,
                context['qrels'],
                candidate_k=args.candidate_k,
            )
            delta = metric_delta(baseline_metrics, metrics)
            action_queries[action] = query
            action_metrics[action] = metrics
            utilities[action] = metric_utility(metrics)
            protected_scores[action] = score_delta(delta)
        best = best_action(utilities)
        counters[f'best_{best}'] += 1
        for action in ACTION_NAMES:
            label = action_label(
                action=action,
                best=best,
                protected_score_delta=protected_scores[action],
            )
            rows, instance = atom_delta_rows(
                action=action,
                action_query=action_queries[action],
                base_query=context['query'],
                dataset=dataset,
                label=label,
                protected_score_delta=protected_scores[action],
                query_id=str(query_id),
            )
            atom_rows.extend(rows)
            instance_rows.append(instance)
    return {
        'atom_rows': atom_rows,
        'counters': dict(counters),
        'dataset': dataset,
        'instance_rows': instance_rows,
    }


def mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return sum(clean) / len(clean) if clean else 0.0


def atom_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_atom: dict[int, dict[str, Any]] = {}
    total_abs = 0.0
    for row in rows:
        atom_id = int(row['atom_id'])
        abs_delta = float(row['abs_delta'])
        total_abs += abs_delta
        if atom_id not in by_atom:
            by_atom[atom_id] = {
                'abs_delta': 0.0,
                'count': 0,
            }
        by_atom[atom_id]['abs_delta'] += abs_delta
        by_atom[atom_id]['count'] += 1
    top_atoms = sorted(
        by_atom.items(),
        key=lambda item: item[1]['abs_delta'],
        reverse=True,
    )

    def share(top_k: int) -> float:
        if total_abs <= 0.0:
            return 0.0
        return sum(value['abs_delta'] for _atom, value in top_atoms[:top_k]) / total_abs

    repeated_abs = sum(
        value['abs_delta']
        for value in by_atom.values()
        if int(value['count']) >= 2
    )
    return {
        'atom_count': len(by_atom),
        'contribution_count': len(rows),
        'repeat_abs_share': repeated_abs / total_abs if total_abs else 0.0,
        'top10_abs_share': share(10),
        'top1_abs_share': share(1),
        'top50_abs_share': share(50),
        'top_atoms': [
            {
                'abs_delta': value['abs_delta'],
                'atom_id': atom_id,
                'count': value['count'],
            }
            for atom_id, value in top_atoms[:20]
        ],
        'total_abs_delta': total_abs,
    }


def instance_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'instance_count': len(rows),
        'mean_added_count': mean([float(row['added_count']) for row in rows]),
        'mean_changed_count': mean([float(row['changed_count']) for row in rows]),
        'mean_delta_atom_count': mean([
            float(row['delta_atom_count']) for row in rows
        ]),
        'mean_protected_score_delta': mean([
            float(row['protected_score_delta']) for row in rows
        ]),
        'mean_removed_count': mean([float(row['removed_count']) for row in rows]),
        'mean_top1_abs_share': mean([
            float(row['top1_abs_share']) for row in rows
        ]),
        'mean_top3_abs_share': mean([
            float(row['top3_abs_share']) for row in rows
        ]),
        'mean_top8_abs_share': mean([
            float(row['top8_abs_share']) for row in rows
        ]),
        'mean_total_abs_delta': mean([
            float(row['total_abs_delta']) for row in rows
        ]),
    }


def summarize(
    atom_rows: list[dict[str, Any]],
    instance_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    labels = sorted({row['label'] for row in instance_rows})
    summary = {}
    for label in labels:
        label_atoms = [row for row in atom_rows if row['label'] == label]
        label_instances = [
            row for row in instance_rows if row['label'] == label
        ]
        summary[label] = {
            'atom': atom_stats(label_atoms),
            'instance': instance_stats(label_instances),
        }
    pos_atoms = {
        int(row['atom_id'])
        for row in atom_rows
        if row['label'] == 'positive_winner'
    }
    neg_atoms = {
        int(row['atom_id'])
        for row in atom_rows
        if row['label'] == 'negative_harm'
    }
    union = pos_atoms | neg_atoms
    return {
        'by_label': summary,
        'positive_negative_atom_jaccard': (
            len(pos_atoms & neg_atoms) / len(union) if union else 0.0
        ),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    labels = payload['summary']['by_label']
    lines = [
        '# M1215 Oracle-Delta Atom Structure',
        '',
        'M1215 audits whether M1213 oracle-winning actions expose a',
        'structured generated-posting target.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["query_count"]}`',
        f'- Atom rows: `{payload["atom_row_count"]}`',
        f'- Action instances: `{payload["instance_row_count"]}`',
        '',
        '## Label Summary',
        '',
        '| Label | Instances | Mean ScoreDelta | Mean AtomCount | Mean Top3Share | AtomCount | Top50Share | RepeatShare |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in sorted(labels.items()):
        inst = row['instance']
        atom = row['atom']
        lines.append(
            f'| `{label}` | '
            f'{inst["instance_count"]} | '
            f'{inst["mean_protected_score_delta"]:+.6f} | '
            f'{inst["mean_delta_atom_count"]:.3f} | '
            f'{inst["mean_top3_abs_share"]:.3f} | '
            f'{atom["atom_count"]} | '
            f'{atom["top50_abs_share"]:.3f} | '
            f'{atom["repeat_abs_share"]:.3f} |'
        )
    lines.extend([
        '',
        '## Positive/Negative Overlap',
        '',
        f'- Atom Jaccard: `{payload["summary"]["positive_negative_atom_jaccard"]:.6f}`',
        '',
        '## Interpretation',
        '',
        interpretation(payload),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(payload: dict[str, Any]) -> str:
    labels = payload['summary']['by_label']
    pos = labels.get('positive_winner', {})
    neg = labels.get('negative_harm', {})
    if not pos:
        return 'No positive oracle-winning non-baseline deltas were found.'
    pos_atom = pos.get('atom', {})
    neg_atom = neg.get('atom', {})
    pos_repeat = float(pos_atom.get('repeat_abs_share', 0.0))
    neg_repeat = float(neg_atom.get('repeat_abs_share', 0.0))
    pos_top50 = float(pos_atom.get('top50_abs_share', 0.0))
    neg_top50 = float(neg_atom.get('top50_abs_share', 0.0))
    if pos_repeat > neg_repeat and pos_top50 > neg_top50:
        return (
            'Positive oracle deltas are more reusable/concentrated than '
            'negative harm deltas.  This supports a bounded generated-posting '
            'teacher as the next experiment.'
        )
    return (
        'Positive oracle deltas are not clearly more structured than negative '
        'harm deltas.  Do not launch a larger generated-posting training run '
        'without a stronger teacher definition.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(evaluate_dataset(
                conn,
                args=args,
                dataset=dataset,
            ))
    atom_rows = [
        row
        for dataset_row in dataset_rows
        for row in dataset_row['atom_rows']
    ]
    instance_rows = [
        row
        for dataset_row in dataset_rows
        for row in dataset_row['instance_rows']
    ]
    output_json = args.output_json or (
        args.output_root / 'm1215_oracle_delta_atom_structure.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1215_oracle_delta_atom_structure.md'
    )
    payload = {
        'atom_row_count': len(atom_rows),
        'config': {
            'fallback_scale': args.fallback_scale,
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'instance_row_count': len(instance_rows),
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'query_count': sum(
            int(row['counters'].get('query_with_qrels', 0))
            for row in dataset_rows
        ),
        'schema': 'm1215_oracle_delta_atom_structure_v1',
        'summary': summarize(atom_rows, instance_rows),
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
