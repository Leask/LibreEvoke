#!/usr/bin/env python3
"""M1216 contrastive atom teacher replay.

M1215 showed that raw oracle-winning action atoms overlap heavily with harmful
atoms.  M1216 asks a stricter teacher-feasibility question:

Can a contrastive atom filter remove enough harm-heavy atoms that oracle
winning deltas remain useful when replayed as generated postings?

This is not a deployable policy.  It is an upper-bound teacher audit.  If this
fails on hard rows, larger generated-posting training should not start from the
raw M1213 oracle target.
"""

from __future__ import annotations

import argparse
import json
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
from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import metric_utility
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1213_fused_tail_fallback_policy import policy_variants
from audit_m1215_oracle_delta_atom_structure import action_label
from audit_m1215_oracle_delta_atom_structure import atom_delta_rows
from audit_m1215_oracle_delta_atom_structure import best_action
from audit_m1215_oracle_delta_atom_structure import query_atom_map
from audit_m676_generated_posting_delta_feasibility import metric_delta
from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import metrics_for_query
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA

import psycopg


DEFAULT_OUTPUT_ROOT = Path('runs/m1216_contrastive_atom_teacher_replay_v1')
ALL_ACTIONS = ('baseline', *ACTION_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay contrastive-filtered M1213 oracle atom deltas.',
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


def generated_query_from_deltas(
    base_query: QueryAtoms,
    deltas: list[dict[str, Any]],
    *,
    scale: float,
    top_n: int,
) -> QueryAtoms:
    weights = query_atom_map(base_query)
    original_atoms = set(weights)
    selected = sorted(
        deltas,
        key=lambda row: (-float(row['abs_delta']), int(row['atom_id'])),
    )[:top_n]
    for row in selected:
        atom_id = int(row['atom_id'])
        weights[atom_id] = weights.get(atom_id, 0.0) + (
            scale * float(row['delta'])
        )
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _value in ordered],
        atom_impacts=[value for _atom_id, value in ordered],
        query_id=base_query.query_id,
        text=base_query.text,
    )


def empty_query_copy(base_query: QueryAtoms) -> QueryAtoms:
    return QueryAtoms(
        atom_ids=list(base_query.atom_ids),
        atom_impacts=list(base_query.atom_impacts),
        query_id=base_query.query_id,
        text=base_query.text,
    )


def collect_examples(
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
        utilities = {'baseline': metric_utility(baseline_metrics)}
        protected_scores = {'baseline': 0.0}
        query_delta_rows = {}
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
            utilities[action] = metric_utility(metrics)
            protected_scores[action] = score_delta(delta)
            action_queries[action] = query
        best = best_action(utilities)
        counters[f'best_{best}'] += 1
        for action in ACTION_NAMES:
            label = action_label(
                action=action,
                best=best,
                protected_score_delta=protected_scores[action],
            )
            rows, _instance = atom_delta_rows(
                action=action,
                action_query=action_queries[action],
                base_query=context['query'],
                dataset=dataset,
                label=label,
                protected_score_delta=protected_scores[action],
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
        if row['label'] == 'positive_winner':
            stats[atom_id]['positive_abs'] += abs_delta
            stats[atom_id]['positive_count'] += 1.0
        elif row['label'] == 'negative_harm':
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
    min_ratio: float,
    min_positive_count: int,
) -> set[int]:
    allowed = set()
    for atom_id, row in contrast.items():
        if row['positive_count'] < min_positive_count:
            continue
        if row['contrast_ratio'] < min_ratio:
            continue
        if row['contrast_abs'] <= 0.0:
            continue
        allowed.add(atom_id)
    return allowed


def evaluate_variant(
    conn: psycopg.Connection[Any],
    *,
    allowed: set[int],
    examples: list[dict[str, Any]],
    name: str,
    scale: float,
    top_n: int,
) -> dict[str, Any]:
    rows = []
    for example in examples:
        winner = str(example['winner'])
        if winner == 'baseline':
            docs = example['baseline_docs']
            metrics = example['baseline_metrics']
            selected_count = 0
        else:
            deltas = [
                row for row in example['query_delta_rows'][winner]
                if int(row['atom_id']) in allowed
            ]
            selected_count = min(len(deltas), top_n)
            if selected_count == 0:
                docs = example['baseline_docs']
                metrics = example['baseline_metrics']
            else:
                query = generated_query_from_deltas(
                    example['context']['query'],
                    deltas,
                    scale=scale,
                    top_n=top_n,
                )
                feature_rows = query_native_hybrid_feature_rows(
                    conn,
                    args=example['context']['eval_args'],
                    doc_ord_map_table=example['doc_ord_map_table'],
                    query=query,
                )
                docs = [
                    str(row['doc_id']) for row in baseline_order(feature_rows)
                ]
                metrics = metrics_for_query(
                    docs,
                    example['context']['qrels'],
                    candidate_k=1000,
                )
        rows.append({
            'metrics': metrics,
            'query_id': f'{example["dataset"]}:{example["query_id"]}',
            'selected_count': selected_count,
        })
    summary = {
        key: sum(float(row['metrics'][key]) for row in rows) / len(rows)
        for key in METRIC_KEYS
    }
    summary['mean_selected_count'] = (
        sum(float(row['selected_count']) for row in rows) / len(rows)
    )
    summary['query_count'] = len(rows)
    return {
        'name': name,
        'rows': rows,
        'summary': summary,
    }


def source_row(
    *,
    baseline: dict[str, Any],
    name: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    delta = metric_delta(baseline, summary)
    return {
        'delta_vs_baseline': delta,
        'negative_metric_count': sum(1 for value in delta.values() if value < 0.0),
        'score': score_delta(delta),
        'summary': summary,
        'variant': name,
    }


def summarize_baseline(examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        key: sum(float(e['baseline_metrics'][key]) for e in examples) / len(examples)
        for key in METRIC_KEYS
    } | {
        'mean_selected_count': 0.0,
        'query_count': len(examples),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = sorted(
        payload['surface']['sources'].values(),
        key=lambda row: row['score'],
        reverse=True,
    )
    lines = [
        '# M1216 Contrastive Atom Teacher Replay',
        '',
        'M1216 replays oracle-winning M1213 deltas only after filtering atoms',
        'whose positive contribution exceeds harm contribution.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Query count: `{payload["surface"]["baseline"]["query_count"]}`',
        f'- Contrastive atom count: `{payload["contrastive_atom_count"]}`',
        '',
        '## Macro',
        '',
        '| Variant | Selected | NegMetrics | dRecall | dMAP | dNDCG | dMRR | dCUB | Score |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        selected = row['summary'].get('mean_selected_count', 0.0)
        lines.append(
            f'| `{row["variant"]}` | {selected:.3f} | '
            f'{row["negative_metric_count"]} | '
            f'{fmt_delta(row["delta_vs_baseline"])} | '
            f'{row["score"]:.6f} |'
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
    learned = [
        row for name, row in payload['surface']['sources'].items()
        if name.startswith('contrastive_')
    ]
    if not learned:
        return 'No contrastive replay variants were evaluated.'
    best = max(learned, key=lambda row: row['score'])
    if best['negative_metric_count'] == 0 and best['score'] > 0.0:
        return (
            'Contrastive filtering produced a safe positive replay target.  '
            'The next step can train a small proposal generator against this '
            'teacher, but only after held-out validation.'
        )
    return (
        'Contrastive filtering did not produce a safe replay target.  Do not '
        'start larger generated-posting training from this oracle family.'
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    datasets = parse_csv(args.datasets)
    dataset_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in datasets:
            dataset_rows.append(collect_examples(conn, args=args, dataset=dataset))
        atom_rows = [
            row
            for dataset_row in dataset_rows
            for row in dataset_row['atom_rows']
        ]
        examples = [
            row
            for dataset_row in dataset_rows
            for row in dataset_row['examples']
        ]
        contrast = atom_contrast(atom_rows)
        baseline = summarize_baseline(examples)
        sources = {
            'baseline': source_row(
                baseline=baseline,
                name='baseline',
                summary=baseline,
            ),
        }
        best_allowed: set[int] = set()
        for ratio in (1.5, 2.0, 3.0):
            allowed = allowed_atoms(
                contrast,
                min_positive_count=2,
                min_ratio=ratio,
            )
            if len(allowed) > len(best_allowed):
                best_allowed = allowed
            for top_n in (3, 8):
                for scale in (0.5, 1.0):
                    name = f'contrastive_r{ratio:g}_top{top_n}_s{scale:g}'
                    result = evaluate_variant(
                        conn,
                        allowed=allowed,
                        examples=examples,
                        name=name,
                        scale=scale,
                        top_n=top_n,
                    )
                    sources[name] = source_row(
                        baseline=baseline,
                        name=name,
                        summary=result['summary'],
                    )
    output_json = args.output_json or (
        args.output_root / 'm1216_contrastive_atom_teacher_replay.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1216_contrastive_atom_teacher_replay.md'
    )
    payload = {
        'contrastive_atom_count': len(best_allowed),
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1216_contrastive_atom_teacher_replay_v1',
        'surface': {
            'baseline': baseline,
            'sources': sources,
        },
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
        'sources': payload['surface']['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
