#!/usr/bin/env python3
"""Audit whether baseline-head support explains M721b rank harm.

M1283 showed that aggregate selected-source features cannot separate M721b
safe gains from rank-harm/tradeoff queries.  M1284 adds a new observable
interface: how strongly the selected atoms interact with the baseline top head
documents before replay.

If head-support features cannot separate harm, a simple head-risk veto is not a
valid next route.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_m1283_pair_interaction_harm_separability as m1283
import train_m720_pair_interaction_native_replay as m720
from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from build_m675_retrieval_posting_teacher import load_doc_atoms
from run_m674_native_bm25_rescue_sweep import DATASETS


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1284_head_support_harm_separability_v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit baseline-head support as a M721b harm signal.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--training-rows', type=Path,
                        default=m1283.DEFAULT_TRAINING_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=m1283.DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--m722-root', type=Path, default=m1283.DEFAULT_M722_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--semantic-backend', choices=('model', 'postings', 'table'),
                        default='postings')
    parser.add_argument('--doc-atom-table-template',
                        default='ii42_p1p3.{suffix}_p1_a000_atoms')
    parser.add_argument('--index-regclass-template',
                        default='{base_schema}.docs_{suffix}_p1_a000_idx')
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument('--score-name', default='pair_hgb_rp1')
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--scale', type=float, default=0.02)
    parser.add_argument('--head-doc-sizes', default='10,50')
    parser.add_argument('--head-doc-atom-head', type=int, default=48)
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
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in m1283.parse_csv(value)]


def doc_atom_map(atom_row: dict[str, Any] | None, *, head: int) -> dict[int, float]:
    if not atom_row:
        return {}
    return {
        int(atom_id): float(impact)
        for atom_id, impact in top_doc_pairs(atom_row, append_count=head)
    }


def load_head_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[Any],
    max_head: int,
) -> dict[str, dict[str, dict[str, float]]]:
    ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        ids_by_dataset[entry.dataset].update(entry.baseline_docs[:max_head])

    result = {}
    for dataset, doc_ids in ids_by_dataset.items():
        eval_args = m720.build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=args.preserve_top_k,
        )
        raw = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids={str(doc_id) for doc_id in doc_ids},
        )
        result[dataset] = {
            doc_id: doc_atom_map(row, head=args.head_doc_atom_head)
            for doc_id, row in raw.items()
        }
    return result


def add_head_features(
    features: dict[str, float],
    *,
    doc_atoms: dict[str, dict[str, float]],
    entry: Any,
    head_size: int,
    selected: list[dict[str, Any]],
) -> None:
    atom_contrib_abs = []
    atom_contrib_signed = []
    atom_support_counts = []
    atom_positive_counts = []
    atom_negative_counts = []
    atom_max_abs = []

    head_docs = entry.baseline_docs[:head_size]
    for row in selected:
        atom_id = int(row['atom_id'])
        query_impact = m1283.finite(row['candidate'].get('impact'))
        contribs = []
        for doc_id in head_docs:
            doc_impact = doc_atoms.get(str(doc_id), {}).get(atom_id)
            if doc_impact is None:
                continue
            contribs.append(query_impact * float(doc_impact))
        atom_support_counts.append(float(len(contribs)))
        atom_positive_counts.append(float(sum(value > 0.0 for value in contribs)))
        atom_negative_counts.append(float(sum(value < 0.0 for value in contribs)))
        atom_contrib_abs.append(sum(abs(value) for value in contribs))
        atom_contrib_signed.append(sum(contribs))
        atom_max_abs.append(max([abs(value) for value in contribs] or [0.0]))

    prefix = f'head{head_size}'
    m1283.add_basic_stats(features, f'{prefix}_support_count',
                          atom_support_counts)
    m1283.add_basic_stats(features, f'{prefix}_positive_count',
                          atom_positive_counts)
    m1283.add_basic_stats(features, f'{prefix}_negative_count',
                          atom_negative_counts)
    m1283.add_basic_stats(features, f'{prefix}_contrib_abs',
                          atom_contrib_abs)
    m1283.add_basic_stats(features, f'{prefix}_contrib_signed',
                          atom_contrib_signed)
    m1283.add_basic_stats(features, f'{prefix}_max_abs', atom_max_abs)


def build_query_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    datasets = m1283.parse_csv(args.datasets)
    head_sizes = parse_ints(args.head_doc_sizes)
    outcomes = m1283.load_m722_outcomes(datasets=datasets, root=args.m722_root)
    variant = m720.Variant(
        budget=args.budget,
        name=f'{args.score_name}_b{args.budget}_s{args.scale:g}',
        scale=args.scale,
        score_name=args.score_name,
    )
    m720.patch_imported_eval_helpers()
    rows = []
    with psycopg.connect(args.dsn) as conn:
        entries = m720.collect_entries(conn, args)
        doc_atoms = m720.load_pair_doc_atoms(conn, args=args, entries=entries)
        records = m720.build_atom_records(
            args=args,
            doc_atoms_by_dataset=doc_atoms,
            entries=entries,
        )
        target_model, risk_model, training = m720.train_pair_models(records)
        m720.score_records(
            records=records,
            risk_model=risk_model,
            target_model=target_model,
        )
        head_atoms = load_head_doc_atoms(
            conn,
            args=args,
            entries=entries,
            max_head=max(head_sizes),
        )
        by_entry, _entry_by_id = m720.group_records_by_entry(records)
        for entry in entries:
            key = (entry.dataset, entry.query.query_id)
            if key not in outcomes:
                continue
            selected = m1283.selected_records(
                entry=entry,
                records=by_entry[id(entry)],
                variant=variant,
            )
            row = m1283.query_feature_row(
                entry=entry,
                outcome=outcomes[key],
                selected=selected,
            )
            for head_size in head_sizes:
                add_head_features(
                    row['features'],
                    doc_atoms=head_atoms[entry.dataset],
                    entry=entry,
                    head_size=head_size,
                    selected=selected,
                )
            rows.append(row)
    metadata = {
        'head_doc_atom_head': args.head_doc_atom_head,
        'head_doc_sizes': head_sizes,
        'outcome_query_count': len(outcomes),
        'selected_query_count': len(rows),
        'training': training,
        'variant': variant.name,
    }
    return rows, metadata


def interpret(payload: dict[str, Any]) -> str:
    rank_auc = payload['lodo']['observable']['rank_harm']['auc']
    tradeoff_auc = payload['lodo']['observable']['tradeoff_among_gain']['auc']
    best_rank = payload['feature_auc']['observable']['rank_harm'][0]['auc']
    if rank_auc >= 0.70 or tradeoff_auc >= 0.70:
        return (
            'M1284 finds deployable head-support separability.  The next step '
            'should construct a head-neutral source and replay it natively.'
        )
    if best_rank >= 0.65:
        return (
            'M1284 finds only weak univariate head-support signal.  Treat it '
            'as a diagnostic ingredient, not enough for a head-risk gate.'
        )
    return (
        'M1284 rejects a simple head-support veto route.  Baseline-head atom '
        'support does not make M721b rank harm observable enough; the next '
        'source/interface must be more structural than head-risk filtering.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1284 Head-Support Harm Separability Audit',
        '',
        'M1284 adds baseline-head document support features to the M1283',
        'separability audit.  This tests whether M721b rank harm is explained',
        'by selected atoms perturbing the top head documents.',
        '',
        '## Configuration',
        '',
        f"- Variant: `{payload['metadata']['variant']}`",
        f"- Query rows: `{payload['metadata']['selected_query_count']}`",
        f"- Head doc sizes: `{payload['metadata']['head_doc_sizes']}`",
        '',
        '## LODO Separability',
        '',
        '| Feature group | Label | Queries | PositiveShare | AUC | Features |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for group_name, group_rows in payload['lodo'].items():
        for label, row in group_rows.items():
            lines.append(
                f"| `{group_name}` | `{label}` | {row['query_count']} | "
                f"{row['positive_share']:.4f} | {row['auc']:.4f} | "
                f"{row['feature_count']} |"
            )
    lines.extend([
        '',
        '## Best Observable Feature AUC',
        '',
        '| Label | Feature | Direction | AUC | RawAUC |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for label, rows in payload['feature_auc']['observable'].items():
        for row in rows[:10]:
            lines.append(
                f"| `{label}` | `{row['feature']}` | {row['direction']} | "
                f"{row['auc']:.4f} | {row['raw_auc']:.4f} |"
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
    rows, metadata = build_query_rows(args)
    payload = {
        'buckets': m1283.bucket_summary(rows),
        'config': {
            'datasets': m1283.parse_csv(args.datasets),
            'm722_root': str(args.m722_root),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_auc': {
            'diagnostic': {
                label: m1283.individual_feature_auc(
                    rows,
                    diagnostic=True,
                    label=label,
                )
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
            'observable': {
                label: m1283.individual_feature_auc(
                    rows,
                    diagnostic=False,
                    label=label,
                )
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
        },
        'lodo': {
            'diagnostic': {
                label: m1283.lodo_auc(rows, diagnostic=True, label=label)
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
            'observable': {
                label: m1283.lodo_auc(rows, diagnostic=False, label=label)
                for label in (
                    'rank_harm',
                    'safe_gain',
                    'tradeoff_among_gain',
                )
            },
        },
        'metadata': metadata,
        'query_rows': rows,
        'schema': 'm1284_head_support_harm_separability_v1',
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm1284_head_support_harm_separability.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm1284_head_support_harm_separability.md'
    )
    payload = evaluate(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    print(json.dumps({
        'interpretation': payload['interpretation'],
        'lodo_observable_rank_harm_auc': (
            payload['lodo']['observable']['rank_harm']['auc']
        ),
        'lodo_observable_tradeoff_auc': (
            payload['lodo']['observable']['tradeoff_among_gain']['auc']
        ),
        'output_json': str(output_json),
        'output_md': str(output_md),
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
