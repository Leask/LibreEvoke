#!/usr/bin/env python3
"""M1183 tail-added query atom concentration audit.

M1182 showed that M1129->M1137 movement is mostly joint interaction.  M1183
checks whether the tail-added query atoms that drive that interaction are
compact/repeatable enough to become a compiler target.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1182_atom_delta_decomposition import expected_sign
from audit_m1182_atom_delta_decomposition import fetch_doc_atoms
from audit_m1182_atom_delta_decomposition import read_query_atoms
from audit_m1182_atom_delta_decomposition import selected_pairs
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_OUTPUT_ROOT = Path('runs/m1183_added_query_atom_concentration_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit concentration of tail-added query atom contributions.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default='ii42_m1142')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument(
        '--m1177-root',
        type=Path,
        default=Path('runs/m1177_tail_rank_distill_supervision_v1'),
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--limit-pairs', type=int, default=0)
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def contribution_rows(
    pair: dict[str, Any],
    *,
    base_queries: dict[str, dict[int, float]],
    tail_queries: dict[str, dict[int, float]],
    tail_docs: dict[str, dict[int, float]],
) -> list[dict[str, Any]]:
    query_id = str(pair['query_id'])
    pos_id = str(pair['pos_doc_id'])
    neg_id = str(pair['neg_doc_id'])
    if query_id not in base_queries or query_id not in tail_queries:
        return []
    if pos_id not in tail_docs or neg_id not in tail_docs:
        return []
    sign = expected_sign(str(pair['source']))
    qb = base_queries[query_id]
    qt = tail_queries[query_id]
    dtp = tail_docs[pos_id]
    dtn = tail_docs[neg_id]
    rows = []
    for atom_id, q_weight in qt.items():
        if atom_id in qb:
            continue
        contribution = q_weight * (dtp.get(atom_id, 0.0) - dtn.get(atom_id, 0.0))
        if contribution == 0.0:
            continue
        rows.append({
            'aligned': sign * contribution > 0.0,
            'atom_id': atom_id,
            'contribution': contribution,
            'dataset': str(pair['dataset']),
            'expected_signed_contribution': sign * contribution,
            'query_id': query_id,
            'source': str(pair['source']),
        })
    return rows


def evaluate_dataset(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    pairs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    needed_docs = {
        str(pair['pos_doc_id'])
        for pair in pairs
    } | {
        str(pair['neg_doc_id'])
        for pair in pairs
    }
    base_ns = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_ns = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    base_queries = read_query_atoms(base_ns.query_atoms_jsonl)
    tail_queries = read_query_atoms(tail_ns.query_atoms_jsonl)
    tail_docs = fetch_doc_atoms(
        conn,
        relation=tail_ns.doc_atom_table,
        doc_ids=needed_docs,
    )
    atom_rows = []
    pair_rows = []
    for pair in pairs:
        rows = contribution_rows(
            pair,
            base_queries=base_queries,
            tail_queries=tail_queries,
            tail_docs=tail_docs,
        )
        atom_rows.extend(rows)
        abs_values = sorted(
            [abs(float(row['contribution'])) for row in rows],
            reverse=True,
        )
        total_abs = sum(abs_values)
        aligned_abs = sum(
            abs(float(row['contribution']))
            for row in rows
            if bool(row['aligned'])
        )
        pair_rows.append({
            'dataset': str(pair['dataset']),
            'nonzero_added_atom_count': len(rows),
            'query_id': str(pair['query_id']),
            'source': str(pair['source']),
            'top1_abs_share': abs_values[0] / total_abs if total_abs else 0.0,
            'top3_abs_share': sum(abs_values[:3]) / total_abs if total_abs else 0.0,
            'top5_abs_share': sum(abs_values[:5]) / total_abs if total_abs else 0.0,
            'aligned_abs_share': aligned_abs / total_abs if total_abs else 0.0,
        })
    return atom_rows, pair_rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def atom_concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_atom: dict[int, dict[str, Any]] = {}
    total_abs = 0.0
    aligned_abs = 0.0
    for row in rows:
        atom_id = int(row['atom_id'])
        contribution = float(row['contribution'])
        abs_value = abs(contribution)
        total_abs += abs_value
        if bool(row['aligned']):
            aligned_abs += abs_value
        if atom_id not in by_atom:
            by_atom[atom_id] = {
                'abs_contribution': 0.0,
                'aligned_abs_contribution': 0.0,
                'count': 0,
                'expected_signed_contribution': 0.0,
            }
        by_atom[atom_id]['abs_contribution'] += abs_value
        by_atom[atom_id]['count'] += 1
        by_atom[atom_id]['expected_signed_contribution'] += float(
            row['expected_signed_contribution'],
        )
        if bool(row['aligned']):
            by_atom[atom_id]['aligned_abs_contribution'] += abs_value
    top_atoms = sorted(
        by_atom.items(),
        key=lambda item: item[1]['abs_contribution'],
        reverse=True,
    )
    def share(top_k: int) -> float:
        if total_abs <= 0.0:
            return 0.0
        return sum(row['abs_contribution'] for _atom_id, row in top_atoms[:top_k]) / total_abs
    return {
        'aligned_abs_share': aligned_abs / total_abs if total_abs else 0.0,
        'atom_count': len(by_atom),
        'contribution_count': len(rows),
        'top10_abs_share': share(10),
        'top1_abs_share': share(1),
        'top50_abs_share': share(50),
        'top_atoms': [
            {
                'abs_contribution': value['abs_contribution'],
                'aligned_abs_share': (
                    value['aligned_abs_contribution'] / value['abs_contribution']
                    if value['abs_contribution'] else 0.0
                ),
                'atom_id': atom_id,
                'count': value['count'],
                'expected_signed_contribution': value[
                    'expected_signed_contribution'
                ],
            }
            for atom_id, value in top_atoms[:20]
        ],
        'total_abs_contribution': total_abs,
    }


def summarize_pair_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'mean_aligned_abs_share': mean([
            float(row['aligned_abs_share']) for row in rows
        ]),
        'mean_nonzero_added_atom_count': mean([
            float(row['nonzero_added_atom_count']) for row in rows
        ]),
        'mean_top1_abs_share': mean([
            float(row['top1_abs_share']) for row in rows
        ]),
        'mean_top3_abs_share': mean([
            float(row['top3_abs_share']) for row in rows
        ]),
        'mean_top5_abs_share': mean([
            float(row['top5_abs_share']) for row in rows
        ]),
        'pair_count': len(rows),
    }


def summarize(
    atom_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    atom_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    atom_by_dataset_source: dict[tuple[str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    pair_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in atom_rows:
        source = str(row['source'])
        dataset = str(row['dataset'])
        atom_by_source[source].append(row)
        atom_by_dataset_source[(dataset, source)].append(row)
    for row in pair_rows:
        pair_by_source[str(row['source'])].append(row)
    return {
        'atom_by_dataset_source': {
            f'{dataset}::{source}': atom_concentration(rows)
            for (dataset, source), rows in sorted(atom_by_dataset_source.items())
        },
        'atom_by_source': {
            source: atom_concentration(rows)
            for source, rows in sorted(atom_by_source.items())
        },
        'atom_contribution_count': len(atom_rows),
        'pair_by_source': {
            source: summarize_pair_rows(rows)
            for source, rows in sorted(pair_by_source.items())
        },
        'pair_count': len(pair_rows),
        'pair_source_counts': dict(Counter(str(row['source']) for row in pair_rows)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    pairs = selected_pairs(args)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_dataset[str(pair['dataset'])].append(pair)
    doc_tables = fetch_doc_tables(args)
    atom_rows = []
    pair_rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_pairs in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            atoms, pairs_out = evaluate_dataset(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_tables[dataset],
                pairs=dataset_pairs,
            )
            atom_rows.extend(atoms)
            pair_rows.extend(pairs_out)
    return {
        'atom_rows': atom_rows,
        'pair_rows': pair_rows,
        'schema': 'm1183_added_query_atom_concentration_v1',
        'summary': summarize(atom_rows, pair_rows),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M1183 Tail-Added Query Atom Concentration',
        '',
        'M1183 checks whether the tail-added query atoms that drive M1182 joint',
        'interaction are compact enough to become a compiler target.',
        '',
        f'- pair_count: `{summary["pair_count"]}`',
        f'- atom_contribution_count: `{summary["atom_contribution_count"]}`',
        f'- pair_source_counts: `{summary["pair_source_counts"]}`',
        '',
        '## Pair-Level Concentration',
        '',
        '| Source | Pairs | Nonzero atoms | Top1 | Top3 | Top5 | Aligned abs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in summary['pair_by_source'].items():
        lines.append(
            f'| `{source}` | {row["pair_count"]} | '
            f'{row["mean_nonzero_added_atom_count"]:.2f} | '
            f'{row["mean_top1_abs_share"]:.3f} | '
            f'{row["mean_top3_abs_share"]:.3f} | '
            f'{row["mean_top5_abs_share"]:.3f} | '
            f'{row["mean_aligned_abs_share"]:.3f} |'
        )
    lines.extend([
        '',
        '## Global Atom Concentration',
        '',
        '| Source | Atom count | Top1 | Top10 | Top50 | Aligned abs |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source, row in summary['atom_by_source'].items():
        lines.append(
            f'| `{source}` | {row["atom_count"]} | '
            f'{row["top1_abs_share"]:.3f} | '
            f'{row["top10_abs_share"]:.3f} | '
            f'{row["top50_abs_share"]:.3f} | '
            f'{row["aligned_abs_share"]:.3f} |'
        )
    lines.extend([
        '',
        '## Top Atoms',
        '',
        '| Source | Atom | Count | Abs contribution | Aligned abs | Signed contribution |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for source, group in summary['atom_by_source'].items():
        for atom in group['top_atoms'][:8]:
            lines.append(
                f'| `{source}` | {atom["atom_id"]} | {atom["count"]} | '
                f'{atom["abs_contribution"]:.6f} | '
                f'{atom["aligned_abs_share"]:.3f} | '
                f'{atom["expected_signed_contribution"]:+.6f} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- High pair-level top3/top5 concentration means the target may be',
        '  learnable as a small added-query-atom compiler.',
        '- Low global top-k concentration means the atoms are query-local rather',
        '  than a reusable static dictionary; train the generator, not a fixed',
        '  atom whitelist.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'added_query_atom_concentration.json').write_text(
        json.dumps({
            'schema': payload['schema'],
            'summary': payload['summary'],
        }, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'atom_by_source': payload['summary']['atom_by_source'],
        'pair_by_source': payload['summary']['pair_by_source'],
        'pair_count': payload['summary']['pair_count'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
