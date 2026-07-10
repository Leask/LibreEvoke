#!/usr/bin/env python3
"""M1147 single-surface boundary atom teacher feasibility audit.

M1146 showed that protected-tail behavior should not be distilled by
subtracting M1129 and M1137 query atoms.  M1147 keeps one frozen namespace
(M1129) and asks whether qrels-positive documents inserted by the M1143 oracle
have a direct atom path against displaced non-relevant boundary documents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1144_native_tail_gate_features import DEFAULT_ATOM_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_BASE_SCHEMA
from audit_m1144_native_tail_gate_features import DEFAULT_DSN
from audit_m1144_native_tail_gate_features import DEFAULT_INPUT_ROOT
from audit_m1144_native_tail_gate_features import DEFAULT_LABEL_ROOT
from audit_m1144_native_tail_gate_features import make_stream_namespace
from audit_m1144_native_tail_gate_features import parse_csv
from audit_m1146_protected_tail_atom_transcodability import ACTION_PROTECT_K
from audit_m1146_protected_tail_atom_transcodability import atom_dict
from audit_m1146_protected_tail_atom_transcodability import fetch_atom_rows
from audit_m1146_protected_tail_atom_transcodability import load_oracle_choices
from audit_m1146_protected_tail_atom_transcodability import mean
from audit_m1146_protected_tail_atom_transcodability import score_mean
from evaluate_m1142_native_protected_tail_pg import load_query_map
from evaluate_m1142_native_protected_tail_pg import order_rows
from evaluate_m1142_native_protected_tail_pg import protected_tail_order
from evaluate_m1142_native_protected_tail_pg import stream_feature_rows
from evaluate_p1_native_atoms_pg import load_qrels
from run_m1142_shared15_table_replay import fetch_doc_tables
from run_m1142_shared15_table_replay import safe_name


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1147_single_surface_boundary_atom_teacher_v1',
)
DEFAULT_ATOM_SCHEMA = 'ii42_m1142'
TOP_ATOMS = (4, 8, 16, 32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit single-surface boundary atom teacher feasibility.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--atom-schema', default=DEFAULT_ATOM_SCHEMA)
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument('--label-root', type=Path, default=DEFAULT_LABEL_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def doc_list(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row['doc_id']) for row in rows]


def mean_doc_atom_values(
    docs: dict[str, dict[int, float]],
    doc_ids: set[str],
) -> dict[int, float]:
    if not doc_ids:
        return {}
    sums: dict[int, float] = {}
    counts = 0
    for doc_id in doc_ids:
        atoms = docs.get(doc_id)
        if not atoms:
            continue
        counts += 1
        for atom_id, impact in atoms.items():
            sums[atom_id] = sums.get(atom_id, 0.0) + impact
    if counts == 0:
        return {}
    return {atom_id: value / counts for atom_id, value in sums.items()}


def atom_gain_rows(
    docs: dict[str, dict[int, float]],
    positives: set[str],
    negatives: set[str],
) -> list[tuple[int, float]]:
    positive_mean = mean_doc_atom_values(docs, positives)
    negative_mean = mean_doc_atom_values(docs, negatives)
    gains = []
    for atom_id in sorted(set(positive_mean) | set(negative_mean)):
        gain = positive_mean.get(atom_id, 0.0) - negative_mean.get(atom_id, 0.0)
        if gain > 0.0:
            gains.append((atom_id, gain))
    gains.sort(key=lambda item: (item[1], item[0]), reverse=True)
    return gains


def score_with_delta(
    *,
    query_atoms: dict[int, float],
    delta_atoms: list[tuple[int, float]],
    docs: dict[str, dict[int, float]],
    positives: set[str],
    negatives: set[str],
) -> tuple[float, float]:
    before = score_mean(query_atoms, docs, positives) - score_mean(
        query_atoms,
        docs,
        negatives,
    )
    moved_query = dict(query_atoms)
    for atom_id, gain in delta_atoms:
        moved_query[atom_id] = moved_query.get(atom_id, 0.0) + gain
    after = score_mean(moved_query, docs, positives) - score_mean(
        moved_query,
        docs,
        negatives,
    )
    return before, after


def top_atom_stats(
    *,
    query_atoms: dict[int, float],
    gains: list[tuple[int, float]],
    docs: dict[str, dict[int, float]],
    positives: set[str],
    negatives: set[str],
) -> dict[str, float]:
    out: dict[str, float] = {
        'positive_gain_atom_count': float(len(gains)),
        'top1_gain': gains[0][1] if gains else 0.0,
    }
    query_atom_ids = set(query_atoms)
    for top_k in TOP_ATOMS:
        selected = gains[:top_k]
        before, after = score_with_delta(
            query_atoms=query_atoms,
            delta_atoms=selected,
            docs=docs,
            positives=positives,
            negatives=negatives,
        )
        selected_ids = {atom_id for atom_id, _gain in selected}
        out[f'top{top_k}_gain_sum'] = sum(gain for _atom_id, gain in selected)
        out[f'top{top_k}_new_atom_rate'] = (
            len(selected_ids - query_atom_ids) / len(selected_ids)
            if selected_ids else 0.0
        )
        out[f'top{top_k}_margin_before'] = before
        out[f'top{top_k}_margin_after'] = after
        out[f'top{top_k}_margin_delta'] = after - before
    return out


def extract_dataset_rows(
    args: argparse.Namespace,
    *,
    conn: psycopg.Connection[Any],
    dataset: str,
    doc_table: str,
    choices: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    base_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1129',
    )
    tail_args = make_stream_namespace(
        args,
        dataset=dataset,
        doc_table=doc_table,
        run_name='m1137',
    )
    id_args = argparse.Namespace(
        limit_queries=0,
        query_id_field='id',
        query_ids_file=None,
    )
    base_queries = load_query_map(id_args, base_args.query_atoms_jsonl)
    tail_queries = load_query_map(id_args, tail_args.query_atoms_jsonl)
    qrels = load_qrels(conn, schema=args.base_schema, dataset=dataset)
    dataset_key = safe_name(dataset)
    base_atom_table = f'{dataset_key}_m1129_atoms'
    rows = []
    for query_id in sorted(set(base_queries) & set(tail_queries)):
        choice = choices.get((dataset, query_id), {}).get(
            'oracle_recall_gain',
            'abstain',
        )
        if choice not in ACTION_PROTECT_K:
            continue
        query_qrels = qrels.get(query_id, {})
        if not query_qrels:
            continue
        base_feature_rows = stream_feature_rows(
            conn,
            args=base_args,
            backend='table',
            doc_ord_map_table='',
            query=base_queries[query_id],
        )
        tail_feature_rows = stream_feature_rows(
            conn,
            args=tail_args,
            backend='table',
            doc_ord_map_table='',
            query=tail_queries[query_id],
        )
        base_ordered = order_rows(
            base_feature_rows,
            alpha=0.60,
            gamma=1.00,
            mode='m1132',
        )
        tail_ordered = order_rows(
            tail_feature_rows,
            alpha=0.50,
            gamma=0.50,
            mode='m1132',
        )
        base_docs = doc_list(base_ordered)
        tail_docs = doc_list(tail_ordered)
        candidate_docs = protected_tail_order(
            base_docs=base_docs,
            protect_top_k=ACTION_PROTECT_K[choice],
            tail_docs=tail_docs,
        )
        base_top100 = set(base_docs[:100])
        candidate_top100 = set(candidate_docs[:100])
        inserted = candidate_top100 - base_top100
        displaced = base_top100 - candidate_top100
        relevant = set(query_qrels)
        positive_docs = inserted & relevant
        negative_docs = displaced - relevant
        if not positive_docs or not negative_docs:
            rows.append({
                'action': choice,
                'dataset': dataset,
                'displaced_count': float(len(displaced)),
                'negative_docs': float(len(negative_docs)),
                'positive_docs': float(len(positive_docs)),
                'query_id': query_id,
                'status': 'no_boundary_pair',
            })
            continue
        needed = positive_docs | negative_docs
        doc_atoms = fetch_atom_rows(
            conn,
            schema=args.atom_schema,
            table=base_atom_table,
            doc_ids=needed,
        )
        gains = atom_gain_rows(doc_atoms, positive_docs, negative_docs)
        row = {
            'action': choice,
            'dataset': dataset,
            'displaced_count': float(len(displaced)),
            'negative_docs': float(len(negative_docs)),
            'positive_docs': float(len(positive_docs)),
            'query_id': query_id,
            'status': 'ok',
            'target_atoms_top32': [
                {'atom_id': atom_id, 'gain': gain}
                for atom_id, gain in gains[:32]
            ],
        }
        row.update(top_atom_stats(
            query_atoms=atom_dict(base_queries[query_id]),
            gains=gains,
            docs=doc_atoms,
            positives=positive_docs,
            negatives=negative_docs,
        ))
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [row for row in rows if row['status'] == 'ok']
    no_pair_rows = [row for row in rows if row['status'] != 'ok']
    summary: dict[str, Any] = {
        'event_count': len(rows),
        'no_boundary_pair_count': len(no_pair_rows),
        'ok_count': len(ok_rows),
    }
    if ok_rows:
        for key in (
            'positive_docs',
            'negative_docs',
            'positive_gain_atom_count',
            'top1_gain',
        ):
            summary[f'{key}_mean'] = mean([float(row[key]) for row in ok_rows])
        for top_k in TOP_ATOMS:
            summary[f'top{top_k}_gain_sum_mean'] = mean([
                float(row[f'top{top_k}_gain_sum']) for row in ok_rows
            ])
            summary[f'top{top_k}_new_atom_rate_mean'] = mean([
                float(row[f'top{top_k}_new_atom_rate']) for row in ok_rows
            ])
            summary[f'top{top_k}_margin_delta_mean'] = mean([
                float(row[f'top{top_k}_margin_delta']) for row in ok_rows
            ])
            summary[f'top{top_k}_margin_improve_rate'] = mean([
                1.0 if float(row[f'top{top_k}_margin_delta']) > 0.0 else 0.0
                for row in ok_rows
            ])
    by_dataset: dict[str, Any] = {}
    for dataset in sorted({row['dataset'] for row in rows}):
        dataset_rows = [row for row in rows if row['dataset'] == dataset]
        dataset_ok = [row for row in dataset_rows if row['status'] == 'ok']
        by_dataset[dataset] = {
            'event_count': len(dataset_rows),
            'ok_count': len(dataset_ok),
            'top8_margin_delta_mean': mean([
                float(row['top8_margin_delta']) for row in dataset_ok
            ]),
            'top8_margin_improve_rate': mean([
                1.0 if float(row['top8_margin_delta']) > 0.0 else 0.0
                for row in dataset_ok
            ]),
        }
    summary['by_dataset'] = by_dataset
    return summary


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        '# M1147 Single-Surface Boundary Atom Teacher Audit',
        '',
        'This audit uses only the frozen M1129 atom namespace.  It checks',
        'whether M1143 recall-gain oracle insertions expose qrels-positive',
        'boundary documents that can be promoted by positive atom margins',
        'against displaced non-relevant documents.',
        '',
        f'- event_count: `{summary["event_count"]}`',
        f'- ok_count: `{summary["ok_count"]}`',
        f'- no_boundary_pair_count: `{summary["no_boundary_pair_count"]}`',
        '',
        '## Top Atom Feasibility',
        '',
        '| Top K | Gain sum mean | New atom rate | Margin delta mean | Improve rate |',
        '| ---: | ---: | ---: | ---: | ---: |',
    ]
    for top_k in TOP_ATOMS:
        lines.append(
            f'| {top_k} | '
            f'{summary.get(f"top{top_k}_gain_sum_mean", 0.0):.6f} | '
            f'{summary.get(f"top{top_k}_new_atom_rate_mean", 0.0):.6f} | '
            f'{summary.get(f"top{top_k}_margin_delta_mean", 0.0):+.6f} | '
            f'{summary.get(f"top{top_k}_margin_improve_rate", 0.0):.6f} |'
        )
    lines.extend([
        '',
        '## Dataset Breakdown',
        '',
        '| Dataset | Events | OK | Top8 margin delta | Top8 improve rate |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in summary['by_dataset'].items():
        lines.append(
            f'| `{dataset}` | {row["event_count"]} | {row["ok_count"]} | '
            f'{row["top8_margin_delta_mean"]:+.6f} | '
            f'{row["top8_margin_improve_rate"]:.6f} |'
        )
    lines.extend([
        '',
        '## Interpretation Hints',
        '',
        '- High OK coverage means the protected-tail oracle can be translated',
        '  into same-surface supervised boundary pairs.',
        '- High new-atom rate means the compiler must generate or admit atoms,',
        '  not only rescale the current query atoms.',
        '- If margin improve rate is high, the next step can train an atom',
        '  delta compiler from this teacher surface.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    choices = load_oracle_choices(args.label_root)
    doc_tables = fetch_doc_tables(args)
    requested = parse_csv(args.datasets)
    if requested:
        requested_set = set(requested)
        doc_tables = {
            dataset: table
            for dataset, table in doc_tables.items()
            if dataset in requested_set
        }
    rows = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, doc_table in sorted(doc_tables.items()):
            rows.extend(extract_dataset_rows(
                args,
                conn=conn,
                dataset=dataset,
                doc_table=doc_table,
                choices=choices,
            ))
    summary = summarize(rows)
    payload = {
        'rows': rows,
        'schema': 'm1147_single_surface_boundary_atom_teacher_v1',
        'summary': summary,
    }
    (args.output_root / 'teacher_rows.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
