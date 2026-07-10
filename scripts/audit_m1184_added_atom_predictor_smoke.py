#!/usr/bin/env python3
"""M1184 smoke test for tail-added query atom predictability.

M1183 showed that useful tail-added query atom contribution is pair-level
concentrated.  M1184 asks whether those atoms are predictable from base query
atoms without using dataset-specific thresholds or an oracle at evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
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
from audit_m1183_added_query_atom_concentration import contribution_rows
from run_m1142_shared15_table_replay import fetch_doc_tables


DEFAULT_OUTPUT_ROOT = Path('runs/m1184_added_atom_predictor_smoke_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke test predictability of useful tail-added atoms.',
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
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--predict-k', type=int, default=3)
    parser.add_argument('--target-k', type=int, default=3)
    parser.add_argument('--harm-lambda', type=float, default=1.0)
    parser.add_argument('--prior-weight', type=float, default=0.05)
    parser.add_argument('--k', type=int, default=5000)
    parser.add_argument('--semantic-candidate-k', type=int, default=5000)
    parser.add_argument('--bm25-candidate-k', type=int, default=5000)
    return parser.parse_args()


def stable_fold(dataset: str, query_id: str, folds: int) -> int:
    key = f'{dataset}::{query_id}'.encode('utf-8')
    value = int(hashlib.md5(key, usedforsecurity=False).hexdigest()[:8], 16)
    return value % folds


def build_pair_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    pairs = selected_pairs(args)
    for idx, pair in enumerate(pairs):
        pair['pair_uid'] = idx
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_dataset[str(pair['dataset'])].append(pair)

    doc_tables = fetch_doc_tables(args)
    records = []
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_pairs in sorted(by_dataset.items()):
            if dataset not in doc_tables:
                continue
            doc_table = doc_tables[dataset]
            needed_docs = {
                str(pair['pos_doc_id'])
                for pair in dataset_pairs
            } | {
                str(pair['neg_doc_id'])
                for pair in dataset_pairs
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
            for pair in dataset_pairs:
                query_id = str(pair['query_id'])
                rows = contribution_rows(
                    pair,
                    base_queries=base_queries,
                    tail_queries=tail_queries,
                    tail_docs=tail_docs,
                )
                if not rows or query_id not in base_queries:
                    continue
                sign = expected_sign(str(pair['source']))
                contrib_by_atom = {
                    int(row['atom_id']): float(row['expected_signed_contribution'])
                    for row in rows
                }
                positive_atoms = [
                    (atom_id, score)
                    for atom_id, score in contrib_by_atom.items()
                    if score > 0.0
                ]
                negative_atoms = [
                    (atom_id, abs(score))
                    for atom_id, score in contrib_by_atom.items()
                    if score < 0.0
                ]
                positive_atoms.sort(key=lambda item: item[1], reverse=True)
                negative_atoms.sort(key=lambda item: item[1], reverse=True)
                records.append({
                    'base_atoms': dict(base_queries[query_id]),
                    'contrib_by_atom': contrib_by_atom,
                    'dataset': dataset,
                    'fold': stable_fold(dataset, query_id, args.folds),
                    'negative_atoms': negative_atoms,
                    'pair_uid': int(pair['pair_uid']),
                    'positive_atoms': positive_atoms,
                    'query_id': query_id,
                    'source': str(pair['source']),
                    'expected_sign': sign,
                })
    return records


def train_model(
    records: list[dict[str, Any]],
    *,
    fold: int,
    target_k: int,
) -> dict[str, Any]:
    pos_prior: Counter[int] = Counter()
    risk_prior: Counter[int] = Counter()
    pos_map: dict[int, Counter[int]] = defaultdict(Counter)
    risk_map: dict[int, Counter[int]] = defaultdict(Counter)

    for row in records:
        if int(row['fold']) == fold:
            continue
        base_atoms = list(row['base_atoms'].keys())
        if row['source'] == 'rank_teacher_positive':
            targets = row['positive_atoms'][:target_k]
            for atom_id, value in targets:
                pos_prior[int(atom_id)] += float(value)
                for base_atom in base_atoms:
                    pos_map[int(base_atom)][int(atom_id)] += float(value)
        elif row['source'] == 'harm_penalty':
            risks = row['negative_atoms'][:target_k]
            for atom_id, value in risks:
                risk_prior[int(atom_id)] += float(value)
                for base_atom in base_atoms:
                    risk_map[int(base_atom)][int(atom_id)] += float(value)

    return {
        'pos_map': pos_map,
        'pos_prior': pos_prior,
        'risk_map': risk_map,
        'risk_prior': risk_prior,
    }


def predict_frequency(model: dict[str, Any], predict_k: int) -> list[int]:
    return [
        int(atom_id)
        for atom_id, _value in model['pos_prior'].most_common(predict_k)
    ]


def predict_cooccurrence(
    model: dict[str, Any],
    base_atoms: dict[int, float],
    *,
    harm_lambda: float,
    predict_k: int,
    prior_weight: float,
    use_harm: bool,
) -> list[int]:
    scores: Counter[int] = Counter()
    candidates: set[int] = set()
    for base_atom, weight in base_atoms.items():
        atom_weight = abs(float(weight))
        for atom_id, value in model['pos_map'].get(int(base_atom), {}).items():
            scores[int(atom_id)] += atom_weight * float(value)
            candidates.add(int(atom_id))
        if not use_harm:
            continue
        for atom_id, value in model['risk_map'].get(int(base_atom), {}).items():
            scores[int(atom_id)] -= harm_lambda * atom_weight * float(value)
            candidates.add(int(atom_id))
    for atom_id, value in model['pos_prior'].items():
        scores[int(atom_id)] += prior_weight * float(value)
        candidates.add(int(atom_id))
    if use_harm:
        for atom_id, value in model['risk_prior'].items():
            scores[int(atom_id)] -= harm_lambda * prior_weight * float(value)
            candidates.add(int(atom_id))
    ranked = sorted(candidates, key=lambda atom_id: scores[atom_id], reverse=True)
    return ranked[:predict_k]


def evaluate_predictions(
    records: list[dict[str, Any]],
    predictions: dict[int, list[int]],
) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in records:
        predicted = predictions.get(int(row['pair_uid']), [])
        contrib = row['contrib_by_atom']
        realized = sum(float(contrib.get(atom_id, 0.0)) for atom_id in predicted)
        positive_mass = sum(value for _atom_id, value in row['positive_atoms'])
        recovered = sum(
            max(float(contrib.get(atom_id, 0.0)), 0.0)
            for atom_id in predicted
        )
        target_atoms = {
            int(atom_id)
            for atom_id, _value in row['positive_atoms'][:len(predicted)]
        }
        hit = bool(set(predicted) & target_atoms) if target_atoms else False
        by_source[str(row['source'])].append({
            'hit': 1.0 if hit else 0.0,
            'positive_mass': float(positive_mass),
            'realized': float(realized),
            'recovered_share': (
                float(recovered) / float(positive_mass)
                if positive_mass > 0.0 else 0.0
            ),
            'unsafe': 1.0 if realized < 0.0 else 0.0,
        })

    out = {}
    for source, rows in by_source.items():
        count = len(rows)
        out[source] = {
            'count': count,
            'hit_rate': mean([row['hit'] for row in rows]),
            'mean_positive_mass': mean([
                row['positive_mass'] for row in rows
            ]),
            'mean_realized_expected': mean([
                row['realized'] for row in rows
            ]),
            'mean_recovered_share': mean([
                row['recovered_share'] for row in rows
            ]),
            'unsafe_rate': mean([row['unsafe'] for row in rows]),
        }
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = build_pair_records(args)
    methods = {
        'frequency': {},
        'cooccurrence': {'use_harm': False},
        'harm_penalized_cooccurrence': {'use_harm': True},
    }
    predictions: dict[str, dict[int, list[int]]] = {
        method: {}
        for method in methods
    }

    for fold in range(args.folds):
        model = train_model(records, fold=fold, target_k=args.target_k)
        for row in records:
            if int(row['fold']) != fold:
                continue
            pair_uid = int(row['pair_uid'])
            predictions['frequency'][pair_uid] = predict_frequency(
                model,
                args.predict_k,
            )
            predictions['cooccurrence'][pair_uid] = predict_cooccurrence(
                model,
                row['base_atoms'],
                harm_lambda=args.harm_lambda,
                predict_k=args.predict_k,
                prior_weight=args.prior_weight,
                use_harm=False,
            )
            predictions['harm_penalized_cooccurrence'][pair_uid] = (
                predict_cooccurrence(
                    model,
                    row['base_atoms'],
                    harm_lambda=args.harm_lambda,
                    predict_k=args.predict_k,
                    prior_weight=args.prior_weight,
                    use_harm=True,
                )
            )

    return {
        'config': {
            'folds': args.folds,
            'harm_lambda': args.harm_lambda,
            'predict_k': args.predict_k,
            'prior_weight': args.prior_weight,
            'target_k': args.target_k,
        },
        'method_metrics': {
            method: evaluate_predictions(records, method_predictions)
            for method, method_predictions in predictions.items()
        },
        'record_count': len(records),
        'schema': 'm1184_added_atom_predictor_smoke_v1',
        'source_counts': dict(Counter(row['source'] for row in records)),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1184 Added Query Atom Predictor Smoke',
        '',
        'M1184 tests whether M1183 tail-added query atoms are predictable from',
        'base query atoms under query-heldout folds.',
        '',
        f'- record_count: `{payload["record_count"]}`',
        f'- source_counts: `{payload["source_counts"]}`',
        f'- config: `{payload["config"]}`',
        '',
        '## Method Metrics',
        '',
        '| Method | Source | Count | Hit | Recovered | Realized | Unsafe |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method, source_rows in payload['method_metrics'].items():
        for source, row in source_rows.items():
            lines.append(
                f'| `{method}` | `{source}` | {row["count"]} | '
                f'{row["hit_rate"]:.3f} | '
                f'{row["mean_recovered_share"]:.3f} | '
                f'{row["mean_realized_expected"]:.6f} | '
                f'{row["unsafe_rate"]:.3f} |'
            )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- A useful compiler smoke must beat `frequency` on positive recovered',
        '  share while keeping `harm_penalty` unsafe rate low.',
        '- If cooccurrence only improves positive recovery by increasing harm',
        '  unsafe rate, the branch should stop before model training.',
        '- This is not a native ranking metric. It is a cheap gate before any',
        '  heavier posting-compiler training.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'added_atom_predictor_smoke.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
