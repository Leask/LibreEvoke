#!/usr/bin/env python3
"""Audit pair/witness features for expanded-interface compression.

M1286 showed source-document coverage does not recover the M704 oracle gap.
M1287 asks whether richer witness identity helps: for every expanded candidate
atom, add features from the dense-boundary positive/negative witness documents
and train target/risk scorers before any native replay.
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
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import top_doc_pairs
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m706_budgeted_selector_failure import oracle_rows
from build_m675_retrieval_posting_teacher import load_doc_atoms
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m705_budgeted_set_selector import collect_dataset
from train_m705_budgeted_set_selector import QueryEntry


DEFAULT_OUTPUT_ROOT = Path('runs/m1287_pair_witness_selector_v1')
PAIR_FEATURES = (
    'pair_abs_delta',
    'pair_abs_ratio',
    'pair_candidate_align',
    'pair_count_delta',
    'pair_negative_abs',
    'pair_negative_count',
    'pair_negative_impact',
    'pair_net_impact',
    'pair_positive_abs',
    'pair_positive_count',
    'pair_positive_impact',
    'pair_positive_share',
    'pair_signed_count_delta',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit pair/witness feature selector compression.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument('--datasets', default='arguana,cqadupstack,fiqa,scidocs')
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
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
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--budgets', default='96,192,384')
    parser.add_argument('--risk-penalties', default='0,0.5,1')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def top_atom_map(
    atom_row: dict[str, Any] | None,
    *,
    head: int,
) -> dict[int, float]:
    if not atom_row:
        return {}
    return {
        int(atom_id): float(impact)
        for atom_id, impact in top_doc_pairs(atom_row, append_count=head)
    }


def load_pair_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[QueryEntry],
) -> dict[str, dict[str, dict[int, float]]]:
    ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        for row in entry.dense_rows:
            ids_by_dataset[entry.dataset].add(str(row['positive_doc_id']))
            ids_by_dataset[entry.dataset].add(str(row['negative_doc_id']))
    result = {}
    for dataset, doc_ids in ids_by_dataset.items():
        eval_args = build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=args.preserve_top_k,
        )
        raw = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids,
        )
        result[dataset] = {
            doc_id: top_atom_map(row, head=args.pair_doc_atom_head)
            for doc_id, row in raw.items()
        }
    return result


def pair_stats(
    *,
    doc_atoms: dict[str, dict[int, float]],
    entry: QueryEntry,
) -> dict[int, Counter[str]]:
    stats: dict[int, Counter[str]] = defaultdict(Counter)
    for row in entry.dense_rows[:entry.dense_rows.__len__()]:
        positive = doc_atoms.get(str(row['positive_doc_id']), {})
        negative = doc_atoms.get(str(row['negative_doc_id']), {})
        for atom_id, impact in positive.items():
            stats[atom_id]['positive_count'] += 1
            stats[atom_id]['positive_impact'] += impact
            stats[atom_id]['positive_abs'] += abs(impact)
        for atom_id, impact in negative.items():
            stats[atom_id]['negative_count'] += 1
            stats[atom_id]['negative_impact'] += impact
            stats[atom_id]['negative_abs'] += abs(impact)
    return stats


def pair_features(
    *,
    candidate_impact: float,
    stats: Counter[str],
) -> dict[str, float]:
    positive_count = float(stats['positive_count'])
    negative_count = float(stats['negative_count'])
    positive_impact = float(stats['positive_impact'])
    negative_impact = float(stats['negative_impact'])
    positive_abs = float(stats['positive_abs'])
    negative_abs = float(stats['negative_abs'])
    total_count = positive_count + negative_count
    net_impact = positive_impact - negative_impact
    return {
        'pair_abs_delta': positive_abs - negative_abs,
        'pair_abs_ratio': share(positive_abs, positive_abs + negative_abs),
        'pair_candidate_align': candidate_impact * net_impact,
        'pair_count_delta': positive_count - negative_count,
        'pair_negative_abs': negative_abs,
        'pair_negative_count': negative_count,
        'pair_negative_impact': negative_impact,
        'pair_net_impact': net_impact,
        'pair_positive_abs': positive_abs,
        'pair_positive_count': positive_count,
        'pair_positive_impact': positive_impact,
        'pair_positive_share': share(positive_count, total_count),
        'pair_signed_count_delta': (
            positive_count - negative_count
            if candidate_impact >= 0.0
            else negative_count - positive_count
        ),
    }


def collect_entries(args: argparse.Namespace) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    with psycopg.connect(args.dsn) as conn:
        for dataset in sorted(rows_by_dataset):
            entries.extend(collect_dataset(
                conn,
                args=args,
                dataset=dataset,
                rows_by_query=rows_by_dataset[dataset],
            ))
    return entries


def raw_feature_names(entries: list[QueryEntry]) -> list[str]:
    names = sorted({
        name
        for entry in entries
        for row in entry.candidate_rows
        for name in (row.get('features') or {})
    })
    return names


def row_features(
    row: dict[str, Any],
    *,
    names: list[str],
    pair: dict[str, float] | None,
) -> list[float]:
    features = row.get('features') or {}
    values = [finite(features.get(name)) for name in names]
    values.extend([
        abs(finite(row.get('impact'))),
        finite(row.get('impact')),
    ])
    if pair is not None:
        values.extend(finite(pair.get(name)) for name in PAIR_FEATURES)
    return values


def entry_pair_features(
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    entry: QueryEntry,
) -> dict[int, dict[str, float]]:
    stats = pair_stats(
        doc_atoms=doc_atoms_by_dataset[entry.dataset],
        entry=entry,
    )
    return {
        int(row['atom_id']): pair_features(
            candidate_impact=finite(row.get('impact')),
            stats=stats[int(row['atom_id'])],
        )
        for row in entry.candidate_rows
    }


def training_matrix(
    entries: list[QueryEntry],
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    feature_group: str,
    names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = []
    target = []
    risk = []
    use_pair = feature_group in {'pair', 'raw_pair'}
    use_raw = feature_group in {'raw', 'raw_pair'}
    for entry in entries:
        if entry.split != 'train':
            continue
        pair_by_atom = entry_pair_features(
            doc_atoms_by_dataset=doc_atoms_by_dataset,
            entry=entry,
        )
        for row in entry.candidate_rows:
            atom_id = int(row['atom_id'])
            raw_names = names if use_raw else []
            pair = pair_by_atom[atom_id] if use_pair else None
            matrix.append(row_features(row, names=raw_names, pair=pair))
            target.append(int(atom_id in entry.target_atoms))
            risk.append(int(atom_id in entry.negative_only_atoms))
    return (
        np.asarray(matrix, dtype=np.float64),
        np.asarray(target, dtype=np.int64),
        np.asarray(risk, dtype=np.int64),
    )


def fit_models(
    entries: list[QueryEntry],
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    feature_group: str,
    names: list[str],
) -> tuple[Any, Any, dict[str, Any]]:
    matrix, target, risk = training_matrix(
        entries,
        doc_atoms_by_dataset=doc_atoms_by_dataset,
        feature_group=feature_group,
        names=names,
    )
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    target_weight = np.where(
        target == 1,
        share(int((target == 0).sum()), max(1, int((target == 1).sum()))),
        1.0,
    )
    risk_weight = np.where(
        risk == 1,
        share(int((risk == 0).sum()), max(1, int((risk == 1).sum()))),
        1.0,
    )
    target_model = HistGradientBoostingClassifier(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=12871,
    )
    risk_model = HistGradientBoostingClassifier(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=12872,
    )
    target_model.fit(matrix, target, sample_weight=target_weight)
    risk_model.fit(matrix, risk, sample_weight=risk_weight)
    target_score = target_model.predict_proba(matrix)[:, 1]
    risk_score = risk_model.predict_proba(matrix)[:, 1]
    return target_model, risk_model, {
        'feature_count': int(matrix.shape[1]),
        'risk_auc': safe_auc(risk, risk_score),
        'risk_positive_share': share(int((risk == 1).sum()), risk.shape[0]),
        'row_count': int(matrix.shape[0]),
        'target_auc': safe_auc(target, target_score),
        'target_positive_share': share(int((target == 1).sum()), target.shape[0]),
    }


def score_entry_rows(
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    entry: QueryEntry,
    feature_group: str,
    names: list[str],
    risk_model: Any,
    target_model: Any,
) -> list[dict[str, Any]]:
    pair_by_atom = entry_pair_features(
        doc_atoms_by_dataset=doc_atoms_by_dataset,
        entry=entry,
    )
    use_pair = feature_group in {'pair', 'raw_pair'}
    use_raw = feature_group in {'raw', 'raw_pair'}
    rows = []
    matrix = []
    for row in entry.candidate_rows:
        atom_id = int(row['atom_id'])
        raw_names = names if use_raw else []
        pair = pair_by_atom[atom_id] if use_pair else None
        rows.append(dict(row))
        matrix.append(row_features(row, names=raw_names, pair=pair))
    if not matrix:
        return []
    matrix_np = np.nan_to_num(
        np.asarray(matrix, dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    target_scores = target_model.predict_proba(matrix_np)[:, 1]
    risk_scores = risk_model.predict_proba(matrix_np)[:, 1]
    for row, target_score, risk_score in zip(
        rows,
        target_scores,
        risk_scores,
        strict=False,
    ):
        row['m1287_target_score'] = float(target_score)
        row['m1287_risk_score'] = float(risk_score)
    return rows


def select_abs(entry: QueryEntry, budget: int) -> list[dict[str, Any]]:
    rows = list(entry.candidate_rows)
    rows.sort(key=lambda row: (
        -finite((row.get('features') or {}).get('abs_vote_sum')),
        int(row['atom_id']),
    ))
    return rows[:budget]


def select_model(
    rows: list[dict[str, Any]],
    *,
    budget: int,
    risk_penalty: float,
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -(
                finite(row.get('m1287_target_score'))
                - risk_penalty * finite(row.get('m1287_risk_score'))
            ),
            int(row['atom_id']),
        ),
    )
    return ordered[:budget]


def add_counter(
    counter: Counter[str],
    *,
    budget: int,
    entry: QueryEntry,
    name: str,
    oracle_selected: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> None:
    prefix = f'{name}.'
    selected_ids = {int(row['atom_id']) for row in selected}
    oracle_ids = {int(row['atom_id']) for row in oracle_selected}
    target = set(entry.target_atoms)
    risk = set(entry.negative_only_atoms)
    visible = {int(row['atom_id']) for row in entry.candidate_rows} & target
    counter[prefix + 'queries'] += 1
    counter[prefix + 'budget'] = budget
    counter[prefix + 'selected_atoms'] += len(selected_ids)
    counter[prefix + 'selected_negative_only'] += len(selected_ids & risk)
    counter[prefix + 'selected_oracle_overlap'] += len(selected_ids & oracle_ids)
    counter[prefix + 'selected_target'] += len(selected_ids & target)
    counter[prefix + 'target_atoms'] += len(target)
    counter[prefix + 'visible_target_atoms'] += len(visible)


def summarize(counter: Counter[str], name: str) -> dict[str, Any]:
    prefix = f'{name}.'
    selected = int(counter[prefix + 'selected_atoms'])
    target = int(counter[prefix + 'target_atoms'])
    visible = int(counter[prefix + 'visible_target_atoms'])
    return {
        'budget': int(counter[prefix + 'budget']),
        'negative_only_share': share(counter[prefix + 'selected_negative_only'], selected),
        'oracle_overlap_share': share(counter[prefix + 'selected_oracle_overlap'], selected),
        'queries': int(counter[prefix + 'queries']),
        'selected_atoms': selected,
        'target_atoms': target,
        'target_recall': share(counter[prefix + 'selected_target'], target),
        'target_share': share(counter[prefix + 'selected_target'], selected),
        'target_visibility': share(visible, target),
        'visible_target_recall': share(counter[prefix + 'selected_target'], visible),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    entries = collect_entries(args)
    names = raw_feature_names(entries)
    with psycopg.connect(args.dsn) as conn:
        pair_doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
    models = {}
    model_stats = {}
    for group in ('raw', 'pair', 'raw_pair'):
        target_model, risk_model, stats = fit_models(
            entries,
            doc_atoms_by_dataset=pair_doc_atoms,
            feature_group=group,
            names=names,
        )
        models[group] = (target_model, risk_model)
        model_stats[group] = stats

    counter: Counter[str] = Counter()
    budgets = parse_ints(args.budgets)
    penalties = parse_floats(args.risk_penalties)
    for entry in entries:
        surface = 'train' if entry.split == 'train' else 'eval'
        oracle = oracle_rows(entry)
        for budget in budgets:
            add_counter(
                counter,
                budget=budget,
                entry=entry,
                name=f'{surface}:abs_vote_b{budget}',
                oracle_selected=oracle[:budget],
                selected=select_abs(entry, budget),
            )
        for group, (target_model, risk_model) in models.items():
            scored = score_entry_rows(
                doc_atoms_by_dataset=pair_doc_atoms,
                entry=entry,
                feature_group=group,
                names=names,
                risk_model=risk_model,
                target_model=target_model,
            )
            for budget in budgets:
                for penalty in penalties:
                    name = f'{surface}:{group}_risk{penalty:g}_b{budget}'
                    add_counter(
                        counter,
                        budget=budget,
                        entry=entry,
                        name=name,
                        oracle_selected=oracle[:budget],
                        selected=select_model(
                            scored,
                            budget=budget,
                            risk_penalty=penalty,
                        ),
                    )
    surfaces: dict[str, dict[str, Any]] = {'eval': {}, 'train': {}}
    for key in counter:
        if not key.endswith('.queries'):
            continue
        name = key[:-8]
        surface, variant = name.split(':', 1)
        surfaces[surface][variant] = summarize(counter, name)
    payload = {
        'config': {
            'budgets': list(budgets),
            'datasets': sorted(set(entry.dataset for entry in entries)),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(penalties),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm1287_pair_witness_selector_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def score_variant(row: dict[str, Any], baseline: dict[str, Any]) -> float:
    return (
        row['target_recall'] - baseline['target_recall']
        - 0.5 * max(0.0, row['negative_only_share'] - baseline['negative_only_share'])
    )


def best_rows(rows: dict[str, Any], *, baseline_name: str) -> list[tuple[str, Any]]:
    baseline = rows[baseline_name]
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -score_variant(item[1], baseline),
            -float(item[1]['target_recall']),
            float(item[1]['negative_only_share']),
            item[0],
        ),
    )
    return ranked


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    baseline = rows[baseline_name]
    best_name, best = best_rows(rows, baseline_name=baseline_name)[0]
    target_gain = best['target_recall'] - baseline['target_recall']
    risk_delta = best['negative_only_share'] - baseline['negative_only_share']
    if best_name != baseline_name and target_gain >= 0.05 and risk_delta <= 0.01:
        return (
            f'M1287 finds useful pair/witness compression: {best_name} '
            f'improves target recall by {target_gain:+.4f} with risk delta '
            f'{risk_delta:+.4f}.  Proceed to a small native replay gate.'
        )
    return (
        'M1287 does not find enough pair/witness compression lift.  Pair-level '
        'features are useful diagnostics, but this shallow target/risk scorer '
        'does not recover the M704 oracle gap enough for native replay.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1287 Pair/Witness Selector Audit',
        '',
        'M1287 adds dense-boundary positive/negative witness features to the',
        'expanded-interface selector and compares target recovery before',
        'native replay.',
        '',
        '## Model Stats',
        '',
        '| Group | Rows | Features | TargetAUC | RiskAUC | TargetShare | RiskShare |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for group, stats in payload['model_stats'].items():
        lines.append(
            f"| `{group}` | {stats['row_count']} | {stats['feature_count']} | "
            f"{stats['target_auc']:.6f} | {stats['risk_auc']:.6f} | "
            f"{stats['target_positive_share']:.6f} | "
            f"{stats['risk_positive_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Eval Frontier',
        '',
        '| Variant | Budget | TargetRecall | VisibleRecall | TargetVis | '
        'NegOnly | OracleOverlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    for name, row in best_rows(rows, baseline_name=baseline_name)[:18]:
        lines.append(
            f"| `{name}` | {row['budget']} | "
            f"{row['target_recall']:.6f} | "
            f"{row['visible_target_recall']:.6f} | "
            f"{row['target_visibility']:.6f} | "
            f"{row['negative_only_share']:.6f} | "
            f"{row['oracle_overlap_share']:.6f} |"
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


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm1287_pair_witness_selector.json'
    output_md = args.output_md or args.output_root / 'm1287_pair_witness_selector.md'
    payload = evaluate(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    rows = payload['surfaces']['eval']
    baseline_name = 'abs_vote_b384' if 'abs_vote_b384' in rows else 'abs_vote_b192'
    best_name, best = best_rows(rows, baseline_name=baseline_name)[0]
    print(json.dumps({
        'best_eval_target_recall': best['target_recall'],
        'best_eval_variant': best_name,
        'interpretation': payload['interpretation'],
        'output_json': str(output_json),
        'output_md': str(output_md),
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
