#!/usr/bin/env python3
"""Audit pair-interaction features for target-set recovery.

M715 showed that small target-like atom sets can move dense-boundary pairs.
M716-M718 showed scalar candidate-row selectors fail to recover those sets on
held-out queries. M719 adds direct interaction features from dense-boundary
positive/negative document atoms and measures whether they separate target
atoms from negative-only atoms before any native replay or deeper training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from build_m675_retrieval_posting_teacher import load_doc_atoms
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m719_pair_interaction_features_v1')
PAIR_FEATURE_NAMES = (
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


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    score_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M719 pair-interaction features.',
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
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--budgets', default='16,32,64')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    score_names = (
        'candidate_order',
        'pair_candidate_align',
        'pair_count_delta',
        'pair_hgb_rp0',
        'pair_hgb_rp05',
        'pair_hgb_rp1',
        'pair_net_impact',
        'pair_positive_share',
    )
    return [
        Variant(
            budget=budget,
            name=f'{score_name}_b{budget}',
            score_name=score_name,
        )
        for score_name in score_names
        for budget in parse_ints(args.budgets)
    ]


def collect_entries(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
) -> list[QueryEntry]:
    datasets = set(parse_csv(args.datasets)) if args.datasets else None
    rows_by_dataset = load_boundary_rows(args.training_rows, datasets=datasets)
    entries = []
    for dataset in sorted(rows_by_dataset):
        entries.extend(collect_dataset(
            conn,
            args=args,
            dataset=dataset,
            rows_by_query=rows_by_dataset[dataset],
        ))
    return entries


def load_pair_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[QueryEntry],
) -> dict[str, dict[str, dict[str, Any]]]:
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
        result[dataset] = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids,
        )
    return result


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


def pair_support_stats(
    *,
    doc_atoms: dict[str, dict[str, Any]],
    entry: QueryEntry,
    head: int,
) -> dict[int, Counter[str]]:
    stats: dict[int, Counter[str]] = defaultdict(Counter)
    for row in entry.dense_rows:
        positive = top_atom_map(
            doc_atoms.get(str(row['positive_doc_id'])),
            head=head,
        )
        negative = top_atom_map(
            doc_atoms.get(str(row['negative_doc_id'])),
            head=head,
        )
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


def build_atom_records(
    *,
    args: argparse.Namespace,
    doc_atoms_by_dataset: dict[str, dict[str, dict[str, Any]]],
    entries: list[QueryEntry],
) -> list[dict[str, Any]]:
    records = []
    for entry in entries:
        stats_by_atom = pair_support_stats(
            doc_atoms=doc_atoms_by_dataset[entry.dataset],
            entry=entry,
            head=args.pair_doc_atom_head,
        )
        target_atoms = set(entry.target_atoms)
        negative_only = set(entry.negative_only_atoms)
        for rank, row in enumerate(entry.candidate_rows, start=1):
            atom_id = int(row['atom_id'])
            impact = float(row.get('impact') or 0.0)
            features = pair_features(
                candidate_impact=impact,
                stats=stats_by_atom[atom_id],
            )
            records.append({
                'atom_id': atom_id,
                'dataset': entry.dataset,
                'entry': entry,
                'features': features,
                'is_negative_only': atom_id in negative_only,
                'is_target': atom_id in target_atoms,
                'rank': rank,
                'split': entry.split,
            })
    return records


def train_pair_models(records: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    train_rows = [row for row in records if row['split'] == 'train']
    matrix = np.asarray([
        [float(row['features'][name]) for name in PAIR_FEATURE_NAMES]
        for row in train_rows
    ], dtype=np.float64)
    target = np.asarray([int(row['is_target']) for row in train_rows],
                        dtype=np.int64)
    risk = np.asarray([int(row['is_negative_only']) for row in train_rows],
                      dtype=np.int64)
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
        random_state=7191,
    )
    risk_model = HistGradientBoostingClassifier(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=7192,
    )
    target_model.fit(matrix, target, sample_weight=target_weight)
    risk_model.fit(matrix, risk, sample_weight=risk_weight)
    target_scores = target_model.predict_proba(matrix)[:, 1]
    risk_scores = risk_model.predict_proba(matrix)[:, 1]
    return target_model, risk_model, {
        'feature_names': PAIR_FEATURE_NAMES,
        'risk_auc': safe_auc(risk, risk_scores),
        'risk_positive_share': share(int((risk == 1).sum()), risk.shape[0]),
        'target_auc': safe_auc(target, target_scores),
        'target_positive_share': share(
            int((target == 1).sum()),
            target.shape[0],
        ),
        'train_rows': int(matrix.shape[0]),
    }


def score_records(
    *,
    records: list[dict[str, Any]],
    risk_model: Any,
    target_model: Any,
) -> None:
    if not records:
        return
    matrix = np.asarray([
        [float(row['features'][name]) for name in PAIR_FEATURE_NAMES]
        for row in records
    ], dtype=np.float64)
    target_scores = target_model.predict_proba(matrix)[:, 1]
    risk_scores = risk_model.predict_proba(matrix)[:, 1]
    for row, target_score, risk_score in zip(
        records,
        target_scores,
        risk_scores,
        strict=False,
    ):
        features = row['features']
        row['scores'] = {
            'candidate_order': -float(row['rank']),
            'pair_candidate_align': float(features['pair_candidate_align']),
            'pair_count_delta': float(features['pair_count_delta']),
            'pair_hgb_rp0': float(target_score),
            'pair_hgb_rp05': float(target_score) - 0.5 * float(risk_score),
            'pair_hgb_rp1': float(target_score) - float(risk_score),
            'pair_net_impact': float(features['pair_net_impact']),
            'pair_positive_share': float(features['pair_positive_share']),
        }


def add_selection(
    counter: Counter[str],
    *,
    entry: QueryEntry,
    selected: list[dict[str, Any]],
) -> None:
    selected_count = len(selected)
    target_count = sum(1 for row in selected if row['is_target'])
    risk_count = sum(1 for row in selected if row['is_negative_only'])
    counter['queries'] += 1
    counter['selected_atoms'] += selected_count
    counter['selected_target_atoms'] += target_count
    counter['selected_negative_only_atoms'] += risk_count
    counter['target_atoms'] += len(entry.target_atoms)


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    selected = int(counter['selected_atoms'])
    target_atoms = int(counter['target_atoms'])
    return {
        'queries': int(counter['queries']),
        'selected_atoms': selected,
        'selected_negative_only_share': share(
            counter['selected_negative_only_atoms'],
            selected,
        ),
        'selected_target_share': share(
            counter['selected_target_atoms'],
            selected,
        ),
        'target_atoms': target_atoms,
        'target_visibility_share': share(
            counter['selected_target_atoms'],
            target_atoms,
        ),
    }


def evaluate_selection(
    *,
    records: list[dict[str, Any]],
    variant_rows: list[Variant],
) -> dict[str, Any]:
    by_entry: dict[int, list[dict[str, Any]]] = defaultdict(list)
    entry_by_id = {}
    for row in records:
        key = id(row['entry'])
        by_entry[key].append(row)
        entry_by_id[key] = row['entry']
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    for key, rows in by_entry.items():
        entry = entry_by_id[key]
        for variant in variant_rows:
            ordered = sorted(
                rows,
                key=lambda row: (
                    -float(row['scores'][variant.score_name]),
                    int(row['rank']),
                    int(row['atom_id']),
                ),
            )
            selected = ordered[:variant.budget]
            surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
            surfaces.append('dataset:' + entry.dataset)
            for surface in surfaces:
                add_selection(
                    counters[surface][variant.name],
                    entry=entry,
                    selected=selected,
                )
    return {
        surface: {
            variant.name: summarize_counter(rows[variant.name])
            for variant in variant_rows
        }
        for surface, rows in counters.items()
    }


def feature_auc_rows(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows = {}
    for surface in ('train', 'eval', 'all'):
        selected = [
            row for row in records
            if (
                surface == 'all'
                or (surface == 'train' and row['split'] == 'train')
                or (surface == 'eval' and row['split'] != 'train')
            )
        ]
        target = np.asarray([int(row['is_target']) for row in selected])
        risk = np.asarray([int(row['is_negative_only']) for row in selected])
        rows[surface] = {}
        for name in PAIR_FEATURE_NAMES:
            scores = np.asarray([
                float(row['features'][name]) for row in selected
            ])
            rows[surface][name] = {
                'risk_auc_negative_score': safe_auc(risk, -scores),
                'target_auc': safe_auc(target, scores),
            }
    return rows


def best_rows(rows: dict[str, Any], limit: int = 12) -> list[tuple[str, Any]]:
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -float(item[1]['target_visibility_share']),
            float(item[1]['selected_negative_only_share']),
            -float(item[1]['selected_target_share']),
            item[0],
        ),
    )
    return ranked[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    target_recall = float(row['target_visibility_share'])
    negative = float(row['selected_negative_only_share'])
    if target_recall >= 0.30 and negative <= 0.10:
        return (
            f'M719 finds promising pair-interaction separation: {name} reaches '
            f'eval target recall {target_recall:.6f} with negative-only '
            f'{negative:.6f}. Train a native-gated selector on these features.'
        )
    return (
        f'M719 does not find enough pair-interaction separation. Best {name} '
        f'reaches eval target recall {target_recall:.6f} with negative-only '
        f'{negative:.6f}.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        entries = collect_entries(conn, args)
        doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
        records = build_atom_records(
            args=args,
            doc_atoms_by_dataset=doc_atoms,
            entries=entries,
        )
        target_model, risk_model, training = train_pair_models(records)
        score_records(
            records=records,
            risk_model=risk_model,
            target_model=target_model,
        )
        surfaces = evaluate_selection(records=records, variant_rows=variant_rows)
    datasets = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': parse_csv(args.datasets),
            'limit_queries': args.limit_queries,
            'pair_doc_atom_head': args.pair_doc_atom_head,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'feature_auc': feature_auc_rows(records),
        'schema': 'm719_pair_interaction_features_v1',
        'surfaces': {
            key: value
            for key, value in surfaces.items()
            if key in {'eval', 'train', 'all'}
        },
        'training': training,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def render_variant_table(lines: list[str], rows: dict[str, Any]) -> None:
    lines.extend([
        '| Variant | Queries | Target recall | Target selected | Negative-only |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_rows(rows, limit=12):
        lines.append(
            f"| `{name}` | {row['queries']} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_target_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )


def render_auc_table(lines: list[str], rows: dict[str, Any], surface: str) -> None:
    ranked = sorted(
        rows[surface].items(),
        key=lambda item: -float(item[1]['target_auc']),
    )[:12]
    lines.extend([
        f'## {surface.title()} Feature AUC',
        '',
        '| Feature | Target AUC | Risk AUC with negative score |',
        '| --- | ---: | ---: |',
    ])
    for name, row in ranked:
        lines.append(
            f"| `{name}` | {row['target_auc']:.6f} | "
            f"{row['risk_auc_negative_score']:.6f} |"
        )
    lines.append('')


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M719 Pair-Interaction Feature Audit',
        '',
        (
            'M719 adds direct dense-boundary positive/negative document atom '
            'interaction features and measures target-set recovery before any '
            'native scorer replay or deeper training.'
        ),
        '',
        '## Training',
        '',
        f"- Train rows: {payload['training']['train_rows']}",
        f"- Target positive share: {payload['training']['target_positive_share']:.6f}",
        f"- Pair-HGB target AUC: {payload['training']['target_auc']:.6f}",
        f"- Risk positive share: {payload['training']['risk_positive_share']:.6f}",
        f"- Pair-HGB risk AUC: {payload['training']['risk_auc']:.6f}",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Selection Surface',
            '',
        ])
        render_variant_table(lines, payload['surfaces'][surface])
        lines.append('')
    render_auc_table(lines, payload['feature_auc'], 'eval')
    render_auc_table(lines, payload['feature_auc'], 'train')
    lines.extend([
        '## Dataset Surfaces',
        '',
    ])
    for dataset, rows in sorted(payload['datasets'].items()):
        lines.extend([
            f'### {dataset}',
            '',
        ])
        render_variant_table(lines, rows)
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = args.output_root / 'm719_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm719_report.md'
    payload = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(args.output_md, payload)
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
