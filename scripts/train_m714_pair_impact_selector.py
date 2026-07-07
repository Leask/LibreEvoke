#!/usr/bin/env python3
"""Train a small selector on M713 single-atom pair-impact labels.

M713 found a weak target-specific movement signal, but selecting all atoms is
unsafe. M714 tests whether direct native pair-impact labels are learnable from
qrels-free atom features before scaling to deeper training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import load_boundary_rows
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import safe_auc
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from audit_m713_single_atom_pair_impact import atom_outcome
from audit_m713_single_atom_pair_impact import single_atom_query
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m686_atom_delta_compiler import ATOM_FEATURES
from train_m705_budgeted_set_selector import QueryEntry
from train_m705_budgeted_set_selector import collect_dataset


DEFAULT_OUTPUT_ROOT = Path('runs/m714_pair_impact_selector_v1')
EXTRA_FEATURES = (
    'candidate_abs_impact',
    'candidate_rank_log',
    'candidate_rank_recip',
    'candidate_signed_impact',
)
FEATURE_NAMES = (*ATOM_FEATURES, *EXTRA_FEATURES)


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    score_source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M714 pair-impact selector.',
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
    parser.add_argument('--capture-budget', type=int, default=384)
    parser.add_argument('--head-sample', type=int, default=8)
    parser.add_argument('--captured-target-sample', type=int, default=6)
    parser.add_argument('--missed-target-sample', type=int, default=18)
    parser.add_argument('--non-target-sample', type=int, default=8)
    parser.add_argument('--max-label-atoms-per-query', type=int, default=32)
    parser.add_argument('--scale', type=float, default=0.1)
    parser.add_argument('--budgets', default='2,4,8,16')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    rows = []
    for budget in parse_ints(args.budgets):
        rows.append(Variant(
            budget=budget,
            name=f'classifier_b{budget}',
            score_source='classifier',
        ))
        rows.append(Variant(
            budget=budget,
            name=f'regressor_b{budget}',
            score_source='regressor',
        ))
    return rows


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


def atom_feature_vector(row: dict[str, Any], rank: int) -> list[float]:
    features = row['features']
    values = [float(features[name]) for name in ATOM_FEATURES]
    impact = float(row.get('impact') or 0.0)
    values.extend([
        abs(impact),
        math.log1p(max(0, rank)),
        1.0 / max(1.0, float(rank)),
        impact,
    ])
    return values


def take_rows(
    rows: list[tuple[int, dict[str, Any]]],
    count: int,
) -> list[tuple[int, dict[str, Any]]]:
    if count <= 0:
        return []
    return rows[:count]


def sampled_rows(
    entry: QueryEntry,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    ranked_rows = list(enumerate(entry.candidate_rows, start=1))
    target_atoms = set(entry.target_atoms)

    captured_target = []
    missed_target = []
    selected_non_target = []
    head_other = []
    for rank, row in ranked_rows:
        atom_id = int(row['atom_id'])
        is_target = atom_id in target_atoms
        if is_target and rank <= args.capture_budget:
            captured_target.append((rank, row))
        elif is_target:
            missed_target.append((rank, row))
        elif rank <= args.capture_budget:
            selected_non_target.append((rank, row))
        if rank <= args.head_sample:
            head_other.append((rank, row))

    choices: list[tuple[str, int, dict[str, Any]]] = []
    choices.extend(
        ('missed_target', rank, row)
        for rank, row in take_rows(missed_target, args.missed_target_sample)
    )
    choices.extend(
        ('captured_target', rank, row)
        for rank, row in take_rows(captured_target, args.captured_target_sample)
    )
    choices.extend(
        ('selected_non_target', rank, row)
        for rank, row in take_rows(selected_non_target, args.non_target_sample)
    )
    choices.extend(
        ('head_other', rank, row)
        for rank, row in take_rows(head_other, args.head_sample)
    )

    samples = []
    seen = set()
    for group, rank, row in choices:
        atom_id = int(row['atom_id'])
        if atom_id in seen:
            continue
        seen.add(atom_id)
        current = dict(row)
        current['group'] = group
        current['rank'] = rank
        samples.append(current)
        if len(samples) >= args.max_label_atoms_per_query:
            break
    return samples


def label_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map: list[str],
    entry: QueryEntry,
    eval_args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows = []
    for row in sampled_rows(entry, args):
        generated = single_atom_query(
            args=args,
            atom_id=int(row['atom_id']),
            impact=float(row.get('impact') or 0.0),
            query=entry.query,
        )
        variant_rows_native = native_ranked_rows(
            conn,
            doc_ord_map=doc_ord_map,
            eval_args=eval_args,
            query=generated,
        )
        variant_ranks, variant_scores = ranking_maps(variant_rows_native)
        pair_counts = pair_counts_for_rows(
            baseline_ranks=entry.baseline_ranks,
            baseline_scores=entry.baseline_scores,
            rows=entry.dense_rows,
            variant_ranks=variant_ranks,
            variant_scores=variant_scores,
        )
        outcome = atom_outcome(pair_counts)
        rows.append({
            'atom_id': int(row['atom_id']),
            'dataset': entry.dataset,
            'features': atom_feature_vector(row, int(row['rank'])),
            'fixed_pairs': int(pair_counts['fixed_pairs']),
            'group': row['group'],
            'is_useful': outcome == 'useful',
            'net_pairs': (
                int(pair_counts['fixed_pairs'])
                - int(pair_counts['regressed_pairs'])
            ),
            'query_id': entry.query.query_id,
            'regressed_pairs': int(pair_counts['regressed_pairs']),
            'split': entry.split,
        })
    return rows


def build_label_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[QueryEntry],
) -> list[dict[str, Any]]:
    eval_args_by_dataset: dict[str, argparse.Namespace] = {}
    doc_ord_by_dataset: dict[str, list[str]] = {}
    rows = []
    for entry in entries:
        if entry.dataset not in eval_args_by_dataset:
            eval_args = build_eval_args(
                args,
                dataset=entry.dataset,
                preserve_top_k=args.preserve_top_k,
            )
            eval_args_by_dataset[entry.dataset] = eval_args
            doc_ord_by_dataset[entry.dataset] = load_doc_ord_map(
                conn,
                eval_args.doc_atom_table,
            )
        rows.extend(label_rows(
            conn,
            args=args,
            doc_ord_map=doc_ord_by_dataset[entry.dataset],
            entry=entry,
            eval_args=eval_args_by_dataset[entry.dataset],
        ))
    return rows


def train_models(label_rows_data: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
    train_rows = [row for row in label_rows_data if row['split'] == 'train']
    matrix = np.asarray([row['features'] for row in train_rows], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    labels = np.asarray([int(row['is_useful']) for row in train_rows], dtype=np.int64)
    net_pairs = np.asarray([float(row['net_pairs']) for row in train_rows],
                           dtype=np.float64)
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    positive_weight = share(negative_count, max(1, positive_count))
    sample_weight = np.where(labels == 1, positive_weight, 1.0)

    classifier = HistGradientBoostingClassifier(
        l2_regularization=0.01,
        learning_rate=0.06,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=7141,
    )
    classifier.fit(matrix, labels, sample_weight=sample_weight)
    class_scores = classifier.predict_proba(matrix)[:, 1]

    regressor = HistGradientBoostingRegressor(
        l2_regularization=0.01,
        learning_rate=0.06,
        max_iter=120,
        max_leaf_nodes=15,
        random_state=7142,
    )
    regressor.fit(matrix, net_pairs, sample_weight=np.abs(net_pairs) + 1.0)
    predicted_net = regressor.predict(matrix)
    return classifier, regressor, {
        'auc': safe_auc(labels, class_scores),
        'label_rows': len(label_rows_data),
        'negative_train_rows': negative_count,
        'positive_train_rows': positive_count,
        'positive_train_share': share(positive_count, labels.shape[0]),
        'train_rows': int(labels.shape[0]),
        'train_net_mae': float(np.mean(np.abs(predicted_net - net_pairs))),
    }


def score_candidate_rows(
    *,
    classifier: Any,
    entry: QueryEntry,
    regressor: Any,
) -> list[dict[str, Any]]:
    matrix = np.asarray([
        atom_feature_vector(row, rank)
        for rank, row in enumerate(entry.candidate_rows, start=1)
    ], dtype=np.float64)
    matrix = np.nan_to_num(matrix, neginf=-1.0e6, posinf=1.0e6)
    probabilities = classifier.predict_proba(matrix)[:, 1]
    net_scores = regressor.predict(matrix)
    scored = []
    for rank, (row, probability, net_score) in enumerate(
        zip(entry.candidate_rows, probabilities, net_scores, strict=False),
        start=1,
    ):
        current = dict(row)
        current['learned_probability'] = float(probability)
        current['predicted_net_pairs'] = float(net_score)
        current['rank'] = rank
        scored.append(current)
    return scored


def selected_rows(
    *,
    scored_rows: list[dict[str, Any]],
    variant: Variant,
) -> list[dict[str, Any]]:
    if variant.score_source == 'classifier':
        key = lambda row: (
            -float(row['learned_probability']),
            -float(row['predicted_net_pairs']),
            int(row['atom_id']),
        )
    elif variant.score_source == 'regressor':
        key = lambda row: (
            -float(row['predicted_net_pairs']),
            -float(row['learned_probability']),
            int(row['atom_id']),
        )
    else:
        raise ValueError(f'unknown score source: {variant.score_source}')
    return sorted(scored_rows, key=key)[:variant.budget]


def apply_selected_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected: list[dict[str, Any]],
) -> QueryAtoms:
    weights = {
        int(atom_id): float(impact)
        for atom_id, impact in zip(
            query.atom_ids,
            query.atom_impacts,
            strict=False,
        )
    }
    original_atoms = set(weights)
    for row in selected:
        atom_id = int(row['atom_id'])
        impact = float(row.get('impact') or 0.0)
        weights[atom_id] = weights.get(atom_id, 0.0) + args.scale * impact
    ordered = sorted(
        weights.items(),
        key=lambda item: (
            item[0] not in original_atoms,
            -abs(item[1]),
            item[0],
        ),
    )
    if args.max_query_atoms > 0:
        ordered = ordered[:args.max_query_atoms]
    return QueryAtoms(
        atom_ids=[atom_id for atom_id, _impact in ordered],
        atom_impacts=[impact for _atom_id, impact in ordered],
        query_id=query.query_id,
        text=query.text,
    )


def add_counts(
    counter: Counter[str],
    *,
    entry: QueryEntry,
    pair_counts: Counter[str],
    selected: list[dict[str, Any]],
    top95: float,
    top100: float,
    top256: float,
) -> None:
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    counter['queries'] += 1
    counter['selected_atoms'] += len(selected)
    counter['selected_target_atoms'] += sum(
        int(row['atom_id']) in target_atoms
        for row in selected
    )
    counter['selected_negative_only_atoms'] += sum(
        int(row['atom_id']) in negative_only
        for row in selected
    )
    counter['top95_overlap_sum'] += top95
    counter['top100_overlap_sum'] += top100
    counter['top256_overlap_sum'] += top256
    for key, value in pair_counts.items():
        counter[key] += value


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    pairs = int(counter['pairs'])
    queries = int(counter['queries'])
    selected = int(counter['selected_atoms'])
    return {
        'baseline_pair_success_share': share(
            counter['baseline_success'],
            pairs,
        ),
        'fixed_pair_share': share(counter['fixed_pairs'], pairs),
        'fixed_pairs': int(counter['fixed_pairs']),
        'mean_selected_atoms': share(selected, queries),
        'mean_top95_overlap': share(counter['top95_overlap_sum'], queries),
        'mean_top100_overlap': share(counter['top100_overlap_sum'], queries),
        'mean_top256_overlap': share(counter['top256_overlap_sum'], queries),
        'pair_count': pairs,
        'queries': queries,
        'regressed_pair_share': share(counter['regressed_pairs'], pairs),
        'regressed_pairs': int(counter['regressed_pairs']),
        'selected_negative_only_share': share(
            counter['selected_negative_only_atoms'],
            selected,
        ),
        'selected_target_share': share(
            counter['selected_target_atoms'],
            selected,
        ),
        'variant_pair_success_share': share(
            counter['variant_success'],
            pairs,
        ),
    }


def evaluate_entries(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    classifier: Any,
    entries: list[QueryEntry],
    regressor: Any,
    variant_rows: list[Variant],
) -> dict[str, dict[str, Any]]:
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    eval_args_by_dataset: dict[str, argparse.Namespace] = {}
    doc_ord_by_dataset: dict[str, list[str]] = {}
    for entry in entries:
        if entry.dataset not in eval_args_by_dataset:
            eval_args = build_eval_args(
                args,
                dataset=entry.dataset,
                preserve_top_k=args.preserve_top_k,
            )
            eval_args_by_dataset[entry.dataset] = eval_args
            doc_ord_by_dataset[entry.dataset] = load_doc_ord_map(
                conn,
                eval_args.doc_atom_table,
            )
        eval_args = eval_args_by_dataset[entry.dataset]
        doc_ord_map = doc_ord_by_dataset[entry.dataset]
        scored_rows = score_candidate_rows(
            classifier=classifier,
            entry=entry,
            regressor=regressor,
        )
        for variant in variant_rows:
            selected = selected_rows(scored_rows=scored_rows, variant=variant)
            generated = apply_selected_atoms(
                args=args,
                query=entry.query,
                selected=selected,
            )
            variant_rows_native = native_ranked_rows(
                conn,
                doc_ord_map=doc_ord_map,
                eval_args=eval_args,
                query=generated,
            )
            variant_docs = [doc_id for doc_id, _score in variant_rows_native]
            variant_ranks, variant_scores = ranking_maps(variant_rows_native)
            pair_counts = pair_counts_for_rows(
                baseline_ranks=entry.baseline_ranks,
                baseline_scores=entry.baseline_scores,
                rows=entry.dense_rows,
                variant_ranks=variant_ranks,
                variant_scores=variant_scores,
            )
            surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
            surfaces.append('dataset:' + entry.dataset)
            for surface in surfaces:
                add_counts(
                    counters[surface][variant.name],
                    entry=entry,
                    pair_counts=pair_counts,
                    selected=selected,
                    top95=top_overlap(entry.baseline_docs, variant_docs, 95),
                    top100=top_overlap(entry.baseline_docs, variant_docs, 100),
                    top256=top_overlap(entry.baseline_docs, variant_docs, 256),
                )
    return {
        surface: {
            variant.name: summarize_counter(counters[surface][variant.name])
            for variant in variant_rows
        }
        for surface in counters
    }


def best_rows(rows: dict[str, Any], limit: int = 8) -> list[tuple[str, Any]]:
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -float(item[1]['variant_pair_success_share']),
            float(item[1]['regressed_pair_share']),
            -float(item[1]['mean_top95_overlap']),
            item[0],
        ),
    )
    return ranked[:limit]


def interpret(payload: dict[str, Any]) -> str:
    name, row = best_rows(payload['surfaces']['eval'], limit=1)[0]
    baseline = float(row['baseline_pair_success_share'])
    variant = float(row['variant_pair_success_share'])
    fixed = int(row['fixed_pairs'])
    regressed = int(row['regressed_pairs'])
    top95 = float(row['mean_top95_overlap'])
    if variant > baseline and fixed > regressed and top95 >= 0.995:
        return (
            f'M714 finds a trainable pair-impact signal: {name} improves eval '
            f'pair success {baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}. Proceed to a larger '
            'held-out replay before deep training.'
        )
    return (
        f'M714 does not pass the eval gate. Best {name} has pair success '
        f'{variant:.6f} vs baseline {baseline:.6f}, fixed/regressed '
        f'{fixed}/{regressed}, top95 {top95:.6f}. Do not scale this selector '
        'without changing features or labels.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        entries = collect_entries(conn, args)
        labels = build_label_rows(conn, args=args, entries=entries)
        classifier, regressor, training = train_models(labels)
        surfaces = evaluate_entries(
            conn,
            args=args,
            classifier=classifier,
            entries=entries,
            regressor=regressor,
            variant_rows=variant_rows,
        )
    datasets = {
        surface[8:]: rows
        for surface, rows in surfaces.items()
        if surface.startswith('dataset:')
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'capture_budget': args.capture_budget,
            'datasets': parse_csv(args.datasets),
            'limit_queries': args.limit_queries,
            'max_label_atoms_per_query': args.max_label_atoms_per_query,
            'scale': args.scale,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm714_pair_impact_selector_v1',
        'surfaces': {
            surface: rows
            for surface, rows in surfaces.items()
            if surface in {'eval', 'train', 'all'}
        },
        'training': training,
    }
    payload['interpretation'] = interpret(payload)
    return payload


def render_variant_table(lines: list[str], rows: dict[str, Any]) -> None:
    lines.extend([
        '| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | '
        'Target selected | Negative-only |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_rows(rows, limit=12):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['selected_target_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M714 Pair-Impact Selector',
        '',
        (
            'M714 trains a small global selector on M713 direct native '
            'single-atom pair-impact labels. It is still first-stage only: no '
            'BM25, no reranker, no qrels loss, and no dataset-specific tuning.'
        ),
        '',
        '## Training Labels',
        '',
        f"- Train rows: {payload['training']['train_rows']}",
        f"- Positive train rows: {payload['training']['positive_train_rows']}",
        f"- Positive share: {payload['training']['positive_train_share']:.6f}",
        f"- Train AUC: {payload['training']['auc']:.6f}",
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ]
    for surface in ('eval', 'train', 'all'):
        lines.extend([
            f'## {surface.title()} Surface',
            '',
        ])
        render_variant_table(lines, payload['surfaces'][surface])
        lines.append('')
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
        args.output_json = args.output_root / 'm714_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm714_report.md'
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
