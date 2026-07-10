#!/usr/bin/env python3
"""Train a small native-outcome ranker for pair/witness candidates.

M1295 showed that hand-scored movement/support additions do not improve the
M1288 pair-only frontier.  M1296 moves one step closer to the actual objective:
use train-split native replay outcomes as supervision, then replay the learned
ranker on eval queries.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1287_pair_witness_selector import PAIR_FEATURES
from audit_m1287_pair_witness_selector import collect_entries
from audit_m1287_pair_witness_selector import entry_pair_features
from audit_m1287_pair_witness_selector import finite
from audit_m1287_pair_witness_selector import fit_models
from audit_m1287_pair_witness_selector import load_pair_doc_atoms
from audit_m1287_pair_witness_selector import parse_floats
from audit_m1287_pair_witness_selector import parse_ints
from audit_m1287_pair_witness_selector import raw_feature_names
from audit_m1287_pair_witness_selector import score_entry_rows
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_counts_for_surface
from replay_m1288_pair_witness_selector_native import apply_selected_atoms
from replay_m1288_pair_witness_selector_native import gate_passing_variants
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_surface
from replay_m1295_multi_objective_pair_native import Variant as M1295Variant
from replay_m1295_multi_objective_pair_native import movement_value
from replay_m1295_multi_objective_pair_native import support_value
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1296_native_outcome_pair_ranker_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    scale: float
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay a native-outcome-trained pair ranker.',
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
    parser.add_argument('--feature-group', default='pair')
    parser.add_argument('--base-risk-penalty', type=float, default=0.5)
    parser.add_argument('--label-candidates-per-query', type=int, default=32)
    parser.add_argument('--label-scale', type=float, default=0.05)
    parser.add_argument('--top95-penalty', type=float, default=4.0)
    parser.add_argument('--budgets', default='96,192')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--sources', default='pair,learned')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for source in parse_csv(args.sources):
        if source not in {'pair', 'learned'}:
            raise ValueError(f'unknown source: {source}')
        for budget in parse_ints(args.budgets):
            for scale in parse_floats(args.scales):
                result.append(Variant(
                    budget=budget,
                    name=f'{source}_b{budget}_s{scale:g}',
                    scale=scale,
                    source=source,
                ))
    return result


def base_pair_score(row: dict[str, Any], risk_penalty: float) -> float:
    return (
        finite(row.get('m1287_target_score'))
        - risk_penalty * finite(row.get('m1287_risk_score'))
    )


def row_vector(
    row: dict[str, Any],
    *,
    names: list[str],
    pair_by_atom: dict[int, dict[str, float]],
    risk_penalty: float,
) -> list[float]:
    raw = row.get('features') or {}
    pair = pair_by_atom.get(int(row['atom_id']), {})
    values = [finite(raw.get(name)) for name in names]
    values.extend(finite(pair.get(name)) for name in PAIR_FEATURES)
    values.extend([
        finite(row.get('impact')),
        abs(finite(row.get('impact'))),
        finite(row.get('m1287_target_score')),
        finite(row.get('m1287_risk_score')),
        base_pair_score(row, risk_penalty),
        movement_value(row),
        support_value(row),
    ])
    return values


def feature_names(raw_names: list[str]) -> list[str]:
    return (
        list(raw_names)
        + [f'pair:{name}' for name in PAIR_FEATURES]
        + [
            'impact',
            'abs_impact',
            'm1287_target_score',
            'm1287_risk_score',
            'base_pair_score',
            'movement_value',
            'support_value',
        ]
    )


def pair_score_order(
    rows: list[dict[str, Any]],
    *,
    risk_penalty: float,
) -> list[dict[str, Any]]:
    ordered = list(rows)
    ordered.sort(key=lambda row: (
        -base_pair_score(row, risk_penalty),
        int(row['atom_id']),
    ))
    return ordered


def native_utility(
    *,
    args: argparse.Namespace,
    baseline_docs: list[str],
    baseline_ranks: dict[str, int],
    baseline_scores: dict[str, float],
    doc_ord_map: list[str],
    entry: Any,
    eval_args: argparse.Namespace,
    conn: psycopg.Connection[Any],
    row: dict[str, Any],
) -> float:
    variant = M1295Variant(
        budget=1,
        feature_group='pair',
        movement_weight=0.0,
        name='label_single',
        risk_penalty=args.base_risk_penalty,
        scale=args.label_scale,
        support_weight=0.0,
    )
    generated = apply_selected_atoms(
        args=args,
        query=entry.query,
        selected_rows=[row],
        variant=variant,
    )
    native_rows = native_ranked_rows(
        conn,
        doc_ord_map=doc_ord_map,
        eval_args=eval_args,
        query=generated,
    )
    variant_docs = [doc_id for doc_id, _score in native_rows]
    variant_ranks, variant_scores = ranking_maps(native_rows)
    counts = pair_counts_for_rows(
        baseline_ranks=baseline_ranks,
        baseline_scores=baseline_scores,
        rows=entry.dense_rows,
        variant_ranks=variant_ranks,
        variant_scores=variant_scores,
    )
    pair_count = max(1, int(counts['pairs']))
    pair_utility = (
        int(counts['fixed_pairs'])
        - 2.0 * int(counts['regressed_pairs'])
    ) / pair_count
    protected_penalty = max(
        0.0,
        args.preserve_top_k / 100.0
        - top_overlap(baseline_docs, variant_docs, args.preserve_top_k),
    )
    return pair_utility - args.top95_penalty * protected_penalty


def model_auc(labels: list[float], scores: list[float]) -> float | None:
    binary = [1 if value > 0.0 else 0 for value in labels]
    if len(set(binary)) < 2:
        return None
    return float(roc_auc_score(binary, scores))


def train_native_outcome_model(
    *,
    args: argparse.Namespace,
    conn: psycopg.Connection[Any],
    doc_ord_maps: dict[str, list[str]],
    entries: list[Any],
    eval_args_by_dataset: dict[str, argparse.Namespace],
    names: list[str],
    pair_doc_atoms: dict[str, dict[str, dict[int, float]]],
    scored_by_entry: dict[int, list[dict[str, Any]]],
) -> tuple[Any, dict[str, Any]]:
    matrix = []
    labels = []
    selected_counts = []
    label_counter = Counter()
    for entry_index, entry in enumerate(entries):
        if entry.split != 'train':
            continue
        eval_args = eval_args_by_dataset[entry.dataset]
        doc_ord_map = doc_ord_maps[entry.dataset]
        baseline_docs = entry.baseline_docs
        baseline_ranks = entry.baseline_ranks
        baseline_scores = entry.baseline_scores
        pair_by_atom = entry_pair_features(
            doc_atoms_by_dataset=pair_doc_atoms,
            entry=entry,
        )
        rows = pair_score_order(
            scored_by_entry[entry_index],
            risk_penalty=args.base_risk_penalty,
        )[:args.label_candidates_per_query]
        selected_counts.append(len(rows))
        for row in rows:
            matrix.append(row_vector(
                row,
                names=names,
                pair_by_atom=pair_by_atom,
                risk_penalty=args.base_risk_penalty,
            ))
            label = native_utility(
                args=args,
                baseline_docs=baseline_docs,
                baseline_ranks=baseline_ranks,
                baseline_scores=baseline_scores,
                doc_ord_map=doc_ord_map,
                entry=entry,
                eval_args=eval_args,
                conn=conn,
                row=row,
            )
            labels.append(label)
            label_counter['rows'] += 1
            label_counter['positive'] += int(label > 0.0)
            label_counter['negative'] += int(label < 0.0)
            label_counter['zero'] += int(label == 0.0)
    if not labels:
        raise RuntimeError('no train labels generated')
    matrix_np = np.nan_to_num(
        np.asarray(matrix, dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    labels_np = np.asarray(labels, dtype=np.float64)
    model = HistGradientBoostingRegressor(
        l2_regularization=0.03,
        learning_rate=0.05,
        max_iter=160,
        max_leaf_nodes=15,
        random_state=1296,
    )
    model.fit(matrix_np, labels_np)
    predictions = model.predict(matrix_np)
    stats = {
        'feature_count': int(matrix_np.shape[1]),
        'label_auc': model_auc(labels, [float(value) for value in predictions]),
        'label_max': float(max(labels)),
        'label_mean': float(np.mean(labels_np)),
        'label_min': float(min(labels)),
        'mean_label_candidates_per_query': (
            float(np.mean(selected_counts)) if selected_counts else 0.0
        ),
        'positive_share': (
            label_counter['positive'] / max(1, label_counter['rows'])
        ),
        'row_count': int(label_counter['rows']),
        'zero_share': label_counter['zero'] / max(1, label_counter['rows']),
    }
    return model, stats


def select_rows(
    rows: list[dict[str, Any]],
    *,
    model: Any,
    names: list[str],
    pair_by_atom: dict[int, dict[str, float]],
    risk_penalty: float,
    variant: Variant,
) -> list[dict[str, Any]]:
    if variant.source == 'pair':
        ordered = pair_score_order(rows, risk_penalty=risk_penalty)
        return ordered[:variant.budget]
    matrix = np.nan_to_num(
        np.asarray([
            row_vector(
                row,
                names=names,
                pair_by_atom=pair_by_atom,
                risk_penalty=risk_penalty,
            )
            for row in rows
        ], dtype=np.float64),
        neginf=-1.0e6,
        posinf=1.0e6,
    )
    scores = model.predict(matrix)
    scored = list(zip(scores, rows, strict=True))
    scored.sort(key=lambda item: (-float(item[0]), int(item[1]['atom_id'])))
    return [row for _score, row in scored[:variant.budget]]


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1296 produced no eval rows.'
    ranked = best_variants(rows, limit=len(rows))
    best_name, best = ranked[0]
    pair_best = max(
        (
            (name, row) for name, row in rows.items()
            if name.startswith('pair_')
        ),
        key=lambda item: float(item[1]['variant_pair_success_share']),
        default=None,
    )
    if pair_best is not None:
        pair_success = float(pair_best[1]['variant_pair_success_share'])
        pair_top95 = float(pair_best[1]['mean_top95_overlap'])
        best_success = float(best['variant_pair_success_share'])
        best_top95 = float(best['mean_top95_overlap'])
        if (
            best_name.startswith('learned_')
            and best_success >= pair_success - 0.01
            and best_top95 > pair_top95 + 0.002
        ):
            return (
                f'{best_name} improves protected overlap without losing the '
                'pair frontier. Expand to LODO before broader replay.'
            )
        if best_name.startswith('learned_') and best_success > pair_success:
            return (
                f'{best_name} improves pair success but still needs protected '
                'overlap and row-level checks before scale.'
            )
    return (
        f'{best_name} is best; learned native-outcome ranking does not beat '
        'the pair-only frontier on this smoke.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1296 Native-Outcome Pair Ranker',
        '',
        'M1296 labels top pair/witness candidates by train-split native replay',
        'outcome and trains a small regressor to rank eval atoms.',
        '',
        '## Label Stats',
        '',
        '| Rows | PositiveShare | ZeroShare | Mean | Min | Max | TrainAUC |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    stats = payload['model_stats']
    auc = stats['label_auc']
    auc_text = '-' if auc is None else f'{auc:.6f}'
    lines.append(
        f"| {stats['row_count']} | {stats['positive_share']:.6f} | "
        f"{stats['zero_share']:.6f} | {stats['label_mean']:.6f} | "
        f"{stats['label_min']:.6f} | {stats['label_max']:.6f} | "
        f"{auc_text} |"
    )
    lines.extend([
        '',
        '## Eval Best Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | '
        'MinDatasetTop95 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_variants(
        payload['surfaces'].get('eval', {}),
        limit=24,
    ):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{min_dataset_top95(payload['surfaces'], name=name):.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Gate-Passing Variants',
        '',
        '| Variant | PairSuccess | Top95 | MinDatasetTop95 | TargetRecall |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    gates = gate_passing_variants(payload)
    if not gates:
        lines.append('| _none_ | - | - | - | - |')
    for name, row in gates[:24]:
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{min_dataset_top95(payload['surfaces'], name=name):.6f} | "
            f"{row['target_recall']:.6f} |"
        )
    lines.extend(['', '## Interpretation', '', payload['interpretation'], ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    ensure_eval_compat_args(args)
    entries = collect_entries(args)
    names = raw_feature_names(entries)
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        pair_doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
    target_model, risk_model, base_stats = fit_models(
        entries,
        doc_atoms_by_dataset=pair_doc_atoms,
        feature_group=args.feature_group,
        names=names,
    )
    scored_by_entry = {}
    for index, entry in enumerate(entries):
        scored_by_entry[index] = score_entry_rows(
            doc_atoms_by_dataset=pair_doc_atoms,
            entry=entry,
            feature_group=args.feature_group,
            names=names,
            risk_model=risk_model,
            target_model=target_model,
        )
    entries_by_dataset: dict[str, list[tuple[int, Any]]] = {}
    for index, entry in enumerate(entries):
        entries_by_dataset.setdefault(entry.dataset, []).append((index, entry))
    with psycopg.connect(args.dsn) as conn:
        eval_args_by_dataset = {
            dataset: build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            for dataset in entries_by_dataset
        }
        doc_ord_maps = {
            dataset: load_doc_ord_map(conn, eval_args.doc_atom_table)
            for dataset, eval_args in eval_args_by_dataset.items()
        }
        learned_model, label_stats = train_native_outcome_model(
            args=args,
            conn=conn,
            doc_ord_maps=doc_ord_maps,
            entries=entries,
            eval_args_by_dataset=eval_args_by_dataset,
            names=names,
            pair_doc_atoms=pair_doc_atoms,
            scored_by_entry=scored_by_entry,
        )
        counter: Counter[str] = Counter()
        query_counter = 0
        for dataset, indexed_entries in sorted(entries_by_dataset.items()):
            eval_args = eval_args_by_dataset[dataset]
            doc_ord_map = doc_ord_maps[dataset]
            for index, entry in indexed_entries:
                pair_by_atom = entry_pair_features(
                    doc_atoms_by_dataset=pair_doc_atoms,
                    entry=entry,
                )
                rows = scored_by_entry[index]
                for variant in variant_rows:
                    selected = select_rows(
                        rows,
                        model=learned_model,
                        names=names,
                        pair_by_atom=pair_by_atom,
                        risk_penalty=args.base_risk_penalty,
                        variant=variant,
                    )
                    apply_variant = M1295Variant(
                        budget=variant.budget,
                        feature_group=args.feature_group,
                        movement_weight=0.0,
                        name=variant.name,
                        risk_penalty=args.base_risk_penalty,
                        scale=variant.scale,
                        support_weight=0.0,
                    )
                    generated = apply_selected_atoms(
                        args=args,
                        query=entry.query,
                        selected_rows=selected,
                        variant=apply_variant,
                    )
                    native_rows = native_ranked_rows(
                        conn,
                        doc_ord_map=doc_ord_map,
                        eval_args=eval_args,
                        query=generated,
                    )
                    surfaces = [
                        'all',
                        entry.split,
                        f'{entry.split}:dataset:{dataset}',
                    ]
                    if entry.split != 'train':
                        surfaces.extend([
                            'eval',
                            f'eval:dataset:{dataset}',
                        ])
                    for surface in surfaces:
                        add_counts_for_surface(
                            counter,
                            baseline_docs=entry.baseline_docs,
                            entry=entry,
                            generated=generated,
                            mode=f'{surface}:{variant.name}',
                            selected_rows=selected,
                            variant_rows=native_rows,
                        )
                query_counter += 1
                if (
                    args.progress_every > 0
                    and query_counter % args.progress_every == 0
                ):
                    print(json.dumps({
                        'dataset': dataset,
                        'processed_queries': query_counter,
                        'variants': len(variant_rows),
                    }, sort_keys=True), flush=True)
    surface_names = {
        key.rsplit('.', 1)[0].rsplit(':', 1)[0]
        for key in counter
        if key.endswith('.queries')
    }
    surfaces = {
        surface: summarize_surface(
            counter,
            surface=surface,
            variant_rows=variant_rows,
        )
        for surface in sorted(surface_names)
    }
    payload = {
        'base_model_stats': base_stats,
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': sorted(entries_by_dataset),
            'label_candidates_per_query': args.label_candidates_per_query,
            'label_scale': args.label_scale,
            'limit_queries': args.limit_queries,
            'scales': list(parse_floats(args.scales)),
            'sources': parse_csv(args.sources),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_names': feature_names(names),
        'model_stats': label_stats,
        'schema': 'm1296_native_outcome_pair_ranker_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1296_native.json'
    output_md = args.output_md or args.output_root / 'm1296_native.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
