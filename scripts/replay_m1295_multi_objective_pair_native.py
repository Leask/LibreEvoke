#!/usr/bin/env python3
"""Replay a small multi-objective pair compiler through native scorer.

M1294 showed that hard pair x signed filters do not improve M1288.  M1295
tries the next smallest objective-level change: keep the pair/witness target
and risk heads, but score candidates with soft movement/support terms before
native replay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1287_pair_witness_selector import collect_entries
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
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_counts_for_surface
from replay_m1288_pair_witness_selector_native import apply_selected_atoms
from replay_m1288_pair_witness_selector_native import gate_passing_variants
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_surface
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1295_multi_objective_pair_native_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    feature_group: str
    movement_weight: float
    name: str
    risk_penalty: float
    scale: float
    support_weight: float


SOURCE_WEIGHTS = {
    'pair': (0.0, 0.0),
    'pair_move025': (0.25, 0.0),
    'pair_move05': (0.50, 0.0),
    'pair_support025': (0.0, 0.25),
    'pair_move025_support025': (0.25, 0.25),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay multi-objective pair source natively.',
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
    parser.add_argument('--feature-groups', default='pair')
    parser.add_argument('--budgets', default='96,192')
    parser.add_argument('--risk-penalties', default='0.5,1')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument(
        '--sources',
        default='pair,pair_move025,pair_move05,pair_support025,'
                'pair_move025_support025',
    )
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for group in parse_csv(args.feature_groups):
        for source in parse_csv(args.sources):
            if source not in SOURCE_WEIGHTS:
                raise ValueError(f'unknown source: {source}')
            movement_weight, support_weight = SOURCE_WEIGHTS[source]
            for penalty in parse_floats(args.risk_penalties):
                for budget in parse_ints(args.budgets):
                    for scale in parse_floats(args.scales):
                        result.append(Variant(
                            budget=budget,
                            feature_group=group,
                            movement_weight=movement_weight,
                            name=(
                                f'{source}_{group}_risk{penalty:g}_'
                                f'b{budget}_s{scale:g}'
                            ),
                            risk_penalty=penalty,
                            scale=scale,
                            support_weight=support_weight,
                        ))
    return result


def base_pair_score(row: dict[str, Any], risk_penalty: float) -> float:
    return (
        finite(row.get('m1287_target_score'))
        - risk_penalty * finite(row.get('m1287_risk_score'))
    )


def movement_value(row: dict[str, Any]) -> float:
    features = row.get('features') or {}
    impact = finite(row.get('impact'))
    signed = finite(features.get('signed_vote_sum'))
    same = finite(features.get('same_sign_vote_sum'))
    opposite = finite(features.get('opposite_sign_vote_sum'))
    aligned = max(0.0, signed * impact)
    return aligned + same - opposite


def support_value(row: dict[str, Any]) -> float:
    features = row.get('features') or {}
    return (
        finite(features.get('boundary_atom'))
        + finite(features.get('p1_visible_share'))
        + finite(features.get('bm25_visible_share'))
        + 10.0 * finite(features.get('max_p1_rank_recip'))
        + 10.0 * finite(features.get('max_fused_rank_recip'))
    )


def normalized(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return [0.0 for _value in values]
    return [(value - lo) / (hi - lo) for value in values]


def select_variant(
    rows: list[dict[str, Any]],
    *,
    variant: Variant,
) -> list[dict[str, Any]]:
    pair_scores = [
        base_pair_score(row, variant.risk_penalty)
        for row in rows
    ]
    movement_scores = normalized([movement_value(row) for row in rows])
    support_scores = normalized([support_value(row) for row in rows])
    scored = []
    for row, pair_score, movement_score, support_score in zip(
        rows,
        pair_scores,
        movement_scores,
        support_scores,
        strict=True,
    ):
        score = (
            pair_score
            + variant.movement_weight * movement_score
            + variant.support_weight * support_score
        )
        scored.append((score, row))
    scored.sort(key=lambda item: (-item[0], int(item[1]['atom_id'])))
    return [row for _score, row in scored[:variant.budget]]


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1295 produced no eval rows.'
    ranked = best_variants(rows, limit=len(rows))
    best_name, best = ranked[0]
    pair_only = [
        (name, row) for name, row in rows.items()
        if name.startswith('pair_pair_')
    ]
    pair_best = max(
        pair_only,
        key=lambda item: float(item[1]['variant_pair_success_share']),
        default=None,
    )
    if pair_best:
        pair_success = float(pair_best[1]['variant_pair_success_share'])
        pair_top95 = float(pair_best[1]['mean_top95_overlap'])
        best_success = float(best['variant_pair_success_share'])
        best_top95 = float(best['mean_top95_overlap'])
        best_neg = float(best['selected_negative_only_share'])
        pair_neg = float(pair_best[1]['selected_negative_only_share'])
        if (
            best_name != pair_best[0]
            and best_success >= pair_success - 0.01
            and (
                best_top95 > pair_top95 + 0.002
                or best_neg < pair_neg * 0.75
            )
        ):
            return (
                f'{best_name} improves the M1288 Pareto frontier.  Expand to '
                'full four-dataset or shared15 before objective training.'
            )
    if float(best['variant_pair_success_share']) > float(
        best['baseline_pair_success_share'],
    ):
        return (
            f'{best_name} is positive, but multi-objective terms do not beat '
            'pair-only.  Keep pair/witness as teacher and move to learned '
            'objective training rather than hand scoring.'
        )
    return 'No multi-objective variant improves pair success. Stop this branch.'


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1295 Multi-Objective Pair Native Replay',
        '',
        'M1295 soft-combines pair/witness target-risk scoring with movement',
        'and support terms before native replay.',
        '',
        '## Eval Best Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | '
        'MinDatasetTop95 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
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
    gates = gate_passing_variants(payload)
    lines.extend([
        '',
        '## Gate-Passing Variants',
        '',
        '| Variant | PairSuccess | Top95 | MinDatasetTop95 | TargetRecall |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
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
    models = {}
    model_stats = {}
    for group in parse_csv(args.feature_groups):
        target_model, risk_model, stats = fit_models(
            entries,
            doc_atoms_by_dataset=pair_doc_atoms,
            feature_group=group,
            names=names,
        )
        models[group] = (target_model, risk_model)
        model_stats[group] = stats
    entries_by_dataset: dict[str, list[Any]] = {}
    for entry in entries:
        entries_by_dataset.setdefault(entry.dataset, []).append(entry)
    counter: Counter[str] = Counter()
    query_counter = 0
    with psycopg.connect(args.dsn) as conn:
        for dataset, dataset_entries in sorted(entries_by_dataset.items()):
            eval_args = build_eval_args(
                args,
                dataset=dataset,
                preserve_top_k=args.preserve_top_k,
            )
            doc_ord_map = load_doc_ord_map(conn, eval_args.doc_atom_table)
            for entry in dataset_entries:
                scored_by_group = {}
                for group, (target_model, risk_model) in models.items():
                    scored_by_group[group] = score_entry_rows(
                        doc_atoms_by_dataset=pair_doc_atoms,
                        entry=entry,
                        feature_group=group,
                        names=names,
                        risk_model=risk_model,
                        target_model=target_model,
                    )
                for variant in variant_rows:
                    selected = select_variant(
                        scored_by_group[variant.feature_group],
                        variant=variant,
                    )
                    generated = apply_selected_atoms(
                        args=args,
                        query=entry.query,
                        selected_rows=selected,
                        variant=variant,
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
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'datasets': sorted(entries_by_dataset),
            'feature_groups': parse_csv(args.feature_groups),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'scales': list(parse_floats(args.scales)),
            'sources': parse_csv(args.sources),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm1295_multi_objective_pair_native_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1295_native.json'
    output_md = args.output_md or args.output_root / 'm1295_native.md'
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
