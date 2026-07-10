#!/usr/bin/env python3
"""Replay a marginal native-effect set oracle.

M1290/M1291 showed that single-atom native labels are too local.  M1305 tests a
set-level alternative: from a pair/witness candidate pool, greedily add atoms
only when the actual native replay improves dense-boundary pair success while
respecting a protected top95 floor and causing no pair regression.

This is an oracle capacity test, not a deployable policy.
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
from audit_m1287_pair_witness_selector import fit_models
from audit_m1287_pair_witness_selector import load_pair_doc_atoms
from audit_m1287_pair_witness_selector import parse_floats
from audit_m1287_pair_witness_selector import parse_ints
from audit_m1287_pair_witness_selector import raw_feature_names
from audit_m1287_pair_witness_selector import score_entry_rows
from audit_m1287_pair_witness_selector import select_model
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_counts_for_surface
from replay_m1288_pair_witness_selector_native import apply_selected_atoms
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_surface
from replay_m1301_pair_witness_set_objective_native import best_pair_row
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1305_marginal_native_effect_oracle_v1')
EPSILON = 1.0e-12


@dataclass(frozen=True)
class Variant:
    budget: int
    candidate_count: int
    feature_group: str
    max_select: int
    name: str
    risk_penalty: float
    safe_top95_floor: float
    scale: float
    source: str


@dataclass
class Trial:
    native_rows: list[tuple[str, float]]
    pair_counts: Counter[str]
    row: dict[str, Any] | None
    selected_rows: list[dict[str, Any]]
    top95: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1305 marginal native-effect oracle.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument(
        '--datasets',
        default='arguana,cqadupstack,fiqa,scidocs',
    )
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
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
    parser.add_argument('--sources', default='pair,oracle')
    parser.add_argument('--budgets', default='192')
    parser.add_argument('--risk-penalties', default='0.5')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--oracle-candidate-counts', default='12')
    parser.add_argument('--oracle-max-selects', default='4')
    parser.add_argument('--safe-top95-floors', default='0.95')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=5)
    return parser.parse_args()


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for group in parse_csv(args.feature_groups):
        for source in parse_csv(args.sources):
            for penalty in parse_floats(args.risk_penalties):
                for budget in parse_ints(args.budgets):
                    for scale in parse_floats(args.scales):
                        if source == 'pair':
                            result.append(Variant(
                                budget=budget,
                                candidate_count=budget,
                                feature_group=group,
                                max_select=budget,
                                name=(
                                    f'pair_{group}_risk{penalty:g}_'
                                    f'b{budget}_s{scale:g}'
                                ),
                                risk_penalty=penalty,
                                safe_top95_floor=0.0,
                                scale=scale,
                                source=source,
                            ))
                            continue
                        for candidate_count in parse_ints(
                            args.oracle_candidate_counts,
                        ):
                            for max_select in parse_ints(args.oracle_max_selects):
                                for floor in parse_floats(args.safe_top95_floors):
                                    result.append(Variant(
                                        budget=budget,
                                        candidate_count=candidate_count,
                                        feature_group=group,
                                        max_select=max_select,
                                        name=(
                                            f'{source}_{group}_risk{penalty:g}_'
                                            f'c{candidate_count}_m{max_select}_'
                                            f'f{floor:g}_s{scale:g}'
                                        ),
                                        risk_penalty=penalty,
                                        safe_top95_floor=floor,
                                        scale=scale,
                                        source=source,
                                    ))
    return result


def pair_success(pair_counts: Counter[str]) -> float:
    return share(pair_counts['variant_success'], pair_counts['pairs'])


def score_margin(pair_counts: Counter[str]) -> float:
    return share(pair_counts['score_margin_delta_sum'], pair_counts['pairs'])


def trial_for_selection(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map: list[str],
    entry: Any,
    eval_args: argparse.Namespace,
    selected_rows: list[dict[str, Any]],
    variant: Variant,
) -> Trial:
    if selected_rows:
        generated = apply_selected_atoms(
            args=args,
            query=entry.query,
            selected_rows=selected_rows,
            variant=variant,
        )
        native_rows = native_ranked_rows(
            conn,
            doc_ord_map=doc_ord_map,
            eval_args=eval_args,
            query=generated,
        )
    else:
        native_rows = entry.baseline_rows
    ranks, scores = ranking_maps(native_rows)
    pair_counts = pair_counts_for_rows(
        baseline_ranks=entry.baseline_ranks,
        baseline_scores=entry.baseline_scores,
        rows=entry.dense_rows,
        variant_ranks=ranks,
        variant_scores=scores,
    )
    docs = [doc_id for doc_id, _score in native_rows]
    return Trial(
        native_rows=native_rows,
        pair_counts=pair_counts,
        row=None,
        selected_rows=list(selected_rows),
        top95=top_overlap(entry.baseline_docs, docs, 95),
    )


def select_pair_rows(
    rows: list[dict[str, Any]],
    *,
    variant: Variant,
) -> list[dict[str, Any]]:
    return select_model(
        rows,
        budget=variant.budget,
        risk_penalty=variant.risk_penalty,
    )


def select_oracle_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map: list[str],
    entry: Any,
    eval_args: argparse.Namespace,
    rows: list[dict[str, Any]],
    variant: Variant,
) -> tuple[list[dict[str, Any]], list[tuple[str, float]]]:
    candidates = select_model(
        rows,
        budget=variant.candidate_count,
        risk_penalty=variant.risk_penalty,
    )
    selected: list[dict[str, Any]] = []
    remaining = list(candidates)
    current = trial_for_selection(
        conn,
        args=args,
        doc_ord_map=doc_ord_map,
        entry=entry,
        eval_args=eval_args,
        selected_rows=selected,
        variant=variant,
    )

    for _step in range(min(variant.max_select, len(remaining))):
        best: Trial | None = None
        best_index = -1
        current_success = pair_success(current.pair_counts)
        current_margin = score_margin(current.pair_counts)
        for index, row in enumerate(remaining):
            trial = trial_for_selection(
                conn,
                args=args,
                doc_ord_map=doc_ord_map,
                entry=entry,
                eval_args=eval_args,
                selected_rows=[*selected, row],
                variant=variant,
            )
            if trial.top95 + EPSILON < variant.safe_top95_floor:
                continue
            if int(trial.pair_counts['regressed_pairs']) > 0:
                continue
            if variant.source == 'oracle':
                trial_success = pair_success(trial.pair_counts)
                if trial_success <= current_success + EPSILON:
                    continue
            elif variant.source == 'oracle_margin':
                trial_margin = score_margin(trial.pair_counts)
                if trial_margin <= current_margin + EPSILON:
                    continue
            else:
                raise ValueError(f'unknown oracle source: {variant.source}')
            if best is None:
                best = trial
                best.row = row
                best_index = index
                continue
            if variant.source == 'oracle':
                best_success = pair_success(best.pair_counts)
                if (
                    trial_success,
                    trial.top95,
                    -int(trial.pair_counts['fixed_pairs']),
                ) > (
                    best_success,
                    best.top95,
                    -int(best.pair_counts['fixed_pairs']),
                ):
                    best = trial
                    best.row = row
                    best_index = index
            elif (
                score_margin(trial.pair_counts),
                pair_success(trial.pair_counts),
                trial.top95,
            ) > (
                score_margin(best.pair_counts),
                pair_success(best.pair_counts),
                best.top95,
            ):
                best = trial
                best.row = row
                best_index = index
        if best is None or best.row is None:
            break
        selected.append(best.row)
        remaining.pop(best_index)
        current = best
    return selected, current.native_rows


def gate_passing_variants(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = payload['surfaces'].get('eval', {})
    pair_best = best_pair_row(rows)
    if not pair_best:
        return []
    pair_success_value = float(pair_best[1]['variant_pair_success_share'])
    pair_top95 = float(pair_best[1]['mean_top95_overlap'])
    passed = []
    for name, row in best_variants(rows, limit=len(rows)):
        if name.startswith('pair_'):
            continue
        lift = float(row['variant_pair_success_share']) - pair_success_value
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        min_top95 = min_dataset_top95(payload['surfaces'], name=name)
        if (
            lift >= 0.005
            and fixed >= 2 * max(1, regressed)
            and top95 >= pair_top95
            and min_top95 >= 0.90
        ):
            passed.append((name, row))
    return passed


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1305 produced no eval rows; check input splits.'
    pair_best = best_pair_row(rows)
    ranked = best_variants(rows, limit=len(rows))
    if not pair_best:
        return 'M1305 has no pair baseline row; rerun with --sources pair,...'
    pair_name, pair_row = pair_best
    pair_success_value = float(pair_row['variant_pair_success_share'])
    pair_top95 = float(pair_row['mean_top95_overlap'])
    passed = gate_passing_variants(payload)
    if passed:
        name, row = passed[0]
        success = float(row['variant_pair_success_share'])
        top95 = float(row['mean_top95_overlap'])
        return (
            f'M1305 passes the marginal native-effect oracle gate: {name} '
            f'beats {pair_name} pair success {pair_success_value:.6f}->'
            f'{success:.6f} while preserving top95 '
            f'{pair_top95:.6f}->{top95:.6f}.'
        )
    best_name, best = ranked[0]
    best_success = float(best['variant_pair_success_share'])
    best_top95 = float(best['mean_top95_overlap'])
    return (
        f'M1305 does not pass the oracle gate. Best {best_name} has pair '
        f'success {best_success:.6f} and top95 {best_top95:.6f}; pair '
        f'control {pair_name} has {pair_success_value:.6f} and '
        f'{pair_top95:.6f}.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1305 Marginal Native-Effect Oracle Replay',
        '',
        'M1305 tests whether a set-level marginal native-effect teacher exists.',
        'The oracle greedily adds pair/witness atoms only when an actual native',
        'replay improves boundary pair success, causes no pair regression, and',
        'preserves a protected top95 floor.',
        '',
        '## Eval Best Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | '
        'Top100 | Top256 | Selected | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in best_variants(
        payload['surfaces'].get('eval', {}),
        limit=16,
    ):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['mean_top100_overlap']:.6f} | "
            f"{row['mean_top256_overlap']:.6f} | "
            f"{row['mean_query_atom_count']:.3f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )

    lines.extend([
        '',
        '## Gate-Passing Oracle Variants',
        '',
        '| Variant | PairSuccess | Fixed | Regressed | Top95 | '
        'MinDatasetTop95 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    gated = gate_passing_variants(payload)
    for name, row in gated[:16]:
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{min_dataset_top95(payload['surfaces'], name=name):.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    if not gated:
        lines.append('| _none_ | - | - | - | - | - | - |')

    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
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
                    if variant.source == 'pair':
                        selected = select_pair_rows(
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
                    elif variant.source.startswith('oracle'):
                        selected, native_rows = select_oracle_rows(
                            conn,
                            args=args,
                            doc_ord_map=doc_ord_map,
                            entry=entry,
                            eval_args=eval_args,
                            rows=scored_by_group[variant.feature_group],
                            variant=variant,
                        )
                    else:
                        raise ValueError(f'unknown source: {variant.source}')

                    generated = apply_selected_atoms(
                        args=args,
                        query=entry.query,
                        selected_rows=selected,
                        variant=variant,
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
            'oracle_candidate_counts': list(parse_ints(
                args.oracle_candidate_counts,
            )),
            'oracle_max_selects': list(parse_ints(args.oracle_max_selects)),
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'safe_top95_floors': list(parse_floats(args.safe_top95_floors)),
            'scales': list(parse_floats(args.scales)),
            'sources': parse_csv(args.sources),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm1305_marginal_native_effect_oracle_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1305_native.json'
    output_md = args.output_md or args.output_root / 'm1305_native.md'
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
