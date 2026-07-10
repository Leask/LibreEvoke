#!/usr/bin/env python3
"""Replay coordinated impact calibration variants for M1288 pair sets.

M1301-M1306 stopped atom-subset selection.  M1307 freezes the M1288 pair/witness
selected atom set and changes only the coordinated impact geometry.  It also
tests a query-level oracle over a small calibration family to decide whether
this family has enough capacity before any learned calibrator is considered.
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
from audit_m703_expanded_budget_native_feasibility import add_variant_counts
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import summarize
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_label_counts
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_with_labels
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args
from train_m686_atom_delta_compiler import query_atom_map


DEFAULT_OUTPUT_ROOT = Path('runs/m1307_pair_calibration_oracle_native_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    calibration: str
    feature_group: str
    name: str
    risk_penalty: float
    scale: float
    source: str


@dataclass
class NativeResult:
    native_rows: list[tuple[str, float]]
    selected_rows: list[dict[str, Any]]
    query: QueryAtoms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1307 pair calibration oracle natively.',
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
    parser.add_argument('--sources', default='calib,oracle')
    parser.add_argument('--budgets', default='192')
    parser.add_argument('--risk-penalties', default='0.5')
    parser.add_argument('--scales', default='0.025,0.035,0.05')
    parser.add_argument(
        '--calibrations',
        default='raw,uniform_l1,sqrt_l1,pow075_l1',
    )
    parser.add_argument('--safe-top95-floor', type=float, default=0.95)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for group in parse_csv(args.feature_groups):
        for penalty in parse_floats(args.risk_penalties):
            for budget in parse_ints(args.budgets):
                for source in parse_csv(args.sources):
                    if source == 'oracle':
                        result.append(Variant(
                            budget=budget,
                            calibration='oracle',
                            feature_group=group,
                            name=f'oracle_{group}_risk{penalty:g}_b{budget}',
                            risk_penalty=penalty,
                            scale=0.0,
                            source=source,
                        ))
                        continue
                    for calibration in parse_csv(args.calibrations):
                        for scale in parse_floats(args.scales):
                            result.append(Variant(
                                budget=budget,
                                calibration=calibration,
                                feature_group=group,
                                name=(
                                    f'{calibration}_{group}_risk{penalty:g}_'
                                    f'b{budget}_s{scale:g}'
                                ),
                                risk_penalty=penalty,
                                scale=scale,
                                source=source,
                            ))
    return result


def sign(value: float) -> float:
    return -1.0 if value < 0.0 else 1.0


def l1_match(values: list[float], target_l1: float) -> list[float]:
    current = sum(abs(value) for value in values)
    if current <= 0.0 or target_l1 <= 0.0:
        return values
    factor = target_l1 / current
    return [value * factor for value in values]


def calibrated_values(
    selected_rows: list[dict[str, Any]],
    *,
    calibration: str,
    scale: float,
) -> list[float]:
    raw = [scale * float(row.get('impact') or 0.0) for row in selected_rows]
    target_l1 = sum(abs(value) for value in raw)
    if calibration == 'raw':
        return raw
    if calibration == 'uniform_l1':
        if not raw:
            return []
        value = target_l1 / len(raw)
        return [sign(item) * value for item in raw]
    if calibration == 'sqrt_l1':
        values = [sign(item) * math.sqrt(abs(item)) for item in raw]
        return l1_match(values, target_l1)
    if calibration == 'pow075_l1':
        values = [sign(item) * abs(item) ** 0.75 for item in raw]
        return l1_match(values, target_l1)
    raise ValueError(f'unknown calibration: {calibration}')


def apply_calibrated_atoms(
    *,
    args: argparse.Namespace,
    query: QueryAtoms,
    selected_rows: list[dict[str, Any]],
    variant: Variant,
) -> QueryAtoms:
    weights = dict(query_atom_map(query))
    original_atoms = set(weights)
    values = calibrated_values(
        selected_rows,
        calibration=variant.calibration,
        scale=variant.scale,
    )
    for row, value in zip(selected_rows, values, strict=True):
        atom_id = int(row['atom_id'])
        weights[atom_id] = weights.get(atom_id, 0.0) + value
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


def add_counts_for_surface(
    counter: Counter[str],
    *,
    baseline_docs: list[str],
    entry: Any,
    generated: QueryAtoms,
    mode: str,
    selected_rows: list[dict[str, Any]],
    variant_rows: list[tuple[str, float]],
) -> None:
    variant_docs = [doc_id for doc_id, _score in variant_rows]
    variant_ranks, variant_scores = ranking_maps(variant_rows)
    pair_counts = pair_counts_for_rows(
        baseline_ranks=entry.baseline_ranks,
        baseline_scores=entry.baseline_scores,
        rows=entry.dense_rows,
        variant_ranks=variant_ranks,
        variant_scores=variant_scores,
    )
    add_variant_counts(
        counter,
        mode=mode,
        pair_counts=pair_counts,
        query_atom_count=len(generated.atom_ids),
        top95_overlap=top_overlap(baseline_docs, variant_docs, 95),
        top100_overlap=top_overlap(baseline_docs, variant_docs, 100),
        top256_overlap=top_overlap(baseline_docs, variant_docs, 256),
    )
    add_label_counts(
        counter,
        entry=entry,
        mode=mode,
        selected_rows=selected_rows,
    )


def summarize_surface(
    counter: Counter[str],
    *,
    surface: str,
    variant_rows: list[Variant],
) -> dict[str, Any]:
    rows = {}
    for variant in variant_rows:
        mode = f'{surface}:{variant.name}'
        if counter[f'{mode}.queries'] > 0:
            rows[variant.name] = summarize_with_labels(counter, mode)
    return rows


def pair_success(row: dict[str, Any]) -> float:
    return float(row['variant_pair_success_share'])


def rank_score(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(row['variant_pair_success_share']),
        float(row['mean_top95_overlap']),
        float(row['target_recall']),
    )


def choose_oracle(
    rows: dict[str, NativeResult],
    *,
    entry: Any,
    floor: float,
) -> NativeResult:
    baseline_docs = entry.baseline_docs
    candidates = []
    for result in rows.values():
        docs = [doc_id for doc_id, _score in result.native_rows]
        top95 = top_overlap(baseline_docs, docs, 95)
        ranks, scores = ranking_maps(result.native_rows)
        pair_counts = pair_counts_for_rows(
            baseline_ranks=entry.baseline_ranks,
            baseline_scores=entry.baseline_scores,
            rows=entry.dense_rows,
            variant_ranks=ranks,
            variant_scores=scores,
        )
        if top95 + 1.0e-12 < floor:
            continue
        candidates.append((
            pair_counts['variant_success'],
            -pair_counts['regressed_pairs'],
            top95,
            result,
        ))
    if not candidates:
        return max(rows.values(), key=lambda result: len(result.query.atom_ids))
    candidates.sort(key=lambda item: item[:3], reverse=True)
    return candidates[0][3]


def gate_passing_variants(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = payload['surfaces'].get('eval', {})
    raw_name = 'raw_pair_risk0.5_b192_s0.05'
    raw = rows.get(raw_name)
    if raw is None:
        return []
    raw_success = pair_success(raw)
    raw_top95 = float(raw['mean_top95_overlap'])
    passed = []
    for name, row in best_variants(rows, limit=len(rows)):
        if name == raw_name:
            continue
        lift = pair_success(row) - raw_success
        top95 = float(row['mean_top95_overlap'])
        min_top95 = min_dataset_top95(payload['surfaces'], name=name)
        if lift >= 0.005 and top95 >= raw_top95 and min_top95 >= 0.90:
            passed.append((name, row))
    return passed


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    raw_name = 'raw_pair_risk0.5_b192_s0.05'
    raw = rows.get(raw_name)
    if raw is None:
        return 'M1307 missing raw control; rerun with raw calibration.'
    passed = gate_passing_variants(payload)
    if passed:
        name, row = passed[0]
        return (
            f'M1307 finds calibration capacity: {name} beats raw pair success '
            f"{raw['variant_pair_success_share']:.6f}->"
            f"{row['variant_pair_success_share']:.6f} while preserving top95 "
            f"{raw['mean_top95_overlap']:.6f}->{row['mean_top95_overlap']:.6f}."
        )
    name, row = best_variants(rows, limit=1)[0]
    return (
        f'M1307 does not find enough calibration capacity. Best {name} has '
        f"pair success {row['variant_pair_success_share']:.6f} and top95 "
        f"{row['mean_top95_overlap']:.6f}; raw control has "
        f"{raw['variant_pair_success_share']:.6f} and "
        f"{raw['mean_top95_overlap']:.6f}."
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1307 Pair Calibration Oracle Native Replay',
        '',
        'M1307 freezes the M1288 pair/witness selected atom set and changes',
        'only coordinated impact calibration.  It also includes a query-level',
        'oracle over the calibration family to test upper-bound capacity.',
        '',
        '## Eval Best Variants',
        '',
        '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 | '
        'Top100 | Top256 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in best_variants(
        payload['surfaces'].get('eval', {}),
        limit=20,
    ):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['mean_top100_overlap']:.6f} | "
            f"{row['mean_top256_overlap']:.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Gate-Passing Calibration Variants',
        '',
        '| Variant | PairSuccess | Top95 | MinDatasetTop95 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    gated = gate_passing_variants(payload)
    for name, row in gated[:16]:
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{min_dataset_top95(payload['surfaces'], name=name):.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    if not gated:
        lines.append('| _none_ | - | - | - | - | - |')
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
    calib_variants = [variant for variant in variant_rows if variant.source == 'calib']
    oracle_variants = [variant for variant in variant_rows if variant.source == 'oracle']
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
                selected_by_group = {}
                for group, (target_model, risk_model) in models.items():
                    scored = score_entry_rows(
                        doc_atoms_by_dataset=pair_doc_atoms,
                        entry=entry,
                        feature_group=group,
                        names=names,
                        risk_model=risk_model,
                        target_model=target_model,
                    )
                    scored_by_group[group] = scored
                    selected_by_group[group] = {}

                native_by_name: dict[str, NativeResult] = {}
                for variant in calib_variants:
                    selected = selected_by_group[variant.feature_group].get(
                        variant.budget,
                    )
                    if selected is None:
                        selected = select_model(
                            scored_by_group[variant.feature_group],
                            budget=variant.budget,
                            risk_penalty=variant.risk_penalty,
                        )
                        selected_by_group[variant.feature_group][variant.budget] = selected
                    generated = apply_calibrated_atoms(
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
                    native_by_name[variant.name] = NativeResult(
                        native_rows=native_rows,
                        selected_rows=selected,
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

                for variant in oracle_variants:
                    chosen = choose_oracle(
                        native_by_name,
                        entry=entry,
                        floor=args.safe_top95_floor,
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
                            generated=chosen.query,
                            mode=f'{surface}:{variant.name}',
                            selected_rows=chosen.selected_rows,
                            variant_rows=chosen.native_rows,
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
            'calibrations': parse_csv(args.calibrations),
            'datasets': sorted(entries_by_dataset),
            'feature_groups': parse_csv(args.feature_groups),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'safe_top95_floor': args.safe_top95_floor,
            'scales': list(parse_floats(args.scales)),
            'sources': parse_csv(args.sources),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm1307_pair_calibration_oracle_native_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1307_native.json'
    output_md = args.output_md or args.output_root / 'm1307_native.md'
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
