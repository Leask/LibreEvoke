#!/usr/bin/env python3
"""Replay a set-level pair/witness objective through the native scorer.

M1300 stopped row-level selector/source churn and asked for a small
set-objective capacity test.  M1301 keeps the M1288 pair/witness source fixed,
but selects atoms greedily as a set: each added atom gets credit for new
dense-boundary positive witness coverage and is penalized for new negative
witness coverage.  This is still a teacher-side probe, not a deployable
policy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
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
from audit_m1287_pair_witness_selector import select_model
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_counts_for_surface
from replay_m1288_pair_witness_selector_native import apply_selected_atoms
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_surface
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1301_pair_witness_set_objective_native_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    coverage_weight: float
    feature_group: str
    name: str
    negative_weight: float
    risk_penalty: float
    scale: float
    source: str


@dataclass(frozen=True)
class WitnessSupport:
    negative_tokens: frozenset[str]
    positive_tokens: frozenset[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1301 set-level pair/witness objective natively.',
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
    parser.add_argument('--sources', default='pair,set_cov025,set_cov05,set_cov1')
    parser.add_argument('--budgets', default='96,192')
    parser.add_argument('--risk-penalties', default='0.5,1')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def source_weights(source: str) -> tuple[float, float]:
    if source == 'pair':
        return 0.0, 0.0
    if source == 'set_cov025':
        return 0.25, 0.25
    if source == 'set_cov05':
        return 0.5, 0.5
    if source == 'set_cov1':
        return 1.0, 1.0
    if source == 'set_cov05_neg1':
        return 0.5, 1.0
    raise ValueError(f'unknown source: {source}')


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for group in parse_csv(args.feature_groups):
        for source in parse_csv(args.sources):
            coverage_weight, negative_weight = source_weights(source)
            for penalty in parse_floats(args.risk_penalties):
                for budget in parse_ints(args.budgets):
                    for scale in parse_floats(args.scales):
                        result.append(Variant(
                            budget=budget,
                            coverage_weight=coverage_weight,
                            feature_group=group,
                            name=(
                                f'{source}_{group}_risk{penalty:g}_'
                                f'b{budget}_s{scale:g}'
                            ),
                            negative_weight=negative_weight,
                            risk_penalty=penalty,
                            scale=scale,
                            source=source,
                        ))
    return result


def witness_support_by_atom(
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    entry: Any,
) -> dict[int, WitnessSupport]:
    positive: dict[int, set[str]] = defaultdict(set)
    negative: dict[int, set[str]] = defaultdict(set)
    doc_atoms = doc_atoms_by_dataset[entry.dataset]
    impacts = {
        int(row['atom_id']): finite(row.get('impact'))
        for row in entry.candidate_rows
    }
    for pair_index, row in enumerate(entry.dense_rows):
        positive_doc = str(row['positive_doc_id'])
        negative_doc = str(row['negative_doc_id'])
        positive_atoms = doc_atoms.get(positive_doc, {})
        negative_atoms = doc_atoms.get(negative_doc, {})
        for atom_id, query_impact in impacts.items():
            pos_impact = finite(positive_atoms.get(atom_id))
            neg_impact = finite(negative_atoms.get(atom_id))
            if query_impact * pos_impact > 0.0:
                positive[atom_id].add(f'{pair_index}:{positive_doc}')
            if query_impact * neg_impact > 0.0:
                negative[atom_id].add(f'{pair_index}:{negative_doc}')
    return {
        atom_id: WitnessSupport(
            negative_tokens=frozenset(negative.get(atom_id, set())),
            positive_tokens=frozenset(positive.get(atom_id, set())),
        )
        for atom_id in impacts
    }


def model_score(row: dict[str, Any], *, risk_penalty: float) -> float:
    return (
        finite(row.get('m1287_target_score'))
        - risk_penalty * finite(row.get('m1287_risk_score'))
    )


def select_set_objective(
    rows: list[dict[str, Any]],
    *,
    support_by_atom: dict[int, WitnessSupport],
    variant: Variant,
) -> list[dict[str, Any]]:
    if variant.source == 'pair':
        return select_model(
            rows,
            budget=variant.budget,
            risk_penalty=variant.risk_penalty,
        )

    remaining = list(rows)
    selected: list[dict[str, Any]] = []
    covered_positive: set[str] = set()
    covered_negative: set[str] = set()
    all_positive = set().union(*(
        support.positive_tokens for support in support_by_atom.values()
    )) if support_by_atom else set()
    all_negative = set().union(*(
        support.negative_tokens for support in support_by_atom.values()
    )) if support_by_atom else set()
    positive_norm = max(1, len(all_positive))
    negative_norm = max(1, len(all_negative))

    for _index in range(min(variant.budget, len(remaining))):
        best_index = 0
        best_score = float('-inf')
        for row_index, row in enumerate(remaining):
            atom_id = int(row['atom_id'])
            support = support_by_atom.get(
                atom_id,
                WitnessSupport(frozenset(), frozenset()),
            )
            positive_gain = len(
                support.positive_tokens - covered_positive
            ) / positive_norm
            negative_gain = len(
                support.negative_tokens - covered_negative
            ) / negative_norm
            score = (
                model_score(row, risk_penalty=variant.risk_penalty)
                + variant.coverage_weight * positive_gain
                - variant.negative_weight * negative_gain
            )
            if score > best_score:
                best_index = row_index
                best_score = score
        chosen = remaining.pop(best_index)
        support = support_by_atom.get(
            int(chosen['atom_id']),
            WitnessSupport(frozenset(), frozenset()),
        )
        covered_positive.update(support.positive_tokens)
        covered_negative.update(support.negative_tokens)
        selected.append(chosen)
    return selected


def gate_passing_variants(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = payload['surfaces'].get('eval', {})
    passed = []
    pair_best = best_pair_row(rows)
    pair_success = (
        float(pair_best[1]['variant_pair_success_share']) if pair_best else 0.0
    )
    for name, row in best_variants(rows, limit=len(rows)):
        if name.startswith('pair_'):
            continue
        lift = float(row['variant_pair_success_share']) - pair_success
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        min_top95 = min_dataset_top95(payload['surfaces'], name=name)
        if (
            lift >= 0.005
            and fixed >= 2 * max(1, regressed)
            and top95 >= 0.95
            and min_top95 >= 0.90
        ):
            passed.append((name, row))
    return passed


def best_pair_row(rows: dict[str, Any]) -> tuple[str, Any] | None:
    pair_rows = {
        name: row for name, row in rows.items()
        if name.startswith('pair_')
    }
    ranked = best_variants(pair_rows, limit=1)
    return ranked[0] if ranked else None


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1301 produced no eval rows; check input splits.'
    pair_best = best_pair_row(rows)
    ranked = best_variants(rows, limit=len(rows))
    if not pair_best:
        return 'M1301 has no pair baseline row; rerun with --sources pair,...'
    pair_name, pair_row = pair_best
    pair_success = float(pair_row['variant_pair_success_share'])
    passed = gate_passing_variants(payload)
    if passed:
        name, row = passed[0]
        set_success = float(row['variant_pair_success_share'])
        return (
            f'M1301 set objective passes the small gate: {name} beats '
            f'{pair_name} pair success {pair_success:.6f}->{set_success:.6f}. '
            'Scale cautiously and keep pair-only as the control.'
        )
    best_name, best = ranked[0]
    best_success = float(best['variant_pair_success_share'])
    if best_name != pair_name and best_success > pair_success:
        return (
            f'M1301 finds weak set-objective lift but fails the gate: '
            f'{best_name} beats {pair_name} {pair_success:.6f}->'
            f'{best_success:.6f}. Do not scale until fixed/regressed and '
            'protected overlap improve.'
        )
    return (
        f'M1301 does not beat the pair-only control. Best {best_name} has '
        f'pair success {best_success:.6f}; pair control {pair_name} has '
        f'{pair_success:.6f}. Stop set-level coverage variants unless the '
        'objective interface changes.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1301 Pair/Witness Set Objective Native Replay',
        '',
        'M1301 tests the M1300 recommendation: select added atoms as a set',
        'rather than as independent selector rows.  The set objective rewards',
        'new dense-boundary positive witness coverage and penalizes new',
        'negative witness coverage, then replays the result through the native',
        'P1 scorer.',
        '',
        'This is a capacity probe.  It still uses dense-boundary witness',
        'documents, so it is not a deployable policy.',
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

    pair_best = best_pair_row(payload['surfaces'].get('eval', {}))
    lines.extend([
        '',
        '## Pair Control',
        '',
        '| Variant | PairSuccess | Fixed | Regressed | Top95 | TargetRecall | NegOnly |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    if pair_best:
        name, row = pair_best
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['target_recall']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )
    else:
        lines.append('| _missing_ | - | - | - | - | - | - |')

    lines.extend([
        '',
        '## Gate-Passing Set Variants',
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
        '## Dataset Eval Best Variants',
        '',
    ])
    for surface, rows in sorted(payload['surfaces'].items()):
        if not surface.startswith('eval:dataset:'):
            continue
        lines.extend([
            f"### {surface.removeprefix('eval:dataset:')}",
            '',
            '| Variant | PairSuccess | Baseline | Fixed | Regressed | Top95 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ])
        for name, row in best_variants(rows, limit=5):
            lines.append(
                f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
                f"{row['baseline_pair_success_share']:.6f} | "
                f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
                f"{row['mean_top95_overlap']:.6f} |"
            )
        lines.append('')

    lines.extend([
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
                support_by_atom = witness_support_by_atom(
                    doc_atoms_by_dataset=pair_doc_atoms,
                    entry=entry,
                )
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
                    selected = select_set_objective(
                        scored_by_group[variant.feature_group],
                        support_by_atom=support_by_atom,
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
        'schema': 'm1301_pair_witness_set_objective_native_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1301_native.json'
    output_md = args.output_md or args.output_root / 'm1301_native.md'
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
