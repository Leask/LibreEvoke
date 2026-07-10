#!/usr/bin/env python3
"""Replay protected-head-aware set objective through the native scorer.

M1301 showed weak pair movement but spent protected-head overlap.  M1302 tests
whether protected-head preservation can be made part of the set objective
itself, rather than added as a post-hoc gate.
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
from audit_m1287_pair_witness_selector import top_atom_map
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m703_expanded_budget_native_feasibility import best_variants
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from build_m675_retrieval_posting_teacher import load_doc_atoms
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from replay_m1288_pair_witness_selector_native import add_counts_for_surface
from replay_m1288_pair_witness_selector_native import apply_selected_atoms
from replay_m1288_pair_witness_selector_native import min_dataset_top95
from replay_m1288_pair_witness_selector_native import summarize_surface
from replay_m1301_pair_witness_set_objective_native import WitnessSupport
from replay_m1301_pair_witness_set_objective_native import best_pair_row
from replay_m1301_pair_witness_set_objective_native import model_score
from replay_m1301_pair_witness_set_objective_native import witness_support_by_atom
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1302_protected_set_objective_native_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    coverage_weight: float
    feature_group: str
    head_weight: float
    name: str
    negative_weight: float
    risk_penalty: float
    scale: float
    source: str
    tail_weight: float


@dataclass(frozen=True)
class HeadSupport:
    head_align: float
    tail_align: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M1302 protected set objective natively.',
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
    parser.add_argument('--protected-doc-atom-head', type=int, default=32)
    parser.add_argument('--protected-tail-k', type=int, default=256)
    parser.add_argument('--feature-groups', default='pair')
    parser.add_argument(
        '--sources',
        default='pair,set_cov1,set_protect025,set_protect05,set_tailguard05',
    )
    parser.add_argument('--budgets', default='96,192')
    parser.add_argument('--risk-penalties', default='0.5,1')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def source_weights(source: str) -> tuple[float, float, float, float]:
    if source == 'pair':
        return 0.0, 0.0, 0.0, 0.0
    if source == 'set_cov1':
        return 1.0, 1.0, 0.0, 0.0
    if source == 'set_protect025':
        return 1.0, 1.0, 0.25, 0.25
    if source == 'set_protect05':
        return 1.0, 1.0, 0.5, 0.5
    if source == 'set_tailguard05':
        return 1.0, 1.0, 0.0, 0.5
    raise ValueError(f'unknown source: {source}')


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for group in parse_csv(args.feature_groups):
        for source in parse_csv(args.sources):
            cov_w, neg_w, head_w, tail_w = source_weights(source)
            for penalty in parse_floats(args.risk_penalties):
                for budget in parse_ints(args.budgets):
                    for scale in parse_floats(args.scales):
                        result.append(Variant(
                            budget=budget,
                            coverage_weight=cov_w,
                            feature_group=group,
                            head_weight=head_w,
                            name=(
                                f'{source}_{group}_risk{penalty:g}_'
                                f'b{budget}_s{scale:g}'
                            ),
                            negative_weight=neg_w,
                            risk_penalty=penalty,
                            scale=scale,
                            source=source,
                            tail_weight=tail_w,
                        ))
    return result


def load_protected_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[Any],
) -> dict[str, dict[str, dict[int, float]]]:
    ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        for doc_id in entry.baseline_docs[:args.protected_tail_k]:
            ids_by_dataset[entry.dataset].add(str(doc_id))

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
            doc_id: top_atom_map(row, head=args.protected_doc_atom_head)
            for doc_id, row in raw.items()
        }
    return result


def head_support_by_atom(
    *,
    doc_atoms_by_dataset: dict[str, dict[str, dict[int, float]]],
    entry: Any,
    preserve_top_k: int,
    protected_tail_k: int,
) -> dict[int, HeadSupport]:
    result = {}
    doc_atoms = doc_atoms_by_dataset[entry.dataset]
    head_docs = entry.baseline_docs[:preserve_top_k]
    tail_docs = entry.baseline_docs[preserve_top_k:protected_tail_k]
    for row in entry.candidate_rows:
        atom_id = int(row['atom_id'])
        query_impact = finite(row.get('impact'))
        head_align = 0.0
        tail_align = 0.0
        for doc_id in head_docs:
            doc_impact = finite(doc_atoms.get(str(doc_id), {}).get(atom_id))
            head_align += max(0.0, query_impact * doc_impact)
        for doc_id in tail_docs:
            doc_impact = finite(doc_atoms.get(str(doc_id), {}).get(atom_id))
            tail_align += max(0.0, query_impact * doc_impact)
        result[atom_id] = HeadSupport(
            head_align=head_align,
            tail_align=tail_align,
        )
    return result


def select_protected_set(
    rows: list[dict[str, Any]],
    *,
    head_by_atom: dict[int, HeadSupport],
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
    head_norm = max(
        1.0,
        max((support.head_align for support in head_by_atom.values()),
            default=0.0),
    )
    tail_norm = max(
        1.0,
        max((support.tail_align for support in head_by_atom.values()),
            default=0.0),
    )

    for _index in range(min(variant.budget, len(remaining))):
        best_index = 0
        best_score = float('-inf')
        for row_index, row in enumerate(remaining):
            atom_id = int(row['atom_id'])
            witness = support_by_atom.get(
                atom_id,
                WitnessSupport(frozenset(), frozenset()),
            )
            head = head_by_atom.get(atom_id, HeadSupport(0.0, 0.0))
            positive_gain = len(
                witness.positive_tokens - covered_positive
            ) / positive_norm
            negative_gain = len(
                witness.negative_tokens - covered_negative
            ) / negative_norm
            head_gain = head.head_align / head_norm
            tail_gain = head.tail_align / tail_norm
            score = (
                model_score(row, risk_penalty=variant.risk_penalty)
                + variant.coverage_weight * positive_gain
                - variant.negative_weight * negative_gain
                + variant.head_weight * head_gain
                - variant.tail_weight * tail_gain
            )
            if score > best_score:
                best_index = row_index
                best_score = score
        chosen = remaining.pop(best_index)
        witness = support_by_atom.get(
            int(chosen['atom_id']),
            WitnessSupport(frozenset(), frozenset()),
        )
        covered_positive.update(witness.positive_tokens)
        covered_negative.update(witness.negative_tokens)
        selected.append(chosen)
    return selected


def gate_passing_variants(payload: dict[str, Any]) -> list[tuple[str, Any]]:
    rows = payload['surfaces'].get('eval', {})
    pair_best = best_pair_row(rows)
    if not pair_best:
        return []
    pair_success = float(pair_best[1]['variant_pair_success_share'])
    pair_top95 = float(pair_best[1]['mean_top95_overlap'])
    passed = []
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
            and top95 >= pair_top95
            and min_top95 >= 0.90
        ):
            passed.append((name, row))
    return passed


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1302 produced no eval rows; check input splits.'
    pair_best = best_pair_row(rows)
    ranked = best_variants(rows, limit=len(rows))
    if not pair_best:
        return 'M1302 has no pair baseline row; rerun with --sources pair,...'
    pair_name, pair_row = pair_best
    pair_success = float(pair_row['variant_pair_success_share'])
    pair_top95 = float(pair_row['mean_top95_overlap'])
    passed = gate_passing_variants(payload)
    if passed:
        name, row = passed[0]
        set_success = float(row['variant_pair_success_share'])
        top95 = float(row['mean_top95_overlap'])
        return (
            f'M1302 passes the protected set gate: {name} beats {pair_name} '
            f'pair success {pair_success:.6f}->{set_success:.6f} while '
            f'preserving top95 {pair_top95:.6f}->{top95:.6f}.'
        )
    best_name, best = ranked[0]
    best_success = float(best['variant_pair_success_share'])
    best_top95 = float(best['mean_top95_overlap'])
    return (
        f'M1302 does not pass the protected set gate. Best {best_name} has '
        f'pair success {best_success:.6f} and top95 {best_top95:.6f}; pair '
        f'control {pair_name} has {pair_success:.6f} and {pair_top95:.6f}.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1302 Protected Set Objective Native Replay',
        '',
        'M1302 adds protected-head awareness to the M1301 set objective.  The',
        'goal is to keep the pair/witness movement while avoiding the top95',
        'overlap loss observed in M1301.',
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
        '## Gate-Passing Protected Variants',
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
        protected_doc_atoms = load_protected_doc_atoms(
            conn,
            args=args,
            entries=entries,
        )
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
                head_by_atom = head_support_by_atom(
                    doc_atoms_by_dataset=protected_doc_atoms,
                    entry=entry,
                    preserve_top_k=args.preserve_top_k,
                    protected_tail_k=args.protected_tail_k,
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
                    selected = select_protected_set(
                        scored_by_group[variant.feature_group],
                        head_by_atom=head_by_atom,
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
        'schema': 'm1302_protected_set_objective_native_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1302_native.json'
    output_md = args.output_md or args.output_root / 'm1302_native.md'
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
