#!/usr/bin/env python3
"""Oracle query-CUB x pair/witness native replay.

M1297 showed that a global CUB allowed prior is too coarse.  M1298 asks a
cleaner upper-bound question: if query-specific CUB target atoms are known,
can they improve the M1288 pair/witness source by intersection/front-loading?

This is not deployable.  It is a source-composition capacity test.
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

from audit_m1224_cub_specific_atom_observability import allowed_atoms
from audit_m1224_cub_specific_atom_observability import atom_contrast
from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from audit_m1224_cub_specific_atom_observability import top_cub_target_rows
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
from replay_m1295_multi_objective_pair_native import Variant as ApplyVariant
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1298_query_cub_pair_oracle_native_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    risk_penalty: float
    scale: float
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay oracle query-CUB x pair source composition.',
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
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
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
    parser.add_argument('--sources', default='pair,cub_front,cub_only')
    parser.add_argument('--budgets', default='96,192')
    parser.add_argument('--risk-penalties', default='0.5,1')
    parser.add_argument('--scales', default='0.05')
    parser.add_argument('--cub-min-positive-count', type=int, default=2)
    parser.add_argument('--cub-min-ratio', type=float, default=1.5)
    parser.add_argument('--cub-target-top-n', type=int, default=8)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--progress-every', type=int, default=10)
    return parser.parse_args()


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for source in parse_csv(args.sources):
        if source not in {'pair', 'cub_front', 'cub_only'}:
            raise ValueError(f'unknown source: {source}')
        for penalty in parse_floats(args.risk_penalties):
            for budget in parse_ints(args.budgets):
                for scale in parse_floats(args.scales):
                    result.append(Variant(
                        budget=budget,
                        name=(
                            f'{source}_risk{penalty:g}_b{budget}_s{scale:g}'
                        ),
                        risk_penalty=penalty,
                        scale=scale,
                        source=source,
                    ))
    return result


def pair_score(row: dict[str, Any], risk_penalty: float) -> float:
    return (
        finite(row.get('m1287_target_score'))
        - risk_penalty * finite(row.get('m1287_risk_score'))
    )


def select_rows(
    rows: list[dict[str, Any]],
    *,
    cub_targets: set[int],
    variant: Variant,
) -> list[dict[str, Any]]:
    if variant.source == 'cub_only':
        candidates = [
            row for row in rows
            if int(row['atom_id']) in cub_targets
        ]
        candidates.sort(key=lambda row: (
            -pair_score(row, variant.risk_penalty),
            int(row['atom_id']),
        ))
        return candidates[:variant.budget]
    ordered = list(rows)
    if variant.source == 'cub_front':
        ordered.sort(key=lambda row: (
            int(row['atom_id']) not in cub_targets,
            -pair_score(row, variant.risk_penalty),
            int(row['atom_id']),
        ))
    else:
        ordered.sort(key=lambda row: (
            -pair_score(row, variant.risk_penalty),
            int(row['atom_id']),
        ))
    return ordered[:variant.budget]


def load_query_cub_targets(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    datasets: list[str],
) -> tuple[dict[str, set[int]], dict[str, Any]]:
    rows_by_dataset = {
        dataset: collect_cub_examples(conn, args=args, dataset=dataset)
        for dataset in datasets
    }
    targets = {}
    stats = {}
    for heldout in datasets:
        train_atoms = [
            row
            for dataset, payload in rows_by_dataset.items()
            if dataset != heldout
            for row in payload['atom_rows']
        ]
        contrast = atom_contrast(train_atoms)
        allowed = allowed_atoms(
            contrast,
            min_positive_count=args.cub_min_positive_count,
            min_ratio=args.cub_min_ratio,
        )
        selected_count = 0
        for example in rows_by_dataset[heldout]['examples']:
            key = f'{example["dataset"]}:{example["query_id"]}'
            selected = {
                int(row['atom_id'])
                for row in top_cub_target_rows(
                    example,
                    allowed,
                    top_n=args.cub_target_top_n,
                )
            }
            targets[key] = selected
            selected_count += len(selected)
        query_count = len(rows_by_dataset[heldout]['examples'])
        stats[heldout] = {
            'allowed_atom_count': len(allowed),
            'mean_query_cub_targets': (
                selected_count / max(1, query_count)
            ),
            'query_count': query_count,
            'train_atom_rows': len(train_atoms),
        }
    return targets, stats


def interpret(payload: dict[str, Any]) -> str:
    rows = payload['surfaces'].get('eval', {})
    if not rows:
        return 'M1298 produced no eval rows.'
    best_name, best = best_variants(rows, limit=1)[0]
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
        pair_neg = float(pair_best[1]['selected_negative_only_share'])
        best_success = float(best['variant_pair_success_share'])
        best_top95 = float(best['mean_top95_overlap'])
        best_neg = float(best['selected_negative_only_share'])
        if (
            not best_name.startswith('pair_')
            and best_success >= pair_success - 0.01
            and (
                best_top95 > pair_top95 + 0.002
                or best_neg < pair_neg * 0.75
            )
        ):
            return (
                f'{best_name} improves the oracle source-composition '
                'frontier.  This justifies a deployable query-CUB source '
                'approximation.'
            )
    return (
        f'{best_name} is best; even query-specific CUB target composition '
        'does not improve pair-only on this smoke.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1298 Query-CUB Pair Oracle Native Replay',
        '',
        'M1298 tests oracle query-specific CUB target atoms as a source',
        'composition signal for the M1288 pair/witness source.',
        '',
        '## Query-CUB Target Folds',
        '',
        '| Heldout | Queries | TrainAtomRows | AllowedAtoms | MeanTargets |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, row in sorted(payload['cub_target_stats'].items()):
        lines.append(
            f"| `{dataset}` | {row['query_count']} | "
            f"{row['train_atom_rows']} | {row['allowed_atom_count']} | "
            f"{row['mean_query_cub_targets']:.3f} |"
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
    datasets = parse_csv(args.datasets)
    entries = collect_entries(args)
    names = raw_feature_names(entries)
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        pair_doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
        cub_targets, cub_target_stats = load_query_cub_targets(
            conn,
            args=args,
            datasets=datasets,
        )
    target_model, risk_model, model_stats = fit_models(
        entries,
        doc_atoms_by_dataset=pair_doc_atoms,
        feature_group=args.feature_group,
        names=names,
    )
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
                scored = score_entry_rows(
                    doc_atoms_by_dataset=pair_doc_atoms,
                    entry=entry,
                    feature_group=args.feature_group,
                    names=names,
                    risk_model=risk_model,
                    target_model=target_model,
                )
                key = f'{entry.dataset}:{entry.query.query_id}'
                targets = cub_targets.get(key, set())
                for variant in variant_rows:
                    selected = select_rows(
                        scored,
                        cub_targets=targets,
                        variant=variant,
                    )
                    apply_variant = ApplyVariant(
                        budget=variant.budget,
                        feature_group=args.feature_group,
                        movement_weight=0.0,
                        name=variant.name,
                        risk_penalty=variant.risk_penalty,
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
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'cub_min_positive_count': args.cub_min_positive_count,
            'cub_min_ratio': args.cub_min_ratio,
            'cub_target_top_n': args.cub_target_top_n,
            'datasets': sorted(entries_by_dataset),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'scales': list(parse_floats(args.scales)),
            'sources': parse_csv(args.sources),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'cub_target_stats': cub_target_stats,
        'elapsed_seconds': time.monotonic() - started,
        'model_stats': model_stats,
        'schema': 'm1298_query_cub_pair_oracle_native_v1',
        'surfaces': surfaces,
    }
    payload['interpretation'] = interpret(payload)
    output_json = args.output_json or args.output_root / 'm1298_native.json'
    output_md = args.output_md or args.output_root / 'm1298_native.md'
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
