#!/usr/bin/env python3
"""Evaluate banded set construction over M717 target/risk scores.

M717's plain global top-k selector did not pass eval. M718 keeps the same
models and tests whether query-local rank-band quotas can recover target-like
sets without adding BM25, qrels, reranking, or dataset-specific tuning.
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

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import native_ranked_rows
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m717_risk_aware_target_set_selector import apply_selected_atoms
from train_m717_risk_aware_target_set_selector import collect_entries
from train_m717_risk_aware_target_set_selector import score_rows
from train_m717_risk_aware_target_set_selector import train_models


DEFAULT_OUTPUT_ROOT = Path('runs/m718_banded_target_set_selector_v1')


@dataclass(frozen=True)
class Variant:
    band_mode: str
    budget: int
    name: str
    risk_penalty: float
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M718 banded target-set selector.',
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
    parser.add_argument('--budgets', default='16,32')
    parser.add_argument('--risk-penalties', default='0,0.5')
    parser.add_argument('--scales', default='0.05,0.1')
    parser.add_argument('--band-modes', default='balanced3,tail_focus')
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for budget in parse_ints(args.budgets):
        for scale in parse_floats(args.scales):
            for risk_penalty in parse_floats(args.risk_penalties):
                for mode in parse_csv(args.band_modes):
                    result.append(Variant(
                        band_mode=mode,
                        budget=budget,
                        name=(
                            f'{mode}_b{budget}_s{scale:g}_'
                            f'rp{risk_penalty:g}'
                        ),
                        risk_penalty=risk_penalty,
                        scale=scale,
                    ))
    return result


def band_for_rank(rank: int, mode: str) -> int:
    if mode == 'balanced3' or mode == 'tail_focus':
        if rank <= 384:
            return 0
        if rank <= 768:
            return 1
        return 2
    raise ValueError(f'unknown band mode: {mode}')


def quotas_for(variant: Variant) -> list[int]:
    budget = variant.budget
    if variant.band_mode == 'balanced3':
        first = budget // 3
        second = budget // 3
        return [first, second, budget - first - second]
    if variant.band_mode == 'tail_focus':
        first = budget // 4
        second = budget // 4
        return [first, second, budget - first - second]
    raise ValueError(f'unknown band mode: {variant.band_mode}')


def select_banded_rows(
    scored_rows: list[dict[str, Any]],
    variant: Variant,
) -> list[dict[str, Any]]:
    bands: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        bands[band_for_rank(int(row['rank']), variant.band_mode)].append(row)
    selected = []
    seen = set()
    for band, quota in enumerate(quotas_for(variant)):
        rows = bands.get(band, [])
        for row in rows[:quota]:
            atom_id = int(row['atom_id'])
            if atom_id in seen:
                continue
            selected.append(row)
            seen.add(atom_id)
    if len(selected) < variant.budget:
        for row in scored_rows:
            atom_id = int(row['atom_id'])
            if atom_id in seen:
                continue
            selected.append(row)
            seen.add(atom_id)
            if len(selected) >= variant.budget:
                break
    return selected[:variant.budget]


def add_counts(
    counter: Counter[str],
    *,
    entry: Any,
    generated_count: int,
    pair_counts: Counter[str],
    selected: list[dict[str, Any]],
    top95: float,
    top100: float,
    top256: float,
) -> None:
    prefix = ''
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    counter[prefix + 'queries'] += 1
    counter[prefix + 'query_atom_count_sum'] += generated_count
    counter[prefix + 'selected_atoms'] += len(selected)
    counter[prefix + 'selected_target_atoms'] += sum(
        int(row['atom_id']) in target_atoms
        for row in selected
    )
    counter[prefix + 'selected_negative_only_atoms'] += sum(
        int(row['atom_id']) in negative_only
        for row in selected
    )
    counter[prefix + 'target_atoms'] += len(target_atoms)
    counter[prefix + 'top95_overlap_sum'] += top95
    counter[prefix + 'top100_overlap_sum'] += top100
    counter[prefix + 'top256_overlap_sum'] += top256
    for key, value in pair_counts.items():
        counter[prefix + key] += value


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    pairs = int(counter['pairs'])
    queries = int(counter['queries'])
    selected = int(counter['selected_atoms'])
    target_atoms = int(counter['target_atoms'])
    return {
        'baseline_pair_success_share': share(
            counter['baseline_success'],
            pairs,
        ),
        'fixed_pair_share': share(counter['fixed_pairs'], pairs),
        'fixed_pairs': int(counter['fixed_pairs']),
        'mean_query_atom_count': share(
            counter['query_atom_count_sum'],
            queries,
        ),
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
        'target_visibility_share': share(
            counter['selected_target_atoms'],
            target_atoms,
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
    entries: list[Any],
    risk_model: Any,
    target_model: Any,
    variant_rows: list[Variant],
) -> dict[str, Any]:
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
        for variant in variant_rows:
            scored_rows = score_rows(
                entry=entry,
                risk_model=risk_model,
                target_model=target_model,
                variant=variant,
            )
            selected = select_banded_rows(scored_rows, variant)
            generated = apply_selected_atoms(
                max_query_atoms=args.max_query_atoms,
                query=entry.query,
                selected=selected,
                variant=variant,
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
                    generated_count=len(generated.atom_ids),
                    pair_counts=pair_counts,
                    selected=selected,
                    top95=top_overlap(entry.baseline_docs, variant_docs, 95),
                    top100=top_overlap(entry.baseline_docs, variant_docs, 100),
                    top256=top_overlap(entry.baseline_docs, variant_docs, 256),
                )
    return {
        surface: {
            name: summarize_counter(counter)
            for name, counter in rows.items()
        }
        for surface, rows in counters.items()
    }


def best_rows(rows: dict[str, Any], limit: int = 10) -> list[tuple[str, Any]]:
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
    target_recall = float(row['target_visibility_share'])
    negative = float(row['selected_negative_only_share'])
    if variant > baseline and fixed > regressed and top95 >= 0.97:
        return (
            f'M718 passes the canary gate: {name} improves eval pair success '
            f'{baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
            f'{target_recall:.6f}, negative-only {negative:.6f}.'
        )
    return (
        f'M718 does not pass the canary gate. Best {name} has pair success '
        f'{variant:.6f} vs baseline {baseline:.6f}, fixed/regressed '
        f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
        f'{target_recall:.6f}, negative-only {negative:.6f}.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    variant_rows = variants(args)
    with psycopg.connect(args.dsn) as conn:
        entries = collect_entries(conn, args)
        target_model, risk_model, training = train_models(entries)
        surfaces = evaluate_entries(
            conn,
            args=args,
            entries=entries,
            risk_model=risk_model,
            target_model=target_model,
            variant_rows=variant_rows,
        )
    datasets = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload = {
        'config': {
            'band_modes': parse_csv(args.band_modes),
            'budgets': list(parse_ints(args.budgets)),
            'datasets': parse_csv(args.datasets),
            'limit_queries': args.limit_queries,
            'risk_penalties': list(parse_floats(args.risk_penalties)),
            'scales': list(parse_floats(args.scales)),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm718_banded_target_set_selector_v1',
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
        '| Variant | Pair success | Baseline | Fixed | Regressed | Top95 | '
        'Target recall | Target selected | Negative-only |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in best_rows(rows, limit=12):
        lines.append(
            f"| `{name}` | {row['variant_pair_success_share']:.6f} | "
            f"{row['baseline_pair_success_share']:.6f} | "
            f"{row['fixed_pairs']} | {row['regressed_pairs']} | "
            f"{row['mean_top95_overlap']:.6f} | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_target_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} |"
        )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M718 Banded Target-Set Selector',
        '',
        (
            'M718 reuses M717 target/risk models but changes set construction '
            'from global top-k to rank-band quotas. It tests whether M717 '
            'failed because useful target atoms are deep in the candidate list.'
        ),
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
        args.output_json = args.output_root / 'm718_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm718_report.md'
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
