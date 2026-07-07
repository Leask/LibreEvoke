#!/usr/bin/env python3
"""Replay M719 pair-interaction selectors through the native signed-dot scorer.

M719 showed that dense-boundary pair interaction features can recover target
atom sets on held-out queries. M720 tests whether those selected atoms actually
move dense-boundary pairs safely in the native P1.3 / M549U signed-dot path.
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

import audit_m719_pair_interaction_features as m719_features
import psycopg
import train_m705_budgeted_set_selector as m705_selector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from audit_m703_expanded_budget_native_feasibility import pair_counts_for_rows
from audit_m703_expanded_budget_native_feasibility import ranking_maps
from audit_m703_expanded_budget_native_feasibility import top_overlap
from audit_m719_pair_interaction_features import build_atom_records
from audit_m719_pair_interaction_features import collect_entries
from audit_m719_pair_interaction_features import load_pair_doc_atoms
from audit_m719_pair_interaction_features import score_records
from audit_m719_pair_interaction_features import train_pair_models
from evaluate_p1_native_atoms_pg import default_postings_relation
from evaluate_p1_native_atoms_pg import load_doc_ord_map
from evaluate_p1_native_atoms_pg import query_postings_index
from evaluate_p1_native_atoms_pg import query_table_index
from evaluate_p1_native_atoms_pg import query_native_index
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args as m674_build_eval_args
from run_m674_native_bm25_rescue_sweep import relation_suffix
from train_m705_budgeted_set_selector import QueryEntry
from train_m717_risk_aware_target_set_selector import apply_selected_atoms


DEFAULT_OUTPUT_ROOT = Path('runs/m720_pair_interaction_native_replay_v1')
DEFAULT_SCORE_NAMES = 'pair_hgb_rp0,pair_hgb_rp05,pair_hgb_rp1'


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    scale: float
    score_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Replay M719 pair-interaction selectors natively.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument(
        '--doc-atom-table-template',
        default='ii42_p1_shared15.{suffix}_p1_a0125_atoms',
    )
    parser.add_argument(
        '--index-regclass-template',
        default='{base_schema}.docs_{suffix}_p1_a0125_idx',
    )
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument(
        '--semantic-backend',
        choices=('model', 'postings', 'table'),
        default='model',
    )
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
    parser.add_argument('--budgets', default='32,64')
    parser.add_argument('--scales', default='0.02,0.05,0.1')
    parser.add_argument('--score-names', default=DEFAULT_SCORE_NAMES)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def parse_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def format_template(
    template: str,
    *,
    args: argparse.Namespace,
    dataset: str,
) -> str:
    suffix = relation_suffix(dataset)
    return template.format(
        base_schema=args.base_schema,
        dataset=dataset,
        suffix=suffix,
    )


def build_eval_args(
    args: argparse.Namespace,
    *,
    dataset: str,
    preserve_top_k: int,
) -> argparse.Namespace:
    eval_args = m674_build_eval_args(
        args,
        dataset=dataset,
        preserve_top_k=preserve_top_k,
    )
    eval_args.doc_atom_table = format_template(
        args.doc_atom_table_template,
        args=args,
        dataset=dataset,
    )
    eval_args.index_regclass = format_template(
        args.index_regclass_template,
        args=args,
        dataset=dataset,
    )
    eval_args.semantic_backend = args.semantic_backend
    if args.atom_postings_table_template:
        eval_args.atom_postings_table = format_template(
            args.atom_postings_table_template,
            args=args,
            dataset=dataset,
        )
    else:
        eval_args.atom_postings_table = default_postings_relation(
            eval_args.doc_atom_table,
        )
    return eval_args


def native_ranked_rows(
    conn: psycopg.Connection[Any],
    *,
    doc_ord_map: list[str],
    eval_args: argparse.Namespace,
    query: Any,
) -> list[tuple[str, float]]:
    if getattr(eval_args, 'semantic_backend', 'model') == 'postings':
        return query_postings_index(
            conn,
            postings_relation=eval_args.atom_postings_table,
            query=query,
            k=eval_args.k,
        )
    if getattr(eval_args, 'semantic_backend', 'model') == 'table':
        return query_table_index(
            conn,
            relation=eval_args.doc_atom_table,
            query=query,
            k=eval_args.k,
        )
    native_rows = query_native_index(
        conn,
        index_regclass=eval_args.index_regclass,
        query=query,
        k=eval_args.k,
    )
    return [
        (doc_ord_map[doc_ord], score)
        for doc_ord, score in native_rows
        if 0 <= doc_ord < len(doc_ord_map)
    ]


def patch_imported_eval_helpers() -> None:
    m719_features.build_eval_args = build_eval_args
    m705_selector.build_eval_args = build_eval_args
    m705_selector.native_ranked_rows = native_ranked_rows


def variants(args: argparse.Namespace) -> list[Variant]:
    result = []
    for score_name in parse_csv(args.score_names):
        for budget in parse_ints(args.budgets):
            for scale in parse_floats(args.scales):
                result.append(Variant(
                    budget=budget,
                    name=f'{score_name}_b{budget}_s{scale:g}',
                    scale=scale,
                    score_name=score_name,
                ))
    return result


def candidate_by_atom(entry: QueryEntry) -> dict[int, dict[str, Any]]:
    return {
        int(row['atom_id']): row
        for row in entry.candidate_rows
    }


def select_records(
    *,
    entry: QueryEntry,
    records: list[dict[str, Any]],
    variant: Variant,
) -> list[dict[str, Any]]:
    candidates = candidate_by_atom(entry)
    ordered = sorted(
        records,
        key=lambda row: (
            -float(row['scores'][variant.score_name]),
            int(row['rank']),
            int(row['atom_id']),
        ),
    )
    selected = []
    seen = set()
    for row in ordered:
        atom_id = int(row['atom_id'])
        if atom_id in seen or atom_id not in candidates:
            continue
        selected_row = dict(candidates[atom_id])
        selected_row['is_negative_only'] = bool(row['is_negative_only'])
        selected_row['is_target'] = bool(row['is_target'])
        selected_row['selector_rank'] = int(row['rank'])
        selected_row['selector_score'] = float(
            row['scores'][variant.score_name],
        )
        selected.append(selected_row)
        seen.add(atom_id)
        if len(selected) >= variant.budget:
            break
    return selected


def add_counts(
    counter: Counter[str],
    *,
    entry: QueryEntry,
    generated_count: int,
    pair_counts: Counter[str],
    selected: list[dict[str, Any]],
    top95: float,
    top100: float,
    top256: float,
) -> None:
    target_atoms = set(entry.target_atoms)
    negative_only = set(entry.negative_only_atoms)
    counter['queries'] += 1
    counter['query_atom_count_sum'] += generated_count
    counter['selected_atoms'] += len(selected)
    counter['selected_target_atoms'] += sum(
        int(row['atom_id']) in target_atoms
        for row in selected
    )
    counter['selected_negative_only_atoms'] += sum(
        int(row['atom_id']) in negative_only
        for row in selected
    )
    counter['target_atoms'] += len(target_atoms)
    counter['top95_overlap_sum'] += top95
    counter['top100_overlap_sum'] += top100
    counter['top256_overlap_sum'] += top256
    for key, value in pair_counts.items():
        counter[key] += value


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


def group_records_by_entry(
    records: list[dict[str, Any]],
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, QueryEntry]]:
    by_entry: dict[int, list[dict[str, Any]]] = defaultdict(list)
    entry_by_id = {}
    for row in records:
        key = id(row['entry'])
        by_entry[key].append(row)
        entry_by_id[key] = row['entry']
    return by_entry, entry_by_id


def evaluate_entries(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[QueryEntry],
    records: list[dict[str, Any]],
    variant_rows: list[Variant],
) -> dict[str, Any]:
    records_by_entry, _entry_by_id = group_records_by_entry(records)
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
        entry_records = records_by_entry[id(entry)]
        for variant in variant_rows:
            selected = select_records(
                entry=entry,
                records=entry_records,
                variant=variant,
            )
            generated = apply_selected_atoms(
                max_query_atoms=args.max_query_atoms,
                query=entry.query,
                selected=selected,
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


def best_rows(rows: dict[str, Any], limit: int = 12) -> list[tuple[str, Any]]:
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -float(item[1]['variant_pair_success_share']),
            float(item[1]['regressed_pair_share']),
            -float(item[1]['mean_top95_overlap']),
            -float(item[1]['target_visibility_share']),
            item[0],
        ),
    )
    return ranked[:limit]


def interpret(payload: dict[str, Any]) -> str:
    ranked = best_rows(payload['surfaces']['eval'], limit=1000)
    passing = [
        (name, row)
        for name, row in ranked
        if (
            float(row['variant_pair_success_share'])
            > float(row['baseline_pair_success_share'])
            and int(row['fixed_pairs']) > int(row['regressed_pairs'])
            and float(row['mean_top95_overlap']) >= 0.97
        )
    ]
    if passing:
        name, row = passing[0]
        baseline = float(row['baseline_pair_success_share'])
        variant = float(row['variant_pair_success_share'])
        fixed = int(row['fixed_pairs'])
        regressed = int(row['regressed_pairs'])
        top95 = float(row['mean_top95_overlap'])
        target_recall = float(row['target_visibility_share'])
        negative = float(row['selected_negative_only_share'])
        return (
            f'M720 passes the canary gate: {name} improves eval pair success '
            f'{baseline:.6f}->{variant:.6f}, fixed/regressed '
            f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
            f'{target_recall:.6f}, negative-only {negative:.6f}.'
        )
    name, row = ranked[0]
    baseline = float(row['baseline_pair_success_share'])
    variant = float(row['variant_pair_success_share'])
    fixed = int(row['fixed_pairs'])
    regressed = int(row['regressed_pairs'])
    top95 = float(row['mean_top95_overlap'])
    target_recall = float(row['target_visibility_share'])
    negative = float(row['selected_negative_only_share'])
    return (
        f'M720 does not pass the canary gate. Best {name} has pair success '
        f'{variant:.6f} vs baseline {baseline:.6f}, fixed/regressed '
        f'{fixed}/{regressed}, top95 {top95:.6f}, target recall '
        f'{target_recall:.6f}, negative-only {negative:.6f}.'
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    patch_imported_eval_helpers()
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
        surfaces = evaluate_entries(
            conn,
            args=args,
            entries=entries,
            records=records,
            variant_rows=variant_rows,
        )
    datasets = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload = {
        'config': {
            'budgets': list(parse_ints(args.budgets)),
            'base_schema': args.base_schema,
            'datasets': parse_csv(args.datasets),
            'doc_atom_table_template': args.doc_atom_table_template,
            'index_regclass_template': args.index_regclass_template,
            'limit_queries': args.limit_queries,
            'pair_doc_atom_head': args.pair_doc_atom_head,
            'query_atoms_root': str(args.query_atoms_root),
            'scales': list(parse_floats(args.scales)),
            'score_names': parse_csv(args.score_names),
            'semantic_backend': args.semantic_backend,
            'atom_postings_table_template': args.atom_postings_table_template,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'schema': 'm720_pair_interaction_native_replay_v1',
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
        '# M720 Pair-Interaction Native Replay',
        '',
        (
            'M720 replays the M719 pair-interaction selector through the '
            'native P1.3 / M549U signed-dot scorer. This tests whether the '
            'target-set recovery signal actually moves dense-boundary pairs.'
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
        args.output_json = args.output_root / 'm720_summary.json'
    if args.output_md is None:
        args.output_md = args.output_root / 'm720_report.md'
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
