#!/usr/bin/env python3
"""Audit rank-preserving pair-interaction source construction.

M1283/M1284 showed that post-selection harm is not observable enough for a
deployable gate.  M1285 moves the constraint before selection: score candidate
atoms by pair-boundary utility while penalizing support in the baseline head.

This is a pre-native source frontier audit.  It should only lead to native
replay if a rank-preserving source keeps target visibility while reducing
head-impact/risk.
"""

from __future__ import annotations

import argparse
import json
import math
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

import audit_m1283_pair_interaction_harm_separability as m1283
import audit_m1284_head_support_harm_separability as m1284
import train_m720_pair_interaction_native_replay as m720
from run_m674_native_bm25_rescue_sweep import DATASETS


DEFAULT_OUTPUT_ROOT = Path('runs/m1285_rank_preserving_source_v1')


@dataclass(frozen=True)
class Variant:
    budget: int
    name: str
    score_mode: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit rank-preserving pair-interaction source variants.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default='ii42_shared15')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--training-rows', type=Path,
                        default=m1283.DEFAULT_TRAINING_ROWS)
    parser.add_argument('--query-atoms-root', type=Path,
                        default=m1283.DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--m722-root', type=Path, default=m1283.DEFAULT_M722_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--semantic-backend', choices=('model', 'postings', 'table'),
                        default='postings')
    parser.add_argument('--doc-atom-table-template',
                        default='ii42_p1p3.{suffix}_p1_a000_atoms')
    parser.add_argument('--index-regclass-template',
                        default='{base_schema}.docs_{suffix}_p1_a000_idx')
    parser.add_argument('--atom-postings-table-template', default='')
    parser.add_argument('--score-name', default='pair_hgb_rp1')
    parser.add_argument('--budgets', default='16,32,64')
    parser.add_argument('--scale', type=float, default=0.02)
    parser.add_argument('--head-doc-sizes', default='10,50')
    parser.add_argument('--head-doc-atom-head', type=int, default=48)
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
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in m1283.parse_csv(value)]


def variants(args: argparse.Namespace) -> list[Variant]:
    modes = (
        'rp1',
        'rank_head10_l025',
        'rank_head10_l05',
        'rank_head10_l1',
        'rank_head50_l025',
        'rank_head50_l05',
        'rank_head50_l1',
        'ratio_head10',
        'ratio_head50',
    )
    return [
        Variant(
            budget=budget,
            name=f'{mode}_b{budget}',
            score_mode=mode,
        )
        for budget in parse_ints(args.budgets)
        for mode in modes
    ]


def atom_head_features(
    *,
    doc_atoms: dict[str, dict[int, float]],
    entry: Any,
    head_size: int,
    row: dict[str, Any],
) -> dict[str, float]:
    atom_id = int(row['atom_id'])
    query_impact = m1283.finite(row['candidate'].get('impact'))
    contribs = []
    for doc_id in entry.baseline_docs[:head_size]:
        doc_impact = doc_atoms.get(str(doc_id), {}).get(atom_id)
        if doc_impact is None:
            continue
        contribs.append(query_impact * float(doc_impact))
    return {
        f'head{head_size}_abs_sum': sum(abs(value) for value in contribs),
        f'head{head_size}_signed_sum': sum(contribs),
        f'head{head_size}_support_count': float(len(contribs)),
        f'head{head_size}_max_abs': max([abs(value) for value in contribs] or [0.0]),
    }


def enrich_records(
    *,
    doc_atoms: dict[str, dict[int, float]],
    entry: Any,
    head_sizes: list[int],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = m720.candidate_by_atom(entry)
    enriched = []
    for row in records:
        atom_id = int(row['atom_id'])
        if atom_id not in candidates:
            continue
        current = dict(row)
        current['candidate'] = candidates[atom_id]
        current['base_score'] = m1283.finite(row['scores'].get('pair_hgb_rp1'))
        current['target_score'] = m1283.finite(row['scores'].get('pair_hgb_rp0'))
        current['risk_score'] = current['target_score'] - current['base_score']
        for head_size in head_sizes:
            current.update(atom_head_features(
                doc_atoms=doc_atoms,
                entry=entry,
                head_size=head_size,
                row=current,
            ))
        enriched.append(current)
    return enriched


def rank_positions(
    rows: list[dict[str, Any]],
    *,
    key: str,
    reverse: bool,
) -> dict[int, float]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -m1283.finite(row.get(key)) if reverse else m1283.finite(row.get(key)),
            int(row['rank']),
            int(row['atom_id']),
        ),
    )
    return {
        int(row['atom_id']): float(rank)
        for rank, row in enumerate(ordered, start=1)
    }


def score_rows(rows: list[dict[str, Any]], mode: str) -> dict[int, float]:
    base_rank = rank_positions(rows, key='base_score', reverse=True)
    h10_rank = rank_positions(rows, key='head10_abs_sum', reverse=False)
    h50_rank = rank_positions(rows, key='head50_abs_sum', reverse=False)
    scores = {}
    for row in rows:
        atom_id = int(row['atom_id'])
        base = m1283.finite(row.get('base_score'))
        h10 = m1283.finite(row.get('head10_abs_sum'))
        h50 = m1283.finite(row.get('head50_abs_sum'))
        if mode == 'rp1':
            score = base
        elif mode == 'rank_head10_l025':
            score = -base_rank[atom_id] - 0.25 * h10_rank[atom_id]
        elif mode == 'rank_head10_l05':
            score = -base_rank[atom_id] - 0.50 * h10_rank[atom_id]
        elif mode == 'rank_head10_l1':
            score = -base_rank[atom_id] - h10_rank[atom_id]
        elif mode == 'rank_head50_l025':
            score = -base_rank[atom_id] - 0.25 * h50_rank[atom_id]
        elif mode == 'rank_head50_l05':
            score = -base_rank[atom_id] - 0.50 * h50_rank[atom_id]
        elif mode == 'rank_head50_l1':
            score = -base_rank[atom_id] - h50_rank[atom_id]
        elif mode == 'ratio_head10':
            score = base / (1.0 + math.log1p(max(0.0, h10)))
        elif mode == 'ratio_head50':
            score = base / (1.0 + math.log1p(max(0.0, h50)))
        else:
            raise ValueError(f'unknown mode: {mode}')
        scores[atom_id] = score
    return scores


def select_variant(rows: list[dict[str, Any]], variant: Variant) -> list[dict[str, Any]]:
    scores = score_rows(rows, variant.score_mode)
    ordered = sorted(
        rows,
        key=lambda row: (
            -scores[int(row['atom_id'])],
            int(row['rank']),
            int(row['atom_id']),
        ),
    )
    return ordered[:variant.budget]


def update_counter(
    counter: Counter[str],
    *,
    entry: Any,
    selected: list[dict[str, Any]],
) -> None:
    selected_atoms = {int(row['atom_id']) for row in selected}
    targets = set(entry.target_atoms)
    risks = set(entry.negative_only_atoms)
    counter['queries'] += 1
    counter['selected_atoms'] += len(selected)
    counter['selected_target_atoms'] += len(selected_atoms & targets)
    counter['selected_negative_only_atoms'] += len(selected_atoms & risks)
    counter['target_atoms'] += len(targets)
    for row in selected:
        counter['head10_abs_sum'] += m1283.finite(row.get('head10_abs_sum'))
        counter['head50_abs_sum'] += m1283.finite(row.get('head50_abs_sum'))
        counter['selector_score_sum'] += m1283.finite(row.get('base_score'))


def summarize_counter(counter: Counter[str]) -> dict[str, Any]:
    selected = int(counter['selected_atoms'])
    target_atoms = int(counter['target_atoms'])
    return {
        'mean_head10_abs': (
            counter['head10_abs_sum'] / float(selected)
            if selected else 0.0
        ),
        'mean_head50_abs': (
            counter['head50_abs_sum'] / float(selected)
            if selected else 0.0
        ),
        'mean_selector_score': (
            counter['selector_score_sum'] / float(selected)
            if selected else 0.0
        ),
        'queries': int(counter['queries']),
        'selected_atoms': selected,
        'selected_negative_only_share': (
            counter['selected_negative_only_atoms'] / float(selected)
            if selected else 0.0
        ),
        'selected_target_share': (
            counter['selected_target_atoms'] / float(selected)
            if selected else 0.0
        ),
        'target_atoms': target_atoms,
        'target_visibility_share': (
            counter['selected_target_atoms'] / float(target_atoms)
            if target_atoms else 0.0
        ),
    }


def score_summary(row: dict[str, Any], baseline: dict[str, Any]) -> float:
    target_loss = max(
        0.0,
        baseline['target_visibility_share'] - row['target_visibility_share'],
    )
    head_gain = (
        baseline['mean_head10_abs'] - row['mean_head10_abs']
    ) / max(1.0e-9, baseline['mean_head10_abs'])
    risk_gain = (
        baseline['selected_negative_only_share']
        - row['selected_negative_only_share']
    )
    return head_gain + 2.0 * risk_gain - 4.0 * target_loss


def build_source_rows(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    head_sizes = parse_ints(args.head_doc_sizes)
    variants_rows = variants(args)
    counters: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    m720.patch_imported_eval_helpers()
    with psycopg.connect(args.dsn) as conn:
        entries = m720.collect_entries(conn, args)
        pair_doc_atoms = m720.load_pair_doc_atoms(
            conn,
            args=args,
            entries=entries,
        )
        records = m720.build_atom_records(
            args=args,
            doc_atoms_by_dataset=pair_doc_atoms,
            entries=entries,
        )
        target_model, risk_model, training = m720.train_pair_models(records)
        m720.score_records(
            records=records,
            risk_model=risk_model,
            target_model=target_model,
        )
        head_atoms = m1284.load_head_doc_atoms(
            conn,
            args=args,
            entries=entries,
            max_head=max(head_sizes),
        )
        by_entry, _entry_by_id = m720.group_records_by_entry(records)
        for entry in entries:
            rows = enrich_records(
                doc_atoms=head_atoms[entry.dataset],
                entry=entry,
                head_sizes=head_sizes,
                records=by_entry[id(entry)],
            )
            for variant in variants_rows:
                selected = select_variant(rows, variant)
                surfaces = ['all', 'train' if entry.split == 'train' else 'eval']
                surfaces.append('dataset:' + entry.dataset)
                for surface in surfaces:
                    update_counter(
                        counters[surface][variant.name],
                        entry=entry,
                        selected=selected,
                    )
    surfaces = {
        surface: {
            name: summarize_counter(counter)
            for name, counter in rows.items()
        }
        for surface, rows in counters.items()
    }
    metadata = {
        'head_doc_sizes': head_sizes,
        'training': training,
        'variant_count': len(variants_rows),
    }
    return surfaces, metadata


def best_rows(rows: dict[str, Any], *, baseline_name: str) -> list[tuple[str, Any]]:
    baseline = rows[baseline_name]
    ranked = list(rows.items())
    ranked.sort(
        key=lambda item: (
            -score_summary(item[1], baseline),
            -float(item[1]['target_visibility_share']),
            float(item[1]['mean_head10_abs']),
            float(item[1]['selected_negative_only_share']),
            item[0],
        ),
    )
    return ranked


def interpret(payload: dict[str, Any]) -> str:
    eval_rows = payload['surfaces']['eval']
    baseline_name = 'rp1_b64' if 'rp1_b64' in eval_rows else 'rp1_b32'
    baseline = eval_rows[baseline_name]
    best_name, best = best_rows(eval_rows, baseline_name=baseline_name)[0]
    target_drop = (
        baseline['target_visibility_share']
        - best['target_visibility_share']
    )
    head_reduction = (
        baseline['mean_head10_abs'] - best['mean_head10_abs']
    ) / max(1.0e-9, baseline['mean_head10_abs'])
    if best_name != baseline_name and target_drop <= 0.02 and head_reduction >= 0.10:
        return (
            f'M1285 finds a candidate rank-preserving source: {best_name} '
            f'reduces mean head10 impact by {head_reduction:.2%} while target '
            f'visibility drops by {target_drop:.4f}.  It can proceed to a '
            f'small native replay gate.'
        )
    return (
        'M1285 does not find a replay-worthy rank-preserving source.  The '
        'head-impact penalty either fails to reduce risk enough or gives up '
        'too much target visibility; do not continue this source construction '
        'without a more structural interface.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1285 Rank-Preserving Source Construction Audit',
        '',
        'M1285 tests whether moving rank preservation into source selection',
        'improves the pair-interaction frontier before native replay.',
        '',
        '## Eval Frontier',
        '',
        '| Variant | TargetVis | TargetShare | NegShare | Head10Abs | '
        'Head50Abs | BaseScore |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    eval_rows = payload['surfaces']['eval']
    baseline_name = 'rp1_b64' if 'rp1_b64' in eval_rows else 'rp1_b32'
    for name, row in best_rows(eval_rows, baseline_name=baseline_name)[:16]:
        lines.append(
            f"| `{name}` | "
            f"{row['target_visibility_share']:.6f} | "
            f"{row['selected_target_share']:.6f} | "
            f"{row['selected_negative_only_share']:.6f} | "
            f"{row['mean_head10_abs']:.6f} | "
            f"{row['mean_head50_abs']:.6f} | "
            f"{row['mean_selector_score']:.6f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    surfaces, metadata = build_source_rows(args)
    payload = {
        'config': {
            'budgets': parse_ints(args.budgets),
            'datasets': m1283.parse_csv(args.datasets),
            'head_doc_sizes': parse_ints(args.head_doc_sizes),
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'metadata': metadata,
        'schema': 'm1285_rank_preserving_source_v1',
        'surfaces': {
            key: value
            for key, value in surfaces.items()
            if key in {'all', 'eval', 'train'}
        },
    }
    payload['datasets'] = {
        key[8:]: value
        for key, value in surfaces.items()
        if key.startswith('dataset:')
    }
    payload['interpretation'] = interpret(payload)
    return payload


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm1285_rank_preserving_source.json'
    output_md = args.output_md or args.output_root / 'm1285_rank_preserving_source.md'
    payload = evaluate(args)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    eval_rows = payload['surfaces']['eval']
    baseline_name = 'rp1_b64' if 'rp1_b64' in eval_rows else 'rp1_b32'
    best_name, best = best_rows(eval_rows, baseline_name=baseline_name)[0]
    print(json.dumps({
        'best_eval_variant': best_name,
        'best_eval_target_visibility': best['target_visibility_share'],
        'interpretation': payload['interpretation'],
        'output_json': str(output_json),
        'output_md': str(output_md),
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
