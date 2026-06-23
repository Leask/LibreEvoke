#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_BASE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_train_pplx_candidate_root_h160_clean'
)
DEFAULT_AUDIT_ROOT = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-strong-s0-h160-q96-vs-a1-audit-v1'
)
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-strong-h160-q96oldonly-fns-ce-root-v1'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a CE-only A2-Strong candidate root by appending selected '
            'source-aligned q96-teacher-high/A1-low H160 rows as old-only '
            'overlay rows. Pairwise preferences are intentionally left empty.'
        ),
    )
    parser.add_argument('--base-root', type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument('--audit-root', type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        '--datasets',
        default='fiqa,nfcorpus,scifact',
        help='Comma-separated dataset allowlist for overlay rows; empty means all.',
    )
    parser.add_argument(
        '--required-class',
        action='append',
        default=[],
        help='Require at least one listed gap class. Can be repeated.',
    )
    parser.add_argument('--max-overlay-rows', type=int, default=0)
    parser.add_argument('--overlay-row-weight', type=float, default=1.0)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_a2_build_oldonly_overlay_root] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.symlink(source, target)
    except OSError:
        shutil.copyfile(source, target)


def parse_allowlist(raw: str) -> set[str]:
    return {
        item.strip()
        for item in str(raw).split(',')
        if item.strip()
    }


def load_selected_gap_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    dataset_allow = parse_allowlist(args.datasets)
    required_classes = set(args.required_class)
    selected: list[dict[str, Any]] = []
    for row in iter_jsonl(args.audit_root / 'a2_s0_checkpoint_gap_rows.jsonl'):
        dataset = str(row.get('dataset') or 'unknown')
        if dataset_allow and dataset not in dataset_allow:
            continue
        classes = {str(value) for value in row.get('gap_classes') or []}
        if required_classes and not (classes & required_classes):
            continue
        selected.append(row)
    selected.sort(
        key=lambda row: (
            0 if 'old_only_top20_gap' in set(row.get('gap_classes') or []) else 1,
            -int(row.get('rank_gap') or 0),
            int(row.get('teacher_rank') or 10**9),
            str(row.get('query_id') or ''),
        ),
    )
    if args.max_overlay_rows > 0:
        selected = selected[:args.max_overlay_rows]
    return selected


def overlay_row_from_base(
    row: dict[str, Any],
    gap: dict[str, Any],
    *,
    row_weight: float,
) -> dict[str, Any]:
    output = dict(row)
    original_id = str(row.get('id') or gap.get('row_index'))
    output['id'] = f'q2-a2-oldonly-q96-a1-gap:{gap["row_index"]}:{original_id}'
    output['row_weight'] = float(row_weight)
    output['row_category'] = f'oldonly_q96_a1_gap:{row.get("row_category") or "unknown"}'
    output['source_family'] = (
        'q2_a2_oldonly_overlay:'
        f'{gap.get("dataset") or "unknown"}:'
        f'{row.get("source_family") or "unknown"}'
    )
    output['old_only_positive_flag'] = True
    output['old_only_gap_classes'] = list(gap.get('gap_classes') or [])
    output['old_teacher_pairwise_preferences'] = []
    output['candidate_source_flags'] = {
        'h160_clean_original_candidates': True,
        'oldonly_q96_teacher_high_a1_low': True,
    }
    output['old_reference_source'] = 'm332_a13_q96d192_h160_checkpoint_gap'
    output['teacher_rank'] = gap.get('teacher_rank')
    output['student_rank'] = gap.get('student_rank')
    output['teacher_ranked_above_positive'] = gap.get('teacher_ranked_above_positive')
    output['student_ranked_above_positive'] = gap.get('student_ranked_above_positive')
    output['negative_judgement_type'] = 'none_ce_only'
    output['q2_a2_overlay_schema_version'] = 1
    output['q2_a2_source_row_id'] = original_id
    output['q2_a2_source_row_index'] = int(gap['row_index'])
    return output


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'{args.output_root} exists; pass --overwrite to replace it',
        )
    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    selected = load_selected_gap_rows(args)
    selected_by_index = {int(row['row_index']): row for row in selected}
    log(f'selected overlay rows: {len(selected_by_index)}')

    base_count = 0
    overlay_count = 0
    dataset_counts_base: Counter[str] = Counter()
    dataset_counts_overlay: Counter[str] = Counter()
    category_counts_overlay: Counter[str] = Counter()
    missing_gap_indices = set(selected_by_index)
    with (args.output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as out:
        for row_index, row in enumerate(iter_jsonl(args.base_root / 'candidate_rows.jsonl')):
            base_count += 1
            dataset = str(row.get('query_id', '')).split(':')[1] if str(row.get('query_id', '')).startswith('beir15:') else 'unknown'
            dataset_counts_base[dataset] += 1
            base_row = dict(row)
            base_row.setdefault('old_only_positive_flag', False)
            base_row.setdefault('old_teacher_pairwise_preferences', [])
            base_row.setdefault(
                'candidate_source_flags',
                {'h160_clean_original_candidates': True},
            )
            out.write(json.dumps(base_row, sort_keys=True) + '\n')

            gap = selected_by_index.get(row_index)
            if gap is None:
                continue
            missing_gap_indices.discard(row_index)
            overlay = overlay_row_from_base(
                row,
                gap,
                row_weight=args.overlay_row_weight,
            )
            out.write(json.dumps(overlay, sort_keys=True) + '\n')
            overlay_count += 1
            dataset_counts_overlay[str(gap.get('dataset') or 'unknown')] += 1
            category_counts_overlay[str(overlay.get('row_category') or 'unknown')] += 1

    for name in ('queries.jsonl', 'documents.jsonl', 'quality_qrels.json', 'manifest.json'):
        source = args.base_root / name
        if source.exists():
            link_or_copy(source, args.output_root / name)

    summary = {
        'schema_version': 1,
        'base_root': str(args.base_root),
        'audit_root': str(args.audit_root),
        'output_root': str(args.output_root),
        'datasets': sorted(parse_allowlist(args.datasets)),
        'required_class': list(args.required_class),
        'base_rows': base_count,
        'overlay_rows': overlay_count,
        'row_count': base_count + overlay_count,
        'overlay_share': overlay_count / max(1, base_count + overlay_count),
        'overlay_row_weight': float(args.overlay_row_weight),
        'base_dataset_counts': dict(sorted(dataset_counts_base.items())),
        'overlay_dataset_counts': dict(sorted(dataset_counts_overlay.items())),
        'overlay_category_counts': dict(sorted(category_counts_overlay.items())),
        'missing_gap_indices': sorted(missing_gap_indices)[:20],
        'missing_gap_indices_count': len(missing_gap_indices),
        'pairwise_preferences_total': 0,
        'notes': [
            'This root is CE-only. old_teacher_pairwise_preferences is empty.',
            'Overlay rows are physical duplicates of selected H160 rows with old-only metadata.',
        ],
    }
    write_json(args.output_root / 'q2_a2_oldonly_overlay_root_summary.json', summary)
    log(f'wrote root to {args.output_root}')
    log(f'base_rows={base_count} overlay_rows={overlay_count}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
