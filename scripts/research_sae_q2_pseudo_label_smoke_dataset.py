#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


POLICY = {
    'purpose': 'weak_label_repair_smoke_input_only',
    'not_official_qrel': True,
    'not_safe_judged_negative': True,
    'trainable_without_additional_gate': False,
    'selection_rule': (
        'include only rows where pseudo label equals negative_label and '
        'confidence is greater than or equal to min_confidence'
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build a CPU-only weak pseudo-negative smoke dataset from LLM labels.',
    )
    parser.add_argument('--batch-jsonl', type=Path, required=True)
    parser.add_argument('--labels-jsonl', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--min-confidence', type=float, default=0.75)
    parser.add_argument('--negative-label', default='clearly_nonrelevant')
    parser.add_argument('--report-md', type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: JSONL parse error: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def index_by_pair_id(rows: list[dict[str, Any]], path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row_index, row in enumerate(rows, start=1):
        pair_id = row.get('pair_id')
        if pair_id is None:
            raise ValueError(f'{path}: row {row_index}: missing pair_id')
        pair_id = str(pair_id)
        if pair_id in indexed:
            raise ValueError(f'{path}: duplicate pair_id {pair_id!r}')
        indexed[pair_id] = row
    return indexed


def require_join(
    *,
    batch_by_pair_id: dict[str, dict[str, Any]],
    label_by_pair_id: dict[str, dict[str, Any]],
) -> None:
    labels_without_batch = sorted(set(label_by_pair_id) - set(batch_by_pair_id))
    batch_without_label = sorted(set(batch_by_pair_id) - set(label_by_pair_id))
    if labels_without_batch:
        sample = ', '.join(labels_without_batch[:10])
        raise ValueError(f'label rows missing batch rows for pair_id: {sample}')
    if batch_without_label:
        sample = ', '.join(batch_without_label[:10])
        raise ValueError(f'batch rows missing label rows for pair_id: {sample}')


def confidence_value(label_row: dict[str, Any], pair_id: str) -> float:
    try:
        return float(label_row.get('confidence'))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'pair_id {pair_id!r}: invalid confidence') from exc


def base_output_row(
    *,
    batch_row: dict[str, Any],
    label_row: dict[str, Any],
    confidence: float,
) -> dict[str, Any]:
    pseudo_label = label_row.get('label')
    return {
        'dataset': batch_row.get('dataset'),
        'compare_label': batch_row.get('compare_label'),
        'pair_id': batch_row.get('pair_id'),
        'query_id': batch_row.get('query_id'),
        'query_text': batch_row.get('query_text'),
        'positive_doc_id': batch_row.get('positive_doc_id'),
        'positive_text': batch_row.get('positive_text'),
        'positive_rank_in_b5_step1500': batch_row.get('positive_rank_in_b5_step1500'),
        'negative_doc_id': batch_row.get('candidate_doc_id'),
        'negative_text': batch_row.get('candidate_text'),
        'negative_rank_in_b5_step1500': batch_row.get('candidate_rank_in_b5_step1500'),
        'candidate_score': batch_row.get('candidate_score'),
        'pseudo_label': pseudo_label,
        'confidence': confidence,
        'rationale': label_row.get('rationale'),
        'provenance_note': (
            'LLM pseudo label for weak-label repair smoke only; not official qrel '
            'and not safe judged negative.'
        ),
        'batch_record': batch_row,
        'label_record': label_row,
    }


def excluded_reason(
    *,
    label: Any,
    confidence: float,
    min_confidence: float,
    negative_label: str,
) -> str:
    reasons: list[str] = []
    if label != negative_label:
        reasons.append('label_not_negative_label')
    if confidence < min_confidence:
        reasons.append('confidence_below_min_confidence')
    return '+'.join(reasons) if reasons else 'included'


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def count_by_field(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: Counter[str] = Counter(str(row.get(field)) for row in rows)
    return dict(sorted(counts.items()))


def count_by_dataset_and_compare(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: Counter[tuple[str, str]] = Counter(
        (str(row.get('dataset')), str(row.get('compare_label'))) for row in rows
    )
    out: dict[str, dict[str, int]] = {}
    for (dataset, compare_label), count in sorted(counts.items()):
        out.setdefault(dataset, {})[compare_label] = count
    return out


def build_manifest(
    *,
    args: argparse.Namespace,
    included: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
) -> dict[str, Any]:
    all_rows = included + excluded
    return {
        'batch_jsonl': str(args.batch_jsonl),
        'labels_jsonl': str(args.labels_jsonl),
        'out_dir': str(args.out_dir),
        'min_confidence': args.min_confidence,
        'negative_label': args.negative_label,
        'total_pairs': len(all_rows),
        'included_pairs': len(included),
        'excluded_pairs': len(excluded),
        'included_by_dataset': count_by_field(included, 'dataset'),
        'excluded_by_dataset': count_by_field(excluded, 'dataset'),
        'total_by_dataset': count_by_field(all_rows, 'dataset'),
        'included_by_compare_label': count_by_field(included, 'compare_label'),
        'excluded_by_compare_label': count_by_field(excluded, 'compare_label'),
        'total_by_compare_label': count_by_field(all_rows, 'compare_label'),
        'included_by_dataset_and_compare_label': count_by_dataset_and_compare(included),
        'excluded_by_dataset_and_compare_label': count_by_dataset_and_compare(excluded),
        'total_by_dataset_and_compare_label': count_by_dataset_and_compare(all_rows),
        'policy': POLICY,
        'trainable_without_additional_gate': False,
    }


def write_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        '# Q2 StageB B16 LLM 弱伪负样本 smoke 数据集',
        '',
        '本数据集来自 LLM 弱伪判定，仅可作为后续 weak-label repair smoke 的输入。',
        '它不是官方 qrel，也不是 safe judged negative；未经额外 gate 不得作为正式训练数据使用。',
        '',
        '## 生成参数',
        '',
        f"- batch-jsonl: `{manifest['batch_jsonl']}`",
        f"- labels-jsonl: `{manifest['labels_jsonl']}`",
        f"- min-confidence: `{manifest['min_confidence']}`",
        f"- negative-label: `{manifest['negative_label']}`",
        '',
        '## 统计',
        '',
        f"- total_pairs: {manifest['total_pairs']}",
        f"- included_pairs: {manifest['included_pairs']}",
        f"- excluded_pairs: {manifest['excluded_pairs']}",
        f"- trainable_without_additional_gate: {str(manifest['trainable_without_additional_gate']).lower()}",
        '',
        '## Included by dataset',
        '',
    ]
    for dataset, count in manifest['included_by_dataset'].items():
        lines.append(f'- {dataset}: {count}')
    lines.extend(['', '## Included by compare_label', ''])
    for compare_label, count in manifest['included_by_compare_label'].items():
        lines.append(f'- {compare_label}: {count}')
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    batch_rows = load_jsonl(args.batch_jsonl)
    label_rows = load_jsonl(args.labels_jsonl)
    batch_by_pair_id = index_by_pair_id(batch_rows, args.batch_jsonl)
    label_by_pair_id = index_by_pair_id(label_rows, args.labels_jsonl)
    require_join(batch_by_pair_id=batch_by_pair_id, label_by_pair_id=label_by_pair_id)

    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for batch_row in batch_rows:
        pair_id = str(batch_row['pair_id'])
        label_row = label_by_pair_id[pair_id]
        confidence = confidence_value(label_row, pair_id)
        out_row = base_output_row(
            batch_row=batch_row,
            label_row=label_row,
            confidence=confidence,
        )
        reason = excluded_reason(
            label=label_row.get('label'),
            confidence=confidence,
            min_confidence=args.min_confidence,
            negative_label=args.negative_label,
        )
        if reason == 'included':
            included.append(out_row)
        else:
            excluded_row = dict(out_row)
            excluded_row['excluded_reason'] = reason
            excluded.append(excluded_row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / 'weak_pairs.jsonl', included)
    write_jsonl(args.out_dir / 'excluded_pairs.jsonl', excluded)
    manifest = build_manifest(args=args, included=included, excluded=excluded)
    (args.out_dir / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.report_md, manifest)
    return manifest


def main() -> None:
    args = parse_args()
    try:
        manifest = run(args)
    except ValueError as exc:
        raise SystemExit(f'error: {exc}') from exc
    print(
        'wrote weak-label smoke dataset: '
        f"total={manifest['total_pairs']} "
        f"included={manifest['included_pairs']} "
        f"excluded={manifest['excluded_pairs']} "
        f"out_dir={manifest['out_dir']}"
    )


if __name__ == '__main__':
    main()
