#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s50-reordered-roots-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export S49 apply rows as downstream-consumable reordered candidate roots.',
    )
    parser.add_argument('--apply-rows', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', required=True)
    parser.add_argument(
        '--sidecar-mode',
        choices=('symlink', 'copy', 'skip'),
        default='symlink',
        help='How to materialize queries.jsonl/documents.jsonl/quality_qrels.json in each output root.',
    )
    parser.add_argument(
        '--include-unmatched',
        action='store_true',
        help='Copy original rows that were not present in apply rows. Default writes only applied rows.',
    )
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def safe_name(value: str) -> str:
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_')
    return text[:160] or 'candidate_root'


def row_identity(row: dict[str, Any], row_index: int) -> tuple[str, str]:
    return (
        str(row.get('id') or row.get('row_id') or row_index),
        str(row.get('query_id') or ''),
    )


def apply_identity(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get('row_id') or ''), str(row.get('query_id') or ''))


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def dcg(labels: Sequence[float], k: int) -> float:
    total = 0.0
    for index, label in enumerate(labels[:k]):
        total += (math.pow(2.0, max(float(label), 0.0)) - 1.0) / math.log2(index + 2.0)
    return total


def ndcg_at(labels: Sequence[float], k: int) -> float:
    values = [float(value) for value in labels]
    ideal = dcg(sorted(values, reverse=True), k)
    return dcg(values, k) / ideal if ideal > 0.0 else 0.0


def first_positive_rank(labels: Sequence[float]) -> int | None:
    for index, value in enumerate(labels, start=1):
        if float(value) > 0.0:
            return index
    return None


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def order_indices(old_doc_ids: Sequence[str], final_doc_ids: Sequence[str]) -> list[int]:
    positions: dict[str, deque[int]] = defaultdict(deque)
    for index, doc_id in enumerate(old_doc_ids):
        positions[str(doc_id)].append(index)
    output: list[int] = []
    for doc_id in final_doc_ids:
        queue = positions.get(str(doc_id))
        if not queue:
            raise ValueError(f'final_order_doc_ids contains unknown or duplicate doc_id: {doc_id}')
        output.append(queue.popleft())
    leftovers = sum(len(queue) for queue in positions.values())
    if leftovers:
        raise ValueError('final_order_doc_ids did not consume all original candidate_doc_ids')
    return output


def reorder_aligned_lists(row: dict[str, Any], indices: Sequence[int], candidate_count: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, list) and len(value) == candidate_count:
            output[key] = [value[index] for index in indices]
        else:
            output[key] = value
    return output


def materialize_sidecar(source_root: Path, output_root: Path, name: str, mode: str) -> str:
    source = source_root / name
    target = output_root / name
    if not source.exists():
        return 'missing'
    if target.exists() or target.is_symlink():
        target.unlink()
    if mode == 'skip':
        return 'skipped'
    if mode == 'copy':
        shutil.copy2(source, target)
        return 'copied'
    target.symlink_to(source)
    return 'symlinked'


def load_apply_rows(path: Path) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        root = str(row.get('candidate_root') or '')
        if not root:
            raise ValueError(f'apply row missing candidate_root: {row}')
        block = grouped.setdefault(
            root,
            {
                'root': root,
                'bank': str(row.get('bank') or Path(root).name),
                'rows': {},
            },
        )
        key = apply_identity(row)
        if key in block['rows']:
            raise ValueError(f'duplicate apply row key for {root}: {key}')
        block['rows'][key] = row
    return grouped


def rewrite_root(
    *,
    source_root: Path,
    apply_block: dict[str, Any],
    output_root: Path,
    sidecar_mode: str,
    include_unmatched: bool,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    apply_by_key: dict[tuple[str, str], dict[str, Any]] = apply_block['rows']
    used_apply_keys: set[tuple[str, str]] = set()
    source_rows_path = source_root / 'candidate_rows.jsonl'
    output_rows_path = output_root / 'candidate_rows.jsonl'

    rows_written = 0
    matched_rows = 0
    copied_unmatched_rows = 0
    rerank_rows = 0
    top_changed_rows = 0
    original_ndcg20: list[float] = []
    reordered_ndcg20: list[float] = []
    original_first_positive: list[int | None] = []
    reordered_first_positive: list[int | None] = []
    candidate_depth_counts: dict[int, int] = {}
    source_row_count = 0

    with output_rows_path.open('w', encoding='utf-8') as output:
        for source_row_count, row in enumerate(read_jsonl(source_rows_path), start=1):
            raw_index = source_row_count - 1
            key = row_identity(row, raw_index)
            apply_row = apply_by_key.get(key)
            if apply_row is None:
                if include_unmatched:
                    output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
                    rows_written += 1
                    copied_unmatched_rows += 1
                continue

            old_doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
            final_doc_ids = [str(value) for value in apply_row.get('final_order_doc_ids') or []]
            if len(old_doc_ids) != len(final_doc_ids):
                raise ValueError(
                    f'candidate depth mismatch for {source_root} {key}: '
                    f'{len(old_doc_ids)} != {len(final_doc_ids)}',
                )
            indices = order_indices(old_doc_ids, final_doc_ids)
            labels_before = [finite_float(value) for value in row.get('labels') or []]
            rewritten = reorder_aligned_lists(row, indices, len(old_doc_ids))
            rewritten['candidate_doc_ids'] = final_doc_ids
            rewritten['rankstage_l2_reordered'] = True
            rewritten['rankstage_l2_source_candidate_root'] = str(source_root)
            rewritten['rankstage_l2_gate_probability'] = finite_float(
                apply_row.get('gate_probability'),
            )
            rewritten['rankstage_l2_gate_threshold'] = finite_float(
                apply_row.get('gate_threshold'),
            )
            rewritten['rankstage_l2_should_rerank'] = bool(apply_row.get('should_rerank'))
            rewritten['rankstage_l2_selected_scale'] = str(apply_row.get('selected_scale') or '')
            rewritten['rankstage_l2_selected_score_policy'] = str(
                apply_row.get('selected_score_policy') or '',
            )
            rewritten['rankstage_l2_top_changed'] = bool(apply_row.get('top_changed'))
            rewritten['rankstage_l2_original_top_doc_id'] = str(
                apply_row.get('original_top_doc_id') or '',
            )
            rewritten['rankstage_l2_selected_top_doc_id'] = str(
                apply_row.get('selected_top_doc_id') or '',
            )
            rewritten['rankstage_l2_ordered_top_scores'] = [
                finite_float(value)
                for value in apply_row.get('ordered_top_scores') or []
            ]
            output.write(json.dumps(rewritten, ensure_ascii=False, sort_keys=True) + '\n')

            labels_after = [finite_float(value) for value in rewritten.get('labels') or []]
            if labels_before and len(labels_before) == len(old_doc_ids):
                original_ndcg20.append(ndcg_at(labels_before, 20))
                reordered_ndcg20.append(ndcg_at(labels_after, 20))
                original_first_positive.append(first_positive_rank(labels_before))
                reordered_first_positive.append(first_positive_rank(labels_after))
            rows_written += 1
            matched_rows += 1
            used_apply_keys.add(key)
            if bool(apply_row.get('should_rerank')):
                rerank_rows += 1
            if bool(apply_row.get('top_changed')):
                top_changed_rows += 1
            candidate_depth_counts[len(final_doc_ids)] = candidate_depth_counts.get(len(final_doc_ids), 0) + 1

    missing_apply_keys = sorted(set(apply_by_key) - used_apply_keys)
    if missing_apply_keys:
        sample = ', '.join(f'{row_id}/{query_id}' for row_id, query_id in missing_apply_keys[:5])
        raise ValueError(f'{len(missing_apply_keys)} apply rows were not found in {source_root}: {sample}')

    sidecars = {
        name: materialize_sidecar(source_root, output_root, name, sidecar_mode)
        for name in ('queries.jsonl', 'documents.jsonl', 'quality_qrels.json')
    }

    summary = {
        'source_root': str(source_root),
        'output_root': str(output_root),
        'bank': str(apply_block.get('bank') or output_root.name),
        'source_rows': source_row_count,
        'apply_rows': len(apply_by_key),
        'rows_written': rows_written,
        'matched_rows': matched_rows,
        'copied_unmatched_rows': copied_unmatched_rows,
        'include_unmatched': include_unmatched,
        'rerank_rows': rerank_rows,
        'noop_rows': matched_rows - rerank_rows,
        'rerank_rate': rerank_rows / matched_rows if matched_rows else 0.0,
        'top_changed_rows': top_changed_rows,
        'top_changed_rate': top_changed_rows / matched_rows if matched_rows else 0.0,
        'candidate_depth_counts': {
            str(key): value for key, value in sorted(candidate_depth_counts.items())
        },
        'sidecars': sidecars,
        'metrics': {
            'rows_with_labels': len(reordered_ndcg20),
            'source_candidate_order_ndcg@20': mean(original_ndcg20),
            'reordered_candidate_order_ndcg@20': mean(reordered_ndcg20),
            'delta_vs_source_candidate_order_ndcg@20': (
                mean(reordered_ndcg20) - mean(original_ndcg20)
            ),
            'original_first_positive_missing': sum(
                1 for value in original_first_positive if value is None
            ),
            'reordered_first_positive_missing': sum(
                1 for value in reordered_first_positive if value is None
            ),
        },
    }
    write_json(output_root / 'rankstage_l2_reordered_candidate_root_summary.json', summary)
    return summary


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- apply_rows: `{summary['apply_rows']}`",
        f"- output_root: `{summary['output_root']}`",
        '',
        '| bank | rows | rerank rows | top changed | source-order NDCG@20 | reordered NDCG@20 | delta vs source | output |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for root_summary in summary['roots']:
        metrics = root_summary['metrics']
        lines.append(
            f"| {root_summary['bank']} | {root_summary['matched_rows']} | "
            f"{root_summary['rerank_rows']} | {root_summary['top_changed_rows']} | "
            f"{metrics['source_candidate_order_ndcg@20']:.6f} | "
            f"{metrics['reordered_candidate_order_ndcg@20']:.6f} | "
            f"{metrics['delta_vs_source_candidate_order_ndcg@20']:+.6f} | "
            f"`{root_summary['output_root']}` |",
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.force:
        raise FileExistsError(f'output root is not empty, use --force: {args.output_root}')
    args.output_root.mkdir(parents=True, exist_ok=True)
    apply_groups = load_apply_rows(args.apply_rows)
    candidate_roots_dir = args.output_root / 'candidate_roots'
    roots_summary: list[dict[str, Any]] = []
    used_output_names: set[str] = set()
    for source_root_text, apply_block in sorted(apply_groups.items()):
        source_root = Path(source_root_text)
        output_name = safe_name(str(apply_block.get('bank') or source_root.name))
        if output_name in used_output_names:
            digest = hashlib.sha1(source_root_text.encode('utf-8')).hexdigest()[:8]
            output_name = f'{output_name}_{digest}'
        used_output_names.add(output_name)
        roots_summary.append(
            rewrite_root(
                source_root=source_root,
                apply_block=apply_block,
                output_root=candidate_roots_dir / output_name,
                sidecar_mode=str(args.sidecar_mode),
                include_unmatched=bool(args.include_unmatched),
            ),
        )

    total_rows = sum(int(root['matched_rows']) for root in roots_summary)
    total_rerank = sum(int(root['rerank_rows']) for root in roots_summary)
    weighted_original = sum(
        int(root['metrics']['rows_with_labels'])
        * float(root['metrics']['source_candidate_order_ndcg@20'])
        for root in roots_summary
    )
    weighted_reordered = sum(
        int(root['metrics']['rows_with_labels'])
        * float(root['metrics']['reordered_candidate_order_ndcg@20'])
        for root in roots_summary
    )
    labeled_rows = sum(int(root['metrics']['rows_with_labels']) for root in roots_summary)
    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'apply_rows': str(args.apply_rows),
        'output_root': str(args.output_root),
        'candidate_roots_dir': str(candidate_roots_dir),
        'sidecar_mode': str(args.sidecar_mode),
        'include_unmatched': bool(args.include_unmatched),
        'root_count': len(roots_summary),
        'rows': total_rows,
        'rerank_rows': total_rerank,
        'noop_rows': total_rows - total_rerank,
        'weighted_metrics': {
            'rows_with_labels': labeled_rows,
            'source_candidate_order_ndcg@20': (
                weighted_original / labeled_rows if labeled_rows else 0.0
            ),
            'reordered_candidate_order_ndcg@20': (
                weighted_reordered / labeled_rows if labeled_rows else 0.0
            ),
            'delta_vs_source_candidate_order_ndcg@20': (
                (weighted_reordered - weighted_original) / labeled_rows
                if labeled_rows
                else 0.0
            ),
        },
        'roots': roots_summary,
        'outputs': {
            'summary_json': str(args.output_root / 'rankstage_l2_reordered_candidate_roots_summary.json'),
            'summary_md': str(args.output_root / 'rankstage_l2_reordered_candidate_roots_summary.md'),
        },
    }
    write_json(args.output_root / 'rankstage_l2_reordered_candidate_roots_summary.json', summary)
    write_markdown(args.output_root / 'rankstage_l2_reordered_candidate_roots_summary.md', summary)
    print(
        json.dumps(
            {
                'output_root': str(args.output_root),
                'root_count': len(roots_summary),
                'rows': total_rows,
                'rerank_rows': total_rerank,
                'delta_vs_source_candidate_order_ndcg@20': (
                    summary['weighted_metrics']['delta_vs_source_candidate_order_ndcg@20']
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
