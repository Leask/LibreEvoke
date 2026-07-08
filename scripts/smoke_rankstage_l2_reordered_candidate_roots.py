#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import time
from pathlib import Path
from typing import Any

from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
    summarize_bank,
    summarize_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Smoke-test RankStage-L2 reordered candidate roots with the eval loader.',
    )
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--candidate-label', action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--max-rows', type=int, default=128)
    parser.add_argument('--seed', type=int, default=43100)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def labels(args: argparse.Namespace) -> list[str]:
    if args.candidate_label:
        if len(args.candidate_label) != len(args.candidate_root):
            raise ValueError('--candidate-label count must match --candidate-root count')
        return [str(value) for value in args.candidate_label]
    return [root_label(root) for root in args.candidate_root]


def sidecar_status(root: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    for name in ('candidate_rows.jsonl', 'queries.jsonl', 'documents.jsonl', 'quality_qrels.json'):
        path = root / name
        if path.is_symlink():
            output[name] = f'symlink->{path.resolve()}'
        elif path.exists():
            output[name] = 'file'
        else:
            output[name] = 'missing'
    return output


def first_row_shape(bank: Any) -> dict[str, Any]:
    return {
        'row_id': bank.row_ids[0],
        'query_id': bank.query_ids[0],
        'candidate_depth': bank.candidate_depths[0],
        'scored_doc_count': len(bank.candidate_doc_ids[0][: int(bank.doc_embeddings.shape[1])]),
        'query_embedding_dim': int(bank.query_embeddings.shape[1]),
        'doc_embedding_shape': list(bank.doc_embeddings[0].shape),
    }


def compact_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    raw = summarize_rows(rows)
    return {key: float(raw[key]) for key in METRIC_KEYS}


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- candidate_k: `{summary['candidate_k']}`",
        f"- max_rows: `{summary['max_rows']}`",
        '',
        '| root | rows | dropped | source-order NDCG@20 | source-order MRR@20 | positive@20 rate |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, block in summary['roots'].items():
        rows = int(block['bank_summary']['kept_rows'])
        dropped = sum(int(value) for value in block['bank_summary']['dropped_rows'].values())
        metrics = block['source_order_metrics']
        lines.append(
            f"| {label} | {rows} | {dropped} | "
            f"{metrics['ndcg@20']:.6f} | {metrics['mrr@20']:.6f} | "
            f"{block['bank_summary']['positive_in_top20_rate']:.6f} |",
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root_labels = labels(args)
    roots: dict[str, Any] = {}
    weighted_ndcg20 = 0.0
    weighted_mrr20 = 0.0
    total_rows = 0
    for index, (root, label) in enumerate(zip(args.candidate_root, root_labels)):
        bank = load_ood_eval_bank(
            root,
            name=label,
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + index,
        )
        source_rows = metric_rows_for_scores(
            bank=bank,
            label='source_order',
            scores=None,
            depth=int(args.candidate_k),
        )
        source_metrics = compact_metrics(source_rows)
        total_rows += bank.kept_rows
        weighted_ndcg20 += bank.kept_rows * source_metrics['ndcg@20']
        weighted_mrr20 += bank.kept_rows * source_metrics['mrr@20']
        roots[label] = {
            'root': str(root),
            'sidecars': sidecar_status(root),
            'bank_summary': summarize_bank(bank),
            'first_row_shape': first_row_shape(bank),
            'source_order_metrics': source_metrics,
        }
    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'candidate_k': int(args.candidate_k),
        'max_rows': int(args.max_rows),
        'row_count': total_rows,
        'weighted_source_order_metrics': {
            'ndcg@20': weighted_ndcg20 / total_rows if total_rows else 0.0,
            'mrr@20': weighted_mrr20 / total_rows if total_rows else 0.0,
        },
        'roots': roots,
        'outputs': {
            'summary_json': str(args.output_dir / 'rankstage_l2_reordered_roots_loader_smoke.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_reordered_roots_loader_smoke.md'),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_reordered_roots_loader_smoke.json', summary)
    write_markdown(args.output_dir / 'rankstage_l2_reordered_roots_loader_smoke.md', summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'row_count': total_rows,
                'weighted_ndcg@20': summary['weighted_source_order_metrics']['ndcg@20'],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
