#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from eval_rankstage_l2_atom_transformer_reranker import (
    load_head,
    score_bank,
)
from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import freeze_module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export per-query OOD failures for an atom transformer reranker.',
    )
    parser.add_argument('--head-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--top-n', type=int, default=100)
    parser.add_argument(
        '--scalar-ablation',
        default='auto',
        help=(
            'Comma-separated scalar feature names or groups to zero at scoring '
            'time, or auto to use the checkpoint config. Built-in groups: '
            'none, rank, bm25, all.'
        ),
    )
    parser.add_argument(
        '--delta-scale-override',
        type=float,
        default=None,
        help='Override checkpoint delta_scale at scoring time for conservative residual sweeps.',
    )
    parser.add_argument('--seed', type=int, default=42730)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    return len(rows)


def mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def summarize_groups(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get(key) or 'unknown'), []).append(row)
    output: list[dict[str, Any]] = []
    for value, group_rows in buckets.items():
        deltas = [float(row['delta_ndcg@20']) for row in group_rows]
        output.append(
            {
                key: value,
                'bad_rows': sum(1 for delta in deltas if delta < 0.0),
                'mean_delta_ndcg@20': mean(deltas),
                'mean_delta_mrr@20': mean(
                    [float(row['delta_mrr@20']) for row in group_rows],
                ),
                'rows': len(group_rows),
            },
        )
    output.sort(key=lambda row: (float(row['mean_delta_ndcg@20']), -int(row['rows'])))
    return output


def resolve_scalar_ablation(requested: str | None, payload: dict[str, Any]) -> str:
    if requested is None or str(requested).strip() == 'auto':
        config = dict(payload.get('config') or {})
        return str(config.get('scalar_ablation') or 'none')
    return str(requested)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    head_label, head, init_checkpoint, payload = load_head(
        args.head_checkpoint,
        device,
        delta_scale_override=args.delta_scale_override,
    )
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint
    scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)

    all_rows: list[dict[str, Any]] = []
    for root_index, root in enumerate(args.candidate_root):
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        model_scores = score_bank(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
        )
        rows_by_label = {
            'original': metric_rows_for_scores(
                bank=bank,
                label='original',
                scores=None,
                depth=int(args.candidate_k),
            ),
            'head_model': metric_rows_for_scores(
                bank=bank,
                label='head_model',
                scores=model_scores['head_model'],
                depth=int(args.candidate_k),
            ),
            'base_score': metric_rows_for_scores(
                bank=bank,
                label='base_score',
                scores=model_scores['base_score'],
                depth=int(args.candidate_k),
            ),
            'm6e_atom': metric_rows_for_scores(
                bank=bank,
                label='m6e_atom',
                scores=model_scores['m6e_atom'],
                depth=int(args.candidate_k),
            ),
            'bm25': metric_rows_for_scores(
                bank=bank,
                label='bm25',
                scores=bank.bm25_scores,
                depth=int(args.candidate_k),
            ),
            'qwen4_teacher': metric_rows_for_scores(
                bank=bank,
                label='qwen4_teacher',
                scores=bank.dense_scores,
                depth=int(args.candidate_k),
            ),
        }
        for index in range(bank.kept_rows):
            head_row = rows_by_label['head_model'][index]
            base_row = rows_by_label['m6e_atom'][index]
            teacher_row = rows_by_label['qwen4_teacher'][index]
            row: dict[str, Any] = {
                'bank': bank.name,
                'candidate_depth': head_row['candidate_depth'],
                'query_id': head_row['query_id'],
                'row_category': head_row['row_category'],
                'row_id': head_row['row_id'],
                'source_family': head_row['source_family'],
                'split': head_row['split'],
            }
            for metric in METRIC_KEYS:
                row[f'head_{metric}'] = float(head_row.get(metric) or 0.0)
                row[f'm6e_{metric}'] = float(base_row.get(metric) or 0.0)
                row[f'teacher_{metric}'] = float(teacher_row.get(metric) or 0.0)
                row[f'delta_{metric}'] = row[f'head_{metric}'] - row[f'm6e_{metric}']
            row['head_first_positive_rank'] = head_row.get('first_positive_rank')
            row['m6e_first_positive_rank'] = base_row.get('first_positive_rank')
            row['teacher_first_positive_rank'] = teacher_row.get('first_positive_rank')
            all_rows.append(row)

    all_rows.sort(key=lambda row: (str(row['bank']), float(row['delta_ndcg@20'])))
    failure_rows = [row for row in all_rows if float(row['delta_ndcg@20']) < 0.0]
    top_failures = sorted(
        failure_rows,
        key=lambda row: (float(row['delta_ndcg@20']), float(row['delta_mrr@20'])),
    )[: int(args.top_n)]

    per_query_path = args.output_dir / 'rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl'
    failures_path = args.output_dir / 'rankstage_l2_atom_transformer_ood_top_failures.jsonl'
    write_jsonl(per_query_path, all_rows)
    write_jsonl(failures_path, top_failures)

    summary = {
        'candidate_roots': [str(root) for root in args.candidate_root],
        'elapsed_seconds': time.perf_counter() - started,
        'failure_rows': len(failure_rows),
        'failure_rows_path': str(failures_path),
        'head_checkpoint': str(args.head_checkpoint),
        'head_label': head_label,
        'head_payload_architecture': payload.get('architecture'),
        'init_checkpoint': str(init_checkpoint),
        'per_query_rows': len(all_rows),
        'per_query_rows_path': str(per_query_path),
        'run_name': str(args.run_name),
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'delta_scale_override': args.delta_scale_override,
        'effective_delta_scale': float(head.delta_scale),
        'source_family_summary': summarize_groups(all_rows, 'source_family'),
        'row_category_summary': summarize_groups(all_rows, 'row_category'),
        'top_n': int(args.top_n),
    }
    write_json(args.output_dir / 'rankstage_l2_atom_transformer_ood_failure_summary.json', summary)
    print(
        json.dumps(
            {
                'failure_rows': len(failure_rows),
                'output_dir': str(args.output_dir),
                'per_query_rows': len(all_rows),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
