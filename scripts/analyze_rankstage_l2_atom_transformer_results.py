#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from rankstage_l_common import dataset_from_id
from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    load_candidate_bank,
    summarize_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import (
    AtomSlateTransformer,
    evaluate_baselines,
    rank_metrics_with_ndcg,
    score_batch,
)


METRIC_KEYS = ('ndcg@20', 'mrr@20', 'hit@1', 'hit@20', 'recall@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze a RankStage-L2 atom transformer reranker by dataset/category.',
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--candidate-label', action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--min-group-rows', type=int, default=20)
    parser.add_argument('--max-row-examples', type=int, default=25)
    parser.add_argument('--seed', type=int, default=42590)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--indexed-doc-bank', action='store_true')
    return parser.parse_args()


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def row_metadata(root: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(read_jsonl(root / 'candidate_rows.jsonl')):
        row_id = str(row.get('id') or index)
        query_id = str(row.get('query_id') or '')
        output[row_id] = {
            'dataset': str(row.get('dataset') or dataset_from_id(query_id)),
            'query_id': query_id,
            'row_category': str(row.get('row_category') or 'unknown'),
            'source_family': str(row.get('source_family') or 'unknown'),
            'split': str(row.get('split') or 'unknown'),
            'surface': str(row.get('surface') or 'unknown'),
        }
    return output


def load_head(checkpoint: Path, device: torch.device) -> AtomSlateTransformer:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    head = AtomSlateTransformer(
        n_features=int(config['n_features']),
        atom_dim=int(config.get('atom_dim', 64)),
        pool_topk=int(config.get('pool_topk', 96)),
        d_model=int(config.get('d_model', 128)),
        layers=int(config.get('transformer_layers', 2)),
        heads=int(config.get('transformer_heads', 4)),
        ffn_dim=int(config.get('transformer_ffn', 256)),
        dropout=float(config.get('dropout', 0.1)),
        base_bm25_weight=float(config.get('base_bm25_weight', 0.45)),
        delta_activation=str(config.get('delta_activation', 'linear')),
        delta_scale=float(config.get('delta_scale', 1.0)),
    )
    head.load_state_dict(payload['head_state'])
    head.to(device)
    head.eval()
    return head


def metric_tensors(
    scores: torch.Tensor,
    labels: torch.Tensor,
    graded_labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    order = scores.float().argsort(dim=-1, descending=True)
    binary = (labels.float() > 0.0).float()
    graded = graded_labels.float()
    sorted_binary = binary.gather(1, order)
    sorted_graded = graded.gather(1, order)
    ideal_graded = graded.sort(dim=-1, descending=True).values
    output: dict[str, torch.Tensor] = {}

    output['hit@1'] = (sorted_binary[:, :1].sum(dim=-1) > 0.0).float()
    for k in (20,):
        use_k = min(int(k), int(labels.shape[1]))
        window = sorted_binary[:, :use_k]
        hit = window.sum(dim=-1) > 0.0
        first = (window > 0.0).float().argmax(dim=-1).float() + 1.0
        ranks = torch.arange(1, use_k + 1, dtype=torch.float32).unsqueeze(0)
        discounts = torch.log2(ranks + 1.0)
        gains = (torch.pow(2.0, sorted_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        ideal_gains = (
            torch.pow(2.0, ideal_graded[:, :use_k].clamp_min(0.0)) - 1.0
        ) / discounts
        ideal = ideal_gains.sum(dim=-1)
        dcg = gains.sum(dim=-1)
        output[f'hit@{k}'] = hit.float()
        output[f'mrr@{k}'] = torch.where(hit, 1.0 / first, first * 0.0)
        output[f'recall@{k}'] = window.sum(dim=-1) / binary.sum(dim=-1).clamp_min(1.0)
        output[f'ndcg@{k}'] = torch.where(ideal > 0.0, dcg / ideal, dcg * 0.0)
    return {key: value.detach().cpu() for key, value in output.items()}


def first_positive_rank(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    order = scores.float().argsort(dim=-1, descending=True)
    binary = (labels.float() > 0.0).float().gather(1, order)
    hit = binary.sum(dim=-1) > 0.0
    first = (binary > 0.0).float().argmax(dim=-1).long() + 1
    return torch.where(hit, first, torch.zeros_like(first)).detach().cpu()


def score_bank(
    *,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    final_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(rows.numel()), int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            payload = score_batch(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=batch_rows,
                device=device,
            )
            final_chunks.append(payload['final_scores'].detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            atom_chunks.append(payload['atom_scores'].detach().cpu())
    original = -torch.arange(
        int(bank.labels.shape[1]),
        dtype=torch.float32,
    ).unsqueeze(0).expand(bank.kept_rows, -1)
    return {
        'head_model': torch.cat(final_chunks, dim=0),
        'base_score': torch.cat(base_chunks, dim=0),
        'm6e_atom': torch.cat(atom_chunks, dim=0),
        'qwen4_teacher': bank.dense_scores.float(),
        'bm25': bank.bm25_scores.float(),
        'original': original,
    }


def add_group(groups: dict[str, list[int]], key: str, value: str, index: int) -> None:
    safe = str(value or 'unknown').replace(' ', '_')
    groups[f'{key}:{safe}'].append(index)


def build_groups(bank: CandidateBank, metadata: dict[str, dict[str, Any]]) -> dict[str, torch.Tensor]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row_id in enumerate(bank.row_ids):
        meta = metadata.get(row_id, {})
        dataset = str(meta.get('dataset') or dataset_from_id(bank.query_ids[index]))
        category = str(meta.get('row_category') or bank.row_categories[index])
        surface = str(meta.get('surface') or 'unknown')
        family = str(meta.get('source_family') or bank.source_families[index])
        split = str(meta.get('split') or bank.splits[index])
        groups['all'].append(index)
        add_group(groups, 'dataset', dataset, index)
        add_group(groups, 'category', category, index)
        add_group(groups, 'dataset_category', f'{dataset}:{category}', index)
        add_group(groups, 'surface', surface, index)
        add_group(groups, 'family', family, index)
        add_group(groups, 'split', split, index)
    return {key: torch.tensor(value, dtype=torch.long) for key, value in sorted(groups.items())}


def mean_metric(values: torch.Tensor, indices: torch.Tensor) -> float:
    if int(indices.numel()) == 0:
        return 0.0
    return float(values[indices].float().mean())


def delta_summary(candidate: torch.Tensor, baseline: torch.Tensor, indices: torch.Tensor) -> dict[str, Any]:
    delta = candidate[indices].float() - baseline[indices].float()
    if int(delta.numel()) == 0:
        return {
            'mean': 0.0,
            'median': 0.0,
            'win_rate': 0.0,
            'loss_rate': 0.0,
            'big_win_rate': 0.0,
            'big_loss_rate': 0.0,
        }
    return {
        'mean': float(delta.mean()),
        'median': float(delta.median()),
        'win_rate': float((delta > 1.0e-12).float().mean()),
        'loss_rate': float((delta < -1.0e-12).float().mean()),
        'big_win_rate': float((delta >= 0.01).float().mean()),
        'big_loss_rate': float((delta <= -0.01).float().mean()),
    }


def summarize_group(
    *,
    metrics: dict[str, dict[str, torch.Tensor]],
    indices: torch.Tensor,
) -> dict[str, Any]:
    output: dict[str, Any] = {'rows': int(indices.numel()), 'scorers': {}}
    for scorer, scorer_metrics in metrics.items():
        output['scorers'][scorer] = {
            key: mean_metric(scorer_metrics[key], indices)
            for key in METRIC_KEYS
        }
    for metric in ('ndcg@20', 'mrr@20'):
        output[f'head_vs_m6e_{metric}'] = delta_summary(
            metrics['head_model'][metric],
            metrics['m6e_atom'][metric],
            indices,
        )
        output[f'head_vs_base_{metric}'] = delta_summary(
            metrics['head_model'][metric],
            metrics['base_score'][metric],
            indices,
        )
        output[f'qwen_vs_m6e_{metric}'] = delta_summary(
            metrics['qwen4_teacher'][metric],
            metrics['m6e_atom'][metric],
            indices,
        )
        qwen_delta = output[f'qwen_vs_m6e_{metric}']['mean']
        head_delta = output[f'head_vs_m6e_{metric}']['mean']
        output[f'capture_rate_{metric}'] = (
            head_delta / qwen_delta if abs(float(qwen_delta)) > 1.0e-12 else 0.0
        )
    return output


def row_examples(
    *,
    bank: CandidateBank,
    metadata: dict[str, dict[str, Any]],
    metrics: dict[str, dict[str, torch.Tensor]],
    scores: dict[str, torch.Tensor],
    limit: int,
) -> dict[str, list[dict[str, Any]]]:
    qwen_delta = metrics['qwen4_teacher']['ndcg@20'] - metrics['m6e_atom']['ndcg@20']
    head_delta = metrics['head_model']['ndcg@20'] - metrics['m6e_atom']['ndcg@20']
    ranks = {
        name: first_positive_rank(value, bank.labels)
        for name, value in scores.items()
    }

    def build(index: int) -> dict[str, Any]:
        meta = metadata.get(bank.row_ids[index], {})
        return {
            'query_id': bank.query_ids[index],
            'row_id': bank.row_ids[index],
            'dataset': str(meta.get('dataset') or dataset_from_id(bank.query_ids[index])),
            'category': str(meta.get('row_category') or bank.row_categories[index]),
            'surface': str(meta.get('surface') or 'unknown'),
            'source_family': str(meta.get('source_family') or bank.source_families[index]),
            'head_delta_ndcg20_vs_m6e': float(head_delta[index]),
            'qwen_delta_ndcg20_vs_m6e': float(qwen_delta[index]),
            'ndcg20': {
                scorer: float(values['ndcg@20'][index])
                for scorer, values in metrics.items()
            },
            'first_positive_rank': {
                scorer: int(value[index])
                for scorer, value in ranks.items()
            },
        }

    missed_mask = (qwen_delta > 0.05) & (head_delta < -0.01)
    missed_indices = torch.nonzero(missed_mask, as_tuple=False).flatten()
    missed_order = missed_indices[
        torch.argsort((qwen_delta - head_delta)[missed_indices], descending=True)
    ][:limit]

    helped_mask = head_delta > 0.05
    helped_indices = torch.nonzero(helped_mask, as_tuple=False).flatten()
    helped_order = helped_indices[torch.argsort(head_delta[helped_indices], descending=True)][:limit]

    hurt_mask = head_delta < -0.05
    hurt_indices = torch.nonzero(hurt_mask, as_tuple=False).flatten()
    hurt_order = hurt_indices[torch.argsort(head_delta[hurt_indices])][:limit]

    return {
        'teacher_helped_but_head_hurt': [build(int(index)) for index in missed_order.tolist()],
        'head_big_wins_vs_m6e': [build(int(index)) for index in helped_order.tolist()],
        'head_big_losses_vs_m6e': [build(int(index)) for index in hurt_order.tolist()],
    }


def analyze_bank(
    *,
    root: Path,
    label: str,
    head: AtomSlateTransformer,
    retriever: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    bank = load_candidate_bank(
        root,
        name=label,
        candidate_k=int(args.candidate_k),
        max_rows=0,
        seed=int(args.seed),
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    metadata = row_metadata(root)
    scores = score_bank(
        head=head,
        retriever=retriever,
        bank=bank,
        batch_size=int(args.eval_batch_size),
        device=device,
    )
    metrics = {
        scorer: metric_tensors(score, bank.labels, bank.graded_labels)
        for scorer, score in scores.items()
    }
    groups = {
        name: summarize_group(metrics=metrics, indices=indices)
        for name, indices in build_groups(bank, metadata).items()
    }
    filtered_groups = {
        name: payload
        for name, payload in groups.items()
        if name == 'all' or int(payload['rows']) >= int(args.min_group_rows)
    }
    all_indices = torch.arange(bank.kept_rows, dtype=torch.long)
    return {
        'bank_summary': summarize_bank(bank),
        'elapsed_seconds': time.perf_counter() - started,
        'groups': filtered_groups,
        'root': str(root),
        'row_examples': row_examples(
            bank=bank,
            metadata=metadata,
            metrics=metrics,
            scores=scores,
            limit=int(args.max_row_examples),
        ),
        'sanity_all_metrics': {
            scorer: rank_metrics_with_ndcg(score, bank.labels, bank.graded_labels)
            for scorer, score in scores.items()
        },
        'scorer_baselines_all': evaluate_baselines(bank, all_indices),
    }


def config_payload(args: argparse.Namespace) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        elif isinstance(value, list):
            output[key] = [str(item) if isinstance(item, Path) else item for item in value]
        else:
            output[key] = value
    return output


def resolve_labels(args: argparse.Namespace) -> list[str]:
    if args.candidate_label:
        if len(args.candidate_label) != len(args.candidate_root):
            raise ValueError('--candidate-label count must match --candidate-root count')
        return [str(value) for value in args.candidate_label]
    return [root.name for root in args.candidate_root]


def concise_print(label: str, result: dict[str, Any], *, min_rows: int) -> None:
    groups = result['groups']
    rows: list[tuple[float, int, str, dict[str, Any]]] = []
    for name, payload in groups.items():
        if name == 'all' or int(payload['rows']) < min_rows:
            continue
        delta = float(payload['head_vs_m6e_ndcg@20']['mean'])
        rows.append((delta, int(payload['rows']), name, payload))
    print(f'BANK {label} all {json.dumps(groups["all"], sort_keys=True)}', flush=True)
    print(f'BANK {label} most_negative_groups', flush=True)
    for delta, count, name, payload in sorted(rows, key=lambda item: item[0])[:20]:
        print(json.dumps({
            'group': name,
            'rows': count,
            'head_delta': delta,
            'qwen_delta': payload['qwen_vs_m6e_ndcg@20']['mean'],
            'capture_rate': payload['capture_rate_ndcg@20'],
            'head': payload['scorers']['head_model']['ndcg@20'],
            'm6e': payload['scorers']['m6e_atom']['ndcg@20'],
            'qwen': payload['scorers']['qwen4_teacher']['ndcg@20'],
            'base': payload['scorers']['base_score']['ndcg@20'],
            'original': payload['scorers']['original']['ndcg@20'],
        }, sort_keys=True), flush=True)
    print(f'BANK {label} most_positive_groups', flush=True)
    for delta, count, name, payload in sorted(rows, key=lambda item: item[0], reverse=True)[:20]:
        print(json.dumps({
            'group': name,
            'rows': count,
            'head_delta': delta,
            'qwen_delta': payload['qwen_vs_m6e_ndcg@20']['mean'],
            'capture_rate': payload['capture_rate_ndcg@20'],
            'head': payload['scorers']['head_model']['ndcg@20'],
            'm6e': payload['scorers']['m6e_atom']['ndcg@20'],
            'qwen': payload['scorers']['qwen4_teacher']['ndcg@20'],
            'base': payload['scorers']['base_score']['ndcg@20'],
            'original': payload['scorers']['original']['ndcg@20'],
        }, sort_keys=True), flush=True)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    retriever = load_retriever(args.init_checkpoint, device=device)
    freeze_module(retriever)
    head = load_head(args.checkpoint, device=device)
    labels = resolve_labels(args)
    started = time.perf_counter()
    analysis: dict[str, Any] = {
        'checkpoint': str(args.checkpoint),
        'config': config_payload(args),
        'generated_at_elapsed_seconds': 0.0,
        'init_checkpoint': str(args.init_checkpoint),
        'run_name': str(args.run_name),
        'schema_version': 1,
        'banks': {},
    }
    for root, label in zip(args.candidate_root, labels):
        result = analyze_bank(
            root=root,
            label=label,
            head=head,
            retriever=retriever,
            args=args,
            device=device,
        )
        analysis['banks'][label] = result
        analysis['generated_at_elapsed_seconds'] = time.perf_counter() - started
        write_json(args.output_dir / 'rankstage_l2_atom_transformer_analysis.json', analysis)
        concise_print(label, result, min_rows=int(args.min_group_rows))
    analysis['generated_at_elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'rankstage_l2_atom_transformer_analysis.json', analysis)
    print(json.dumps({
        'output_path': str(args.output_dir / 'rankstage_l2_atom_transformer_analysis.json'),
        'elapsed_seconds': analysis['generated_at_elapsed_seconds'],
    }, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
