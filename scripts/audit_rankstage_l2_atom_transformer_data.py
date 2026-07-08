#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import (
    CandidateBank,
    load_candidate_bank,
    summarize_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s24-data-audit-v1'

METRIC_KEYS = (
    'ndcg@10',
    'ndcg@20',
    'mrr@10',
    'mrr@20',
    'hit@10',
    'hit@20',
    'recall@10',
    'recall@20',
    'map@10',
    'map@20',
)
DELTA_DETAIL_KEYS = ('ndcg@20', 'mrr@20', 'hit@20', 'recall@20')
EPSILON = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit RankStage-L2 Qwen4 teacher labels against a frozen M6E atom '
            'retriever before training the S24 atom transformer reranker.'
        ),
    )
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--candidate-label', action='append', default=[])
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42400)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--materialize-doc-embeddings',
        action='store_true',
        help='Keep per-row document tensors materialized. Defaults to indexed docs.',
    )
    return parser.parse_args()


def freeze_module(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def read_jsonl_prefix(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def root_label(root: Path) -> str:
    label = root.name or str(root)
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', label)


def first_positive(values: Sequence[float]) -> int | None:
    for index, value in enumerate(values):
        if float(value) > 0.0:
            return index
    return None


def row_metadata(root: Path, *, max_rows: int) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for row in read_jsonl_prefix(root / 'candidate_rows.jsonl', max_rows):
        row_id = str(row.get('id') or len(metadata))
        labels = [float(value) for value in row.get('labels') or []]
        positive = first_positive(labels)
        candidate_ids = row.get('candidate_doc_ids') or []
        metadata[row_id] = {
            'candidate_depth': len(candidate_ids),
            'dataset': str(row.get('dataset') or 'unknown'),
            'positive_index_original': positive,
            'positive_at_zero': positive == 0,
            'query_id': str(row.get('query_id') or ''),
            'row_category': str(row.get('row_category') or 'unknown'),
            'row_id': row_id,
            'row_weight': float(row.get('row_weight') or 1.0),
            'source_family': str(row.get('source_family') or 'unknown'),
            'split': str(row.get('split') or 'unknown'),
            'surface': str(row.get('surface') or 'unknown'),
            'teacher_pair_count': len(row.get('old_teacher_pairwise_preferences') or []),
        }
    return metadata


def count_values(values: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def mean_bool(values: Sequence[bool]) -> float:
    if not values:
        return 0.0
    return statistics.fmean(1.0 if value else 0.0 for value in values)


def enrich_bank_summary(
    bank: CandidateBank,
    metadata_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    base = summarize_bank(bank)
    rows = [metadata_by_id.get(row_id, {}) for row_id in bank.row_ids]
    candidate_depths = [
        int(row.get('candidate_depth') or bank.labels.shape[1])
        for row in rows
    ]
    teacher_pair_counts = [int(row.get('teacher_pair_count') or 0) for row in rows]
    base.update(
        {
            'candidate_depth_max': max(candidate_depths) if candidate_depths else 0,
            'candidate_depth_min': min(candidate_depths) if candidate_depths else 0,
            'candidate_depth_mean': (
                statistics.fmean(candidate_depths) if candidate_depths else 0.0
            ),
            'dataset_counts': count_values(
                str(row.get('dataset') or 'unknown') for row in rows
            ),
            'surface_counts': count_values(
                str(row.get('surface') or 'unknown') for row in rows
            ),
            'teacher_pair_count_mean': (
                statistics.fmean(teacher_pair_counts) if teacher_pair_counts else 0.0
            ),
            'metadata_rows_loaded': len(metadata_by_id),
            'metadata_rows_matched': sum(1 for row_id in bank.row_ids if row_id in metadata_by_id),
            'positive_at_zero_rate_from_metadata': mean_bool(
                bool(row.get('positive_at_zero')) for row in rows
            ),
        },
    )
    return base


def compute_atom_scores(
    *,
    retriever: nn.Module,
    bank: CandidateBank,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    chunks: list[torch.Tensor] = []
    retriever.eval()
    with torch.no_grad():
        for start in range(0, bank.kept_rows, int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            chunks.append(out.scores.detach().float().cpu())
    return torch.cat(chunks, dim=0)


def ranking_metric_tensors(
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
    total_relevant = binary.sum(dim=-1).clamp_min(1.0)
    output: dict[str, torch.Tensor] = {}
    for k in (10, 20):
        use_k = min(int(k), int(labels.shape[1]))
        window = sorted_binary[:, :use_k]
        hit_mask = window.sum(dim=-1) > 0.0
        first = (window > 0.0).float().argmax(dim=-1).float() + 1.0
        ranks = torch.arange(
            1,
            use_k + 1,
            dtype=torch.float32,
            device=labels.device,
        ).unsqueeze(0)
        precision_at_hit = (window.cumsum(dim=-1) / ranks) * window
        discounts = torch.log2(ranks + 1.0)
        gains = (torch.pow(2.0, sorted_graded[:, :use_k].clamp_min(0.0)) - 1.0) / discounts
        ideal_gains = (
            torch.pow(2.0, ideal_graded[:, :use_k].clamp_min(0.0)) - 1.0
        ) / discounts
        ideal = ideal_gains.sum(dim=-1)
        dcg = gains.sum(dim=-1)
        output[f'hit@{k}'] = hit_mask.float()
        output[f'mrr@{k}'] = torch.where(hit_mask, 1.0 / first, first * 0.0)
        output[f'recall@{k}'] = window.sum(dim=-1) / total_relevant
        output[f'map@{k}'] = precision_at_hit.sum(dim=-1) / total_relevant
        output[f'ndcg@{k}'] = torch.where(ideal > 0.0, dcg / ideal, dcg * 0.0)
    return {key: value.detach().cpu() for key, value in output.items()}


def first_positive_rank_tensor(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    order = scores.float().argsort(dim=-1, descending=True)
    binary = (labels.float() > 0.0).float().gather(1, order)
    hit = binary.sum(dim=-1) > 0.0
    first = (binary > 0.0).float().argmax(dim=-1).to(torch.long) + 1
    return torch.where(hit, first, torch.zeros_like(first))


def metric_mean(metrics: dict[str, torch.Tensor], indices: torch.Tensor) -> dict[str, float]:
    if int(indices.numel()) == 0:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: float(metrics[key][indices].float().mean())
        for key in METRIC_KEYS
    }


def scalar_delta(candidate: torch.Tensor, baseline: torch.Tensor) -> dict[str, Any]:
    delta = candidate.float() - baseline.float()
    n = int(delta.numel())
    if n == 0:
        return {
            'big_loss_count': 0,
            'big_loss_rate': 0.0,
            'big_win_count': 0,
            'big_win_rate': 0.0,
            'loss_count': 0,
            'loss_rate': 0.0,
            'max_delta': 0.0,
            'mean_delta': 0.0,
            'median_delta': 0.0,
            'min_delta': 0.0,
            'tie_count': 0,
            'tie_rate': 0.0,
            'win_count': 0,
            'win_rate': 0.0,
        }
    win = delta > EPSILON
    loss = delta < -EPSILON
    big_win = delta >= 0.01
    big_loss = delta <= -0.01
    return {
        'big_loss_count': int(big_loss.sum()),
        'big_loss_rate': float(big_loss.float().mean()),
        'big_win_count': int(big_win.sum()),
        'big_win_rate': float(big_win.float().mean()),
        'loss_count': int(loss.sum()),
        'loss_rate': float(loss.float().mean()),
        'max_delta': float(delta.max()),
        'mean_delta': float(delta.mean()),
        'median_delta': float(delta.median()),
        'min_delta': float(delta.min()),
        'tie_count': int((~win & ~loss).sum()),
        'tie_rate': float((~win & ~loss).float().mean()),
        'win_count': int(win.sum()),
        'win_rate': float(win.float().mean()),
    }


def detailed_delta_summary(
    *,
    candidate_metrics: dict[str, torch.Tensor],
    baseline_metrics: dict[str, torch.Tensor],
    indices: torch.Tensor,
) -> dict[str, dict[str, Any]]:
    return {
        key: scalar_delta(
            candidate_metrics[key][indices],
            baseline_metrics[key][indices],
        )
        for key in DELTA_DETAIL_KEYS
    }


def mean_deltas_vs_baseline(
    *,
    metrics_by_scorer: dict[str, dict[str, torch.Tensor]],
    baseline: str,
    indices: torch.Tensor,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    baseline_metrics = metrics_by_scorer[baseline]
    for scorer, metrics in metrics_by_scorer.items():
        if scorer == baseline:
            continue
        output[scorer] = {
            key: float(
                (
                    metrics[key][indices].float()
                    - baseline_metrics[key][indices].float()
                ).mean(),
            )
            for key in METRIC_KEYS
        }
    return output


def add_group(groups: dict[str, list[int]], name: str, value: str, index: int) -> None:
    safe = re.sub(r'[^A-Za-z0-9_.:-]+', '_', str(value) or 'unknown')
    groups.setdefault(f'{name}:{safe}', []).append(index)


def group_indices(
    bank: CandidateBank,
    metadata_by_id: dict[str, dict[str, Any]],
) -> dict[str, torch.Tensor]:
    groups: dict[str, list[int]] = {'all': list(range(bank.kept_rows))}
    for index, row_id in enumerate(bank.row_ids):
        meta = metadata_by_id.get(row_id, {})
        split = bank.splits[index]
        family = bank.source_families[index]
        category = bank.row_categories[index]
        dataset = str(meta.get('dataset') or 'unknown')
        surface = str(meta.get('surface') or 'unknown')
        add_group(groups, 'split', split, index)
        add_group(groups, 'family', family, index)
        add_group(groups, 'category', category, index)
        add_group(groups, 'dataset', dataset, index)
        add_group(groups, 'surface', surface, index)
        add_group(groups, 'dataset_category', f'{dataset}:{category}', index)
    return {
        key: torch.tensor(values, dtype=torch.long)
        for key, values in sorted(groups.items())
        if values
    }


def summarize_groups(
    *,
    bank: CandidateBank,
    metadata_by_id: dict[str, dict[str, Any]],
    metrics_by_scorer: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for group, indices in group_indices(bank, metadata_by_id).items():
        metrics = {
            scorer: metric_mean(values, indices)
            for scorer, values in metrics_by_scorer.items()
        }
        output[group] = {
            'rows': int(indices.numel()),
            'metrics': metrics,
            'deltas_vs_m6e_atom': mean_deltas_vs_baseline(
                metrics_by_scorer=metrics_by_scorer,
                baseline='m6e_atom',
                indices=indices,
            ),
            'qwen4_teacher_vs_m6e_atom': detailed_delta_summary(
                candidate_metrics=metrics_by_scorer['qwen4_teacher'],
                baseline_metrics=metrics_by_scorer['m6e_atom'],
                indices=indices,
            ),
            'qwen4_teacher_vs_bm25': detailed_delta_summary(
                candidate_metrics=metrics_by_scorer['qwen4_teacher'],
                baseline_metrics=metrics_by_scorer['bm25'],
                indices=indices,
            ),
        }
    return output


def sample_rows(
    *,
    bank: CandidateBank,
    metadata_by_id: dict[str, dict[str, Any]],
    metrics_by_scorer: dict[str, dict[str, torch.Tensor]],
    scores_by_scorer: dict[str, torch.Tensor],
    limit: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    delta = (
        metrics_by_scorer['qwen4_teacher']['ndcg@20']
        - metrics_by_scorer['m6e_atom']['ndcg@20']
    )
    order_best = torch.argsort(delta, descending=True)[:limit].tolist()
    order_worst = torch.argsort(delta, descending=False)[:limit].tolist()
    ranks_by_scorer = {
        scorer: first_positive_rank_tensor(scores, bank.labels)
        for scorer, scores in scores_by_scorer.items()
    }

    def build(index: int) -> dict[str, Any]:
        row_id = bank.row_ids[index]
        meta = metadata_by_id.get(row_id, {})
        return {
            'dataset': str(meta.get('dataset') or 'unknown'),
            'delta_qwen4_teacher_vs_m6e_atom_ndcg@20': float(delta[index]),
            'first_positive_rank': {
                scorer: int(ranks[index])
                for scorer, ranks in ranks_by_scorer.items()
            },
            'metric_ndcg@20': {
                scorer: float(metrics['ndcg@20'][index])
                for scorer, metrics in metrics_by_scorer.items()
            },
            'positive_index_original': meta.get('positive_index_original'),
            'query_id': bank.query_ids[index],
            'row_category': bank.row_categories[index],
            'row_id': row_id,
            'source_family': bank.source_families[index],
            'split': bank.splits[index],
            'surface': str(meta.get('surface') or 'unknown'),
        }

    return {
        'qwen4_teacher_best_vs_m6e_atom': [build(index) for index in order_best],
        'qwen4_teacher_worst_vs_m6e_atom': [build(index) for index in order_worst],
    }


def audit_bank(
    *,
    root: Path,
    name: str,
    retriever: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    load_started = time.perf_counter()
    bank = load_candidate_bank(
        root,
        name=name,
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_rows),
        seed=int(args.seed),
        materialize_doc_embeddings=bool(args.materialize_doc_embeddings),
    )
    metadata_by_id = row_metadata(root, max_rows=int(args.max_rows))
    atom_scores = compute_atom_scores(
        retriever=retriever,
        bank=bank,
        batch_size=int(args.eval_batch_size),
        device=device,
    )
    original_scores = -torch.arange(
        int(bank.labels.shape[1]),
        dtype=torch.float32,
    ).unsqueeze(0).expand(bank.kept_rows, -1)
    scores_by_scorer = {
        'qwen4_teacher': bank.dense_scores.float(),
        'm6e_atom': atom_scores.float(),
        'bm25': bank.bm25_scores.float(),
        'original': original_scores.float(),
    }
    metrics_by_scorer = {
        scorer: ranking_metric_tensors(
            scores,
            bank.labels.float(),
            bank.graded_labels.float(),
        )
        for scorer, scores in scores_by_scorer.items()
    }
    groups = summarize_groups(
        bank=bank,
        metadata_by_id=metadata_by_id,
        metrics_by_scorer=metrics_by_scorer,
    )
    return {
        'bank_summary': enrich_bank_summary(bank, metadata_by_id),
        'elapsed_seconds': time.perf_counter() - load_started,
        'groups': groups,
        'root': str(root),
        'row_samples': sample_rows(
            bank=bank,
            metadata_by_id=metadata_by_id,
            metrics_by_scorer=metrics_by_scorer,
            scores_by_scorer=scores_by_scorer,
        ),
    }


def config_payload(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            payload[key] = str(value)
        elif isinstance(value, list):
            payload[key] = [str(item) if isinstance(item, Path) else item for item in value]
        else:
            payload[key] = value
    return payload


def resolve_labels(args: argparse.Namespace) -> list[str]:
    if args.candidate_label:
        if len(args.candidate_label) != len(args.candidate_root):
            raise ValueError('--candidate-label count must match --candidate-root count')
        return [str(value) for value in args.candidate_label]
    return [root_label(root) for root in args.candidate_root]


def main() -> int:
    args = parse_args()
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    retriever = load_retriever(args.init_checkpoint, device=device)
    freeze_module(retriever)
    labels = resolve_labels(args)
    ledger: dict[str, Any] = {
        'candidate_k': int(args.candidate_k),
        'config': config_payload(args),
        'device': str(device),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'init_checkpoint': str(args.init_checkpoint),
        'metric_keys': list(METRIC_KEYS),
        'run_name': str(args.run_name),
        'schema_version': 1,
        'scorers': {
            'bm25': 'BM25 candidate-root score.',
            'm6e_atom': 'Frozen M6E step4000 SAE sparse-dot atom score.',
            'original': 'Original candidate order in the candidate root.',
            'qwen4_teacher': 'Qwen4 local20 calibrated teacher score from dense_scores.',
        },
        'banks': {},
    }
    output_path = args.output_dir / 'rankstage_l2_s24_data_ledger.json'
    for root, label in zip(args.candidate_root, labels):
        result = audit_bank(
            root=root,
            name=label,
            retriever=retriever,
            args=args,
            device=device,
        )
        ledger['banks'][label] = result
        ledger['elapsed_seconds'] = time.perf_counter() - started
        write_json(output_path, ledger)
        all_group = result['groups']['all']
        print(
            json.dumps(
                {
                    'event': 'bank_done',
                    'label': label,
                    'rows': result['bank_summary']['kept_rows'],
                    'qwen4_teacher_delta_ndcg20_vs_m6e_atom': all_group[
                        'qwen4_teacher_vs_m6e_atom'
                    ]['ndcg@20']['mean_delta'],
                    'qwen4_teacher_win_rate_ndcg20_vs_m6e_atom': all_group[
                        'qwen4_teacher_vs_m6e_atom'
                    ]['ndcg@20']['win_rate'],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    ledger['elapsed_seconds'] = time.perf_counter() - started
    write_json(output_path, ledger)
    print(
        json.dumps(
            {
                'elapsed_seconds': ledger['elapsed_seconds'],
                'output_path': str(output_path),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
