#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Iterable

import torch

from research_sae_m109_diffsae_aligned_train import load_candidate_bank
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever_with_feature_k,
    call_retriever,
    configure_matmul_precision,
    final_bm25_sae_scores,
    load_latent_idf,
    resolve_device,
    scale_init,
    semantic_scores,
)
from research_sae_q2_eval_checkpoint_groups import (
    checkpoint_args,
    checkpoint_latent_idf_snapshot,
)


def parse_named_path(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise argparse.ArgumentTypeError(f'expected LABEL=PATH, got {value!r}')
    label, path = value.split('=', 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError(f'missing label in {value!r}')
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Per-query candidate-root delta report for QA checkpoints.',
    )
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--baseline', type=parse_named_path, required=True)
    parser.add_argument('--candidate', type=parse_named_path, action='append', default=[])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--matmul-precision', default='high')
    parser.add_argument('--indexed-doc-bank', action='store_true')
    parser.add_argument('--top-k-examples', type=int, default=100)
    return parser.parse_args()


def slug(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value).strip('_') or 'run'


def family_key(query_id: str, source_family: str) -> str:
    if source_family:
        return source_family
    if ':q:' in query_id:
        return query_id.split(':q:', 1)[0]
    parts = query_id.split(':')
    if len(parts) >= 3:
        return ':'.join(parts[:-1])
    return query_id


def first_positive_rank_from_order(
    order: torch.Tensor,
    labels: torch.Tensor,
) -> int | None:
    sorted_relevant = labels.gather(0, order).to(dtype=torch.bool)
    hit_positions = torch.nonzero(sorted_relevant, as_tuple=False)
    if hit_positions.numel() == 0:
        return None
    return int(hit_positions[0].item()) + 1


def row_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    order = scores.float().argsort(dim=-1, descending=True)
    rank = first_positive_rank_from_order(order, labels)
    output: dict[str, Any] = {
        'first_positive_rank': rank,
        'mrr@20': (1.0 / rank) if rank is not None and rank <= 20 else 0.0,
    }
    for k in (1, 5, 10, 20, 50, 100):
        output[f'hit@{k}'] = bool(rank is not None and rank <= k)
    return output


def load_retriever_for_checkpoint(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[Any, argparse.Namespace, torch.Tensor | None, torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = dict(payload.get('config') or {})
    ckpt_args = checkpoint_args(
        config,
        latent_weight=None,
        sparse_dot_weight=None,
    )
    retriever = build_retriever_with_feature_k(
        args=ckpt_args,
        device=device,
        q_k=int(ckpt_args.query_feature_k),
        d_k=int(ckpt_args.doc_feature_k),
        checkpoint=checkpoint,
    )
    latent_idf_snapshot = checkpoint_latent_idf_snapshot(payload, None)
    latent_idf = load_latent_idf(
        latent_idf_snapshot,
        n_features=int(ckpt_args.n_features),
        device=device,
    )
    sae_scale = scale_init(float(config.get('score_fusion_sae_weight', 1.0))).to(device)
    bm25_scale = scale_init(float(config.get('score_fusion_bm25_weight', 1.0e-6))).to(device)
    return retriever, ckpt_args, latent_idf, sae_scale, bm25_scale, config


def evaluate_checkpoint(
    *,
    label: str,
    checkpoint: Path,
    bank: Any,
    device: torch.device,
    batch_size: int,
) -> dict[str, dict[str, Any]]:
    retriever, ckpt_args, latent_idf, sae_scale, bm25_scale, config = (
        load_retriever_for_checkpoint(checkpoint, device=device)
    )
    retriever.eval()
    output: dict[str, dict[str, Any]] = {}
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, int(rows.numel()), batch_size):
            batch_rows = rows[start: start + batch_size]
            out = call_retriever(
                retriever,
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
                query_active_k_override=int(ckpt_args.query_feature_k),
                doc_active_k_override=int(ckpt_args.doc_feature_k),
            )
            bm25 = bank.bm25_scores[batch_rows].to(device)
            sae = semantic_scores(out, args=ckpt_args, latent_idf=latent_idf)
            fused = final_bm25_sae_scores(
                sae,
                bm25,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=bool(config.get('fusion_normalize_sae', False)),
                bm25_mode=str(config.get('fusion_bm25_mode', 'additive')),
            )
            for offset, row_index_tensor in enumerate(batch_rows):
                row_index = int(row_index_tensor.item())
                query_id = str(bank.query_ids[row_index])
                row_id = str(bank.row_ids[row_index])
                row_key = row_id or f'{row_index}:{query_id}'
                labels = bank.labels[row_index]
                family = family_key(query_id, str(bank.source_families[row_index]))
                category = str(bank.row_categories[row_index])
                output[row_key] = {
                    'category': category,
                    'family': family,
                    'query_id': query_id,
                    'relevant_count': int(labels.sum().item()),
                    'row_id': row_id,
                    'row_index': row_index,
                    'row_key': row_key,
                    'run_label': label,
                    'sae_model': row_metrics(sae[offset].detach().cpu(), labels),
                    'bm25_sae_model': row_metrics(fused[offset].detach().cpu(), labels),
                    'bm25': row_metrics(bank.bm25_scores[row_index], labels),
                }
    return output


def bool_delta(candidate: bool, baseline: bool) -> int:
    return int(candidate) - int(baseline)


def rank_worse_amount(candidate_rank: int | None, baseline_rank: int | None) -> int:
    if baseline_rank is None and candidate_rank is None:
        return 0
    if baseline_rank is None:
        return 0
    if candidate_rank is None:
        return 10_000 - baseline_rank
    return candidate_rank - baseline_rank


def rank_better_amount(candidate_rank: int | None, baseline_rank: int | None) -> int:
    return -rank_worse_amount(candidate_rank, baseline_rank)


def metric_delta_row(
    *,
    baseline_label: str,
    candidate_label: str,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    scorer: str,
) -> dict[str, Any]:
    base_metrics = baseline[scorer]
    cand_metrics = candidate[scorer]
    row: dict[str, Any] = {
        'baseline_label': baseline_label,
        'candidate_label': candidate_label,
        'category': baseline['category'],
        'family': baseline['family'],
        'query_id': baseline['query_id'],
        'relevant_count': baseline['relevant_count'],
        'row_id': baseline['row_id'],
        'row_index': baseline['row_index'],
        'row_key': baseline['row_key'],
        'scorer': scorer,
        'baseline_rank': base_metrics['first_positive_rank'],
        'candidate_rank': cand_metrics['first_positive_rank'],
        'rank_delta_new_minus_baseline': rank_worse_amount(
            cand_metrics['first_positive_rank'],
            base_metrics['first_positive_rank'],
        ),
        'rank_delta_positive_is_better': rank_better_amount(
            cand_metrics['first_positive_rank'],
            base_metrics['first_positive_rank'],
        ),
        'mrr20_delta': float(cand_metrics['mrr@20']) - float(base_metrics['mrr@20']),
    }
    for k in (1, 5, 10, 20, 50, 100):
        base_hit = bool(base_metrics[f'hit@{k}'])
        cand_hit = bool(cand_metrics[f'hit@{k}'])
        row[f'baseline_hit@{k}'] = base_hit
        row[f'candidate_hit@{k}'] = cand_hit
        row[f'hit@{k}_delta'] = bool_delta(cand_hit, base_hit)
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        'rows': len(rows),
        'unique_queries': len({str(row['query_id']) for row in rows}),
    }
    for k in (1, 5, 10, 20, 50, 100):
        key = f'hit@{k}_delta'
        counts = Counter(int(row[key]) for row in rows)
        out[f'hit@{k}_gain'] = int(counts[1])
        out[f'hit@{k}_loss'] = int(counts[-1])
        out[f'hit@{k}_tie'] = int(counts[0])
        out[f'hit@{k}_net'] = int(counts[1] - counts[-1])
    out['mrr20_delta_mean'] = (
        sum(float(row['mrr20_delta']) for row in rows) / len(rows)
        if rows else 0.0
    )
    out['rank_delta_new_minus_baseline_mean'] = (
        sum(float(row['rank_delta_new_minus_baseline']) for row in rows) / len(rows)
        if rows else 0.0
    )
    return out


def write_tsv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in rows:
            handle.write('\t'.join(str(row.get(column, '')) for column in columns) + '\n')


def main() -> int:
    args = parse_args()
    if not args.candidate:
        raise SystemExit('at least one --candidate LABEL=PATH is required')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))
    configure_matmul_precision(str(args.matmul_precision), device)
    bank = load_candidate_bank(
        args.candidate_root,
        name='candidate_delta',
        candidate_k=int(args.candidate_k),
        max_rows=0,
        seed=0,
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    baseline_label, baseline_path = args.baseline
    runs = {
        baseline_label: evaluate_checkpoint(
            label=baseline_label,
            checkpoint=baseline_path,
            bank=bank,
            device=device,
            batch_size=int(args.eval_batch_size),
        ),
    }
    for label, path in args.candidate:
        runs[label] = evaluate_checkpoint(
            label=label,
            checkpoint=path,
            bank=bank,
            device=device,
            batch_size=int(args.eval_batch_size),
        )

    summary: dict[str, Any] = {
        'baseline': {'label': baseline_label, 'path': str(baseline_path)},
        'candidate_root': str(args.candidate_root),
        'candidate_rows': int(bank.kept_rows),
        'candidates': [
            {'label': label, 'path': str(path)}
            for label, path in args.candidate
        ],
        'scorers': {},
    }
    all_columns = [
        'candidate_label',
        'scorer',
        'row_key',
        'row_index',
        'row_id',
        'query_id',
        'family',
        'category',
        'relevant_count',
        'baseline_rank',
        'candidate_rank',
        'rank_delta_new_minus_baseline',
        'rank_delta_positive_is_better',
        'baseline_hit@100',
        'candidate_hit@100',
        'hit@100_delta',
        'baseline_hit@50',
        'candidate_hit@50',
        'hit@50_delta',
        'baseline_hit@20',
        'candidate_hit@20',
        'hit@20_delta',
        'baseline_hit@1',
        'candidate_hit@1',
        'hit@1_delta',
        'mrr20_delta',
    ]
    family_columns = [
        'candidate_label',
        'scorer',
        'family',
        'rows',
        'unique_queries',
        'hit@100_gain',
        'hit@100_loss',
        'hit@100_net',
        'hit@50_gain',
        'hit@50_loss',
        'hit@50_net',
        'hit@20_gain',
        'hit@20_loss',
        'hit@20_net',
        'hit@1_gain',
        'hit@1_loss',
        'hit@1_net',
        'mrr20_delta_mean',
        'rank_delta_new_minus_baseline_mean',
    ]
    for scorer in ('sae_model', 'bm25_sae_model'):
        scorer_summary: dict[str, Any] = {}
        for label, _path in args.candidate:
            baseline_rows = runs[baseline_label]
            candidate_rows = runs[label]
            common = sorted(set(baseline_rows) & set(candidate_rows))
            delta_rows = [
                metric_delta_row(
                    baseline_label=baseline_label,
                    candidate_label=label,
                    baseline=baseline_rows[query_id],
                    candidate=candidate_rows[query_id],
                    scorer=scorer,
                )
                for query_id in common
            ]
            families: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in delta_rows:
                families[str(row['family'])].append(row)
            family_rows = [
                {
                    'candidate_label': label,
                    'family': family,
                    'scorer': scorer,
                    **summarize_rows(rows),
                }
                for family, rows in sorted(families.items())
            ]
            overall = summarize_rows(delta_rows)
            worst_hit100 = sorted(
                delta_rows,
                key=lambda row: (
                    int(row['hit@100_delta']),
                    -int(row['rank_delta_new_minus_baseline']),
                    float(row['mrr20_delta']),
                ),
            )[: int(args.top_k_examples)]
            best_hit100 = sorted(
                delta_rows,
                key=lambda row: (
                    int(row['hit@100_delta']),
                    -int(row['rank_delta_positive_is_better']),
                    float(row['mrr20_delta']),
                ),
                reverse=True,
            )[: int(args.top_k_examples)]
            label_slug = slug(label)
            scorer_slug = slug(scorer)
            write_tsv(
                args.output_dir / f'per_query_delta__{label_slug}__{scorer_slug}.tsv',
                delta_rows,
                all_columns,
            )
            write_tsv(
                args.output_dir / f'family_delta__{label_slug}__{scorer_slug}.tsv',
                family_rows,
                family_columns,
            )
            write_tsv(
                args.output_dir / f'top_hit100_losses__{label_slug}__{scorer_slug}.tsv',
                worst_hit100,
                all_columns,
            )
            write_tsv(
                args.output_dir / f'top_hit100_gains__{label_slug}__{scorer_slug}.tsv',
                best_hit100,
                all_columns,
            )
            scorer_summary[label] = {
                'common_rows': len(common),
                'family_delta_path': str(
                    args.output_dir / f'family_delta__{label_slug}__{scorer_slug}.tsv',
                ),
                'overall': overall,
                'per_query_delta_path': str(
                    args.output_dir / f'per_query_delta__{label_slug}__{scorer_slug}.tsv',
                ),
                'top_hit100_gains_path': str(
                    args.output_dir / f'top_hit100_gains__{label_slug}__{scorer_slug}.tsv',
                ),
                'top_hit100_losses_path': str(
                    args.output_dir / f'top_hit100_losses__{label_slug}__{scorer_slug}.tsv',
                ),
            }
        summary['scorers'][scorer] = scorer_summary
    (args.output_dir / 'candidate_delta_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'summary': str(args.output_dir / 'candidate_delta_summary.json'),
        'candidate_rows': int(bank.kept_rows),
        'candidate_labels': [label for label, _path in args.candidate],
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
