#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import torch

from diffsae.losses import multi_positive_cross_entropy_loss, topk_recall_loss
from research_sae_m109_diffsae_aligned_train import (
    P1_GAP_CATEGORIES,
    first_positive,
    load_embedding_map,
    rank_metrics,
)
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever,
    final_bm25_sae_scores,
)


@dataclass
class MiniBank:
    name: str
    query_embeddings: torch.Tensor
    doc_embeddings: torch.Tensor
    labels: torch.Tensor
    dense_scores: torch.Tensor
    bm25_scores: torch.Tensor
    positive_index: torch.Tensor
    row_categories: list[str]
    row_ids: list[str]
    query_ids: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Diagnose P1 query/doc asymmetry checkpoint movement.',
    )
    parser.add_argument('--eval-root', type=Path, required=True)
    parser.add_argument('--train-root', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--checkpoint',
        action='append',
        required=True,
        help='Checkpoint spec label=/path/to/checkpoint.pt. Repeatable.',
    )
    parser.add_argument('--base-label', default=None)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--eval-group', default='p1_gap')
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--max-grad-rows', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def parse_checkpoint_specs(raw_specs: Iterable[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for raw in raw_specs:
        if '=' not in raw:
            raise ValueError(f'checkpoint spec must be label=path: {raw!r}')
        label, path = raw.split('=', 1)
        label = label.strip()
        if not label:
            raise ValueError(f'empty checkpoint label: {raw!r}')
        specs.append((label, Path(path).expanduser()))
    labels = [label for label, _ in specs]
    if len(labels) != len(set(labels)):
        raise ValueError(f'duplicate checkpoint labels: {labels}')
    return specs


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def row_matches_group(row: dict[str, Any], group: str) -> bool:
    if group == 'all':
        return True
    if group == 'p1_gap':
        return str(row.get('row_category') or 'unknown') in P1_GAP_CATEGORIES
    if group.startswith('category:'):
        return str(row.get('row_category') or 'unknown') == group.split(':', 1)[1]
    if group.startswith('split:'):
        return str(row.get('split') or 'unknown') == group.split(':', 1)[1]
    if group.startswith('family:'):
        return str(row.get('source_family') or 'unknown') == group.split(':', 1)[1]
    raise ValueError(f'unsupported group selector: {group}')


def load_filtered_bank(
    root: Path,
    *,
    name: str,
    group: str,
    candidate_k: int,
    max_rows: int,
) -> MiniBank:
    raw_rows = [
        row for row in read_jsonl(root / 'candidate_rows.jsonl')
        if row_matches_group(row, group)
    ]
    if max_rows > 0:
        raw_rows = raw_rows[:max_rows]
    if not raw_rows:
        raise ValueError(f'no rows matched {group!r} under {root}')

    query_ids = {str(row['query_id']) for row in raw_rows}
    doc_ids = {
        str(doc_id)
        for row in raw_rows
        for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    labels: list[list[float]] = []
    dense_scores: list[list[float]] = []
    bm25_scores: list[list[float]] = []
    positive_indices: list[int] = []
    row_categories: list[str] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    dropped: dict[str, int] = {
        'no_positive': 0,
        'short_candidates': 0,
        'score_length_mismatch': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'positive_truncated': 0,
    }

    for row in raw_rows:
        row_labels = [float(value) for value in row.get('labels', ())]
        positive = first_positive(row_labels)
        if positive is None:
            dropped['no_positive'] += 1
            continue
        if len(row.get('candidate_doc_ids', ())) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if positive >= candidate_k:
            dropped['positive_truncated'] += 1
            continue
        dense = row.get('dense_scores') or []
        bm25 = row.get('bm25_scores') or []
        if len(dense) < candidate_k or len(bm25) < candidate_k:
            dropped['score_length_mismatch'] += 1
            continue
        query_id = str(row['query_id'])
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        doc_ids_k = [
            str(doc_id)
            for doc_id in row.get('candidate_doc_ids', ())[:candidate_k]
        ]
        missing = [doc_id for doc_id in doc_ids_k if doc_id not in doc_by_id]
        if missing:
            dropped['missing_doc_embedding'] += 1
            continue

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in doc_ids_k]))
        labels.append(row_labels[:candidate_k])
        dense_scores.append([float(value) for value in dense[:candidate_k]])
        bm25_scores.append([float(value) for value in bm25[:candidate_k]])
        positive_indices.append(int(positive))
        row_categories.append(str(row.get('row_category') or 'unknown'))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)

    if not query_embeddings:
        raise ValueError(f'no usable rows matched {group!r}; dropped={dropped}')
    print(
        json.dumps(
            {
                'event': 'load_filtered_bank',
                'group': group,
                'kept_rows': len(row_ids),
                'name': name,
                'raw_rows': len(raw_rows),
                'dropped': dropped,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return MiniBank(
        name=name,
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=torch.stack(doc_embeddings),
        labels=torch.tensor(labels, dtype=torch.float32),
        dense_scores=torch.tensor(dense_scores, dtype=torch.float32),
        bm25_scores=torch.tensor(bm25_scores, dtype=torch.float32),
        positive_index=torch.tensor(positive_indices, dtype=torch.long),
        row_categories=row_categories,
        row_ids=row_ids,
        query_ids=kept_query_ids,
    )


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {'1', 'true', 'yes', 'on'}


def checkpoint_args(path: Path, payload: dict[str, Any]) -> SimpleNamespace:
    config = payload.get('config') or {}
    return SimpleNamespace(
        init_checkpoint=path,
        n_features=int(config.get('n_features') or 16384),
        feature_k=int(config.get('feature_k') or 96),
        retrieval_k=int(config.get('retrieval_k') or 10),
        query_doc_asymmetry=parse_bool(config.get('query_doc_asymmetry', True)),
        freeze_doc_sae=parse_bool(config.get('freeze_doc_sae', True)),
        freeze_base_query_sae=parse_bool(config.get('freeze_base_query_sae', True)),
        train_query_adapter_only=parse_bool(config.get('train_query_adapter_only', True)),
        query_adapter=str(config.get('query_adapter') or 'bias_temp'),
        query_adapter_rank=int(config.get('query_adapter_rank') or 16),
        query_adapter_alpha=float(config.get('query_adapter_alpha') or 16.0),
        query_adapter_dropout=float(config.get('query_adapter_dropout') or 0.0),
        query_adapter_gated=parse_bool(config.get('query_adapter_gated', False)),
        query_temperature_mode=str(config.get('query_temperature_mode') or 'scalar'),
        query_adapter_init_std=float(config.get('query_adapter_init_std') or 0.0),
    )


def inv_softplus(value: float) -> float:
    value = max(float(value), 1.0e-8)
    return float(math.log(math.expm1(value)))


def fusion_config(payload: dict[str, Any], device: torch.device) -> dict[str, Any]:
    config = payload.get('config') or {}
    sae_weight = float(config.get('score_fusion_sae_weight') or 1.0)
    bm25_weight = float(config.get('score_fusion_bm25_weight') or 0.45)
    return {
        'sae_scale': torch.tensor(inv_softplus(sae_weight), device=device),
        'bm25_scale': torch.tensor(inv_softplus(bm25_weight), device=device),
        'normalize_sae': parse_bool(config.get('fusion_normalize_sae', True)),
        'bm25_mode': str(config.get('fusion_bm25_mode') or 'additive'),
    }


def adapter_state(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().float().cpu()
        for key, value in payload['model'].items()
        if key.startswith('query_sae.adapter.')
    }


def tensor_stats(tensor: torch.Tensor) -> dict[str, float | list[int]]:
    value = tensor.float()
    return {
        'shape': list(value.shape),
        'max': float(value.max()),
        'mean': float(value.mean()),
        'min': float(value.min()),
        'norm': float(value.norm()),
        'std': float(value.std(unbiased=False)) if value.numel() > 1 else 0.0,
    }


def adapter_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: tensor_stats(value)
        for key, value in adapter_state(payload).items()
    }


def adapter_diff(
    base: dict[str, torch.Tensor],
    other: dict[str, torch.Tensor],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, base_value in base.items():
        if key not in other:
            continue
        diff = other[key] - base_value
        output[key] = {
            'max_abs': float(diff.abs().max()),
            'mean_abs': float(diff.abs().mean()),
            'norm': float(diff.norm()),
        }
    return output


def first_relevant_rank(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(dim=-1, descending=True)
    sorted_relevant = labels.gather(1, order) > 0.0
    first = sorted_relevant.float().argmax(dim=-1)
    has_hit = sorted_relevant.any(dim=-1)
    return torch.where(
        has_hit,
        first.to(dtype=torch.long) + 1,
        torch.full_like(first.to(dtype=torch.long), labels.size(1) + 1),
    )


def score_margin(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    relevant = labels > 0.0
    pos = scores.masked_fill(~relevant, -1.0e9).amax(dim=-1)
    neg = scores.masked_fill(relevant, -1.0e9).amax(dim=-1)
    return pos - neg


def stats_1d(values: torch.Tensor) -> dict[str, float]:
    x = values.float()
    return {
        'max': float(x.max()),
        'mean': float(x.mean()),
        'median': float(x.median()),
        'min': float(x.min()),
        'std': float(x.std(unbiased=False)) if x.numel() > 1 else 0.0,
    }


def evaluate_checkpoint(
    *,
    label: str,
    path: Path,
    payload: dict[str, Any],
    bank: MiniBank,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    retriever = build_retriever(args=checkpoint_args(path, payload), device=device)
    retriever.eval()
    fusion = fusion_config(payload, device)
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    query_mask_chunks: list[torch.Tensor] = []
    positive_doc_mask_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(bank.labels.size(0)), batch_size):
            stop = min(start + batch_size, int(bank.labels.size(0)))
            out = retriever(
                query_emb=bank.query_embeddings[start:stop].to(device),
                doc_embs=bank.doc_embeddings[start:stop].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            bm25 = bank.bm25_scores[start:stop].to(device)
            final = final_bm25_sae_scores(
                out.scores,
                bm25,
                sae_scale=fusion['sae_scale'],
                bm25_scale=fusion['bm25_scale'],
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            sae_chunks.append(out.scores.detach().cpu())
            final_chunks.append(final.detach().cpu())
            query_mask_chunks.append((out.query.mask.detach().cpu() > 0.0))
            doc_mask = out.docs.mask.detach().cpu() > 0.0
            local_positive = bank.positive_index[start:stop]
            positive_doc_mask_chunks.append(
                doc_mask[
                    torch.arange(stop - start, dtype=torch.long),
                    local_positive,
                ],
            )
    sae_scores = torch.cat(sae_chunks, dim=0)
    final_scores = torch.cat(final_chunks, dim=0)
    query_mask = torch.cat(query_mask_chunks, dim=0)
    positive_doc_mask = torch.cat(positive_doc_mask_chunks, dim=0)
    labels = bank.labels
    final_rank = first_relevant_rank(final_scores, labels)
    sae_rank = first_relevant_rank(sae_scores, labels)
    final_margin = score_margin(final_scores, labels)
    sae_margin = score_margin(sae_scores, labels)
    positive_overlap = (query_mask & positive_doc_mask).sum(dim=-1).float()
    return {
        'label': label,
        'sae_scores': sae_scores,
        'final_scores': final_scores,
        'positive_doc_mask': positive_doc_mask,
        'query_mask': query_mask,
        'summary': {
            'final_margin': stats_1d(final_margin),
            'final_metrics': rank_metrics(final_scores, labels),
            'final_positive_rank': stats_1d(final_rank.float()),
            'positive_doc_query_overlap': stats_1d(positive_overlap),
            'query_active_count': stats_1d(query_mask.sum(dim=-1).float()),
            'rows': int(labels.size(0)),
            'sae_margin': stats_1d(sae_margin),
            'sae_metrics': rank_metrics(sae_scores, labels),
            'sae_positive_rank': stats_1d(sae_rank.float()),
        },
    }


def compare_scores(
    *,
    base: dict[str, Any],
    other: dict[str, Any],
    labels: torch.Tensor,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for score_name in ('sae_scores', 'final_scores'):
        base_scores = base[score_name]
        other_scores = other[score_name]
        diff = other_scores - base_scores
        base_rank = first_relevant_rank(base_scores, labels)
        other_rank = first_relevant_rank(other_scores, labels)
        base_hit20 = base_rank <= 20
        other_hit20 = other_rank <= 20
        output[score_name] = {
            'any_order_changed_rows': int(
                (
                    base_scores.argsort(dim=-1, descending=True)
                    != other_scores.argsort(dim=-1, descending=True)
                ).any(dim=-1).sum(),
            ),
            'max_abs': float(diff.abs().max()),
            'mean_abs': float(diff.abs().mean()),
            'rows_hit20_gained': int((~base_hit20 & other_hit20).sum()),
            'rows_hit20_lost': int((base_hit20 & ~other_hit20).sum()),
            'rows_rank_changed': int((base_rank != other_rank).sum()),
            'rows_rank_improved': int((other_rank < base_rank).sum()),
            'rows_rank_worse': int((other_rank > base_rank).sum()),
            'rows_score_changed_gt_1e-4': int((diff.abs().amax(dim=-1) > 1.0e-4).sum()),
            'rows_score_changed_gt_1e-6': int((diff.abs().amax(dim=-1) > 1.0e-6).sum()),
            'positive_margin_delta': stats_1d(
                score_margin(other_scores, labels) - score_margin(base_scores, labels),
            ),
        }
    base_query = base['query_mask']
    other_query = other['query_mask']
    base_positive_doc = base['positive_doc_mask']
    other_positive_doc = other['positive_doc_mask']
    base_overlap = (base_query & base_positive_doc).sum(dim=-1).float()
    other_overlap = (other_query & other_positive_doc).sum(dim=-1).float()
    query_symdiff = (base_query != other_query).sum(dim=-1).float()
    output['active_atoms'] = {
        'positive_doc_mask_changed_rows': int(
            (base_positive_doc != other_positive_doc).any(dim=-1).sum(),
        ),
        'positive_doc_query_overlap_delta': stats_1d(other_overlap - base_overlap),
        'positive_doc_query_overlap_increased_rows': int((other_overlap > base_overlap).sum()),
        'positive_doc_query_overlap_decreased_rows': int((other_overlap < base_overlap).sum()),
        'query_active_changed_rows': int(query_symdiff.gt(0).sum()),
        'query_active_symdiff': stats_1d(query_symdiff),
    }
    return output


def gradient_probe(
    *,
    label: str,
    path: Path,
    payload: dict[str, Any],
    train_bank: MiniBank,
    device: torch.device,
) -> dict[str, Any]:
    retriever = build_retriever(args=checkpoint_args(path, payload), device=device)
    retriever.train()
    fusion = fusion_config(payload, device)
    query = train_bank.query_embeddings.to(device)
    docs = train_bank.doc_embeddings.to(device)
    labels = train_bank.labels.to(device)
    out = retriever(
        query_emb=query,
        doc_embs=docs,
        feature_mode='straight_through',
        retrieval_mode='straight_through',
        tau_features=0.35,
        tau_docs=0.35,
    )
    final_scores = final_bm25_sae_scores(
        out.scores,
        train_bank.bm25_scores.to(device),
        sae_scale=fusion['sae_scale'],
        bm25_scale=fusion['bm25_scale'],
        normalize_sae=bool(fusion['normalize_sae']),
        bm25_mode=str(fusion['bm25_mode']),
    )
    loss_recall = topk_recall_loss(out.retrieval_mask, labels)
    loss_multi = multi_positive_cross_entropy_loss(
        final_scores,
        labels,
        temperature=0.2,
    )
    loss = 0.20 * loss_recall + loss_multi
    retriever.zero_grad(set_to_none=True)
    loss.backward()
    grads: dict[str, Any] = {}
    for name, parameter in retriever.named_parameters():
        if not name.startswith('query_sae.adapter.'):
            continue
        grad = parameter.grad
        grads[name] = None if grad is None else tensor_stats(grad.detach().cpu())
    return {
        'adapter_gradients': grads,
        'label': label,
        'loss': float(loss.detach().cpu()),
        'loss_multi_ce': float(loss_multi.detach().cpu()),
        'loss_recall': float(loss_recall.detach().cpu()),
        'rows': int(train_bank.labels.size(0)),
    }


def main() -> int:
    args = parse_args()
    specs = parse_checkpoint_specs(args.checkpoint)
    base_label = args.base_label or specs[0][0]
    device = torch.device(
        args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu',
    )

    payloads = {
        label: torch.load(path, map_location='cpu', weights_only=False)
        for label, path in specs
    }
    paths = {label: path for label, path in specs}
    if base_label not in payloads:
        raise KeyError(f'base label not among checkpoints: {base_label}')

    eval_bank = load_filtered_bank(
        args.eval_root,
        name='eval',
        group=args.eval_group,
        candidate_k=args.candidate_k,
        max_rows=args.max_eval_rows,
    )
    eval_results = {
        label: evaluate_checkpoint(
            label=label,
            path=paths[label],
            payload=payload,
            bank=eval_bank,
            batch_size=args.batch_size,
            device=device,
        )
        for label, payload in payloads.items()
    }
    base_eval = eval_results[base_label]

    gradient_results: dict[str, Any] = {}
    if args.train_root is not None and args.max_grad_rows > 0:
        train_bank = load_filtered_bank(
            args.train_root,
            name='train',
            group=args.eval_group,
            candidate_k=args.candidate_k,
            max_rows=args.max_grad_rows,
        )
        gradient_results = {
            label: gradient_probe(
                label=label,
                path=paths[label],
                payload=payload,
                train_bank=train_bank,
                device=device,
            )
            for label, payload in payloads.items()
        }

    base_adapter = adapter_state(payloads[base_label])
    output = {
        'adapter': {
            label: adapter_summary(payload)
            for label, payload in payloads.items()
        },
        'adapter_diff_vs_base': {
            label: adapter_diff(base_adapter, adapter_state(payload))
            for label, payload in payloads.items()
            if label != base_label
        },
        'base_label': base_label,
        'checkpoints': {label: str(path) for label, path in specs},
        'device': str(device),
        'eval_group': args.eval_group,
        'eval_summary': {
            label: result['summary']
            for label, result in eval_results.items()
        },
        'gradient_probe': gradient_results,
        'score_diff_vs_base': {
            label: compare_scores(
                base=base_eval,
                other=result,
                labels=eval_bank.labels,
            )
            for label, result in eval_results.items()
            if label != base_label
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({'event': 'wrote_diagnostics', 'output': str(args.output)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
