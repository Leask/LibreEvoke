#!/usr/bin/env python3
"""M512 route-fanout aware PPLX-LoRA posting fine-tune.

M511 proved that the M510 LoRA support surface can survive the real posting
route evaluator, but useful quality still touches too many docs.  M512 adds a
small second-stage teacher-candidate objective:

    preserve dense teacher top docs, penalize broad negative sharing,
    keep the M508 direct support/dense anchor.

The training signal is still no-BM25/no-qrels.  It uses only dense teacher
neighbours and sampled negatives from the corpus.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import research_sae_m509_pplx_direct_posting_encoder as m509
import research_sae_m510_pplx_lora_direct_posting as m510
import research_sae_m511_lora_route_gate as m511
from research_sae_m393_mteb_tail_bm25_eval import top_indices, write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m512-route-fanout-lora')
DEFAULT_JSON_NAME = 'm512_route_fanout_lora.json'
DEFAULT_REPORT_NAME = 'm512_route_fanout_lora.md'


@dataclass(frozen=True)
class RouteGroup:
    doc_indices: np.ndarray
    labels: np.ndarray
    query_index: int
    task_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--route-train-epochs', type=int, default=1)
    parser.add_argument('--route-train-groups-per-task', type=int, default=32)
    parser.add_argument('--route-positive-k', type=int, default=8)
    parser.add_argument('--route-negative-k', type=int, default=24)
    parser.add_argument('--route-temperature', type=float, default=0.08)
    parser.add_argument('--route-listwise-weight', type=float, default=1.0)
    parser.add_argument('--route-bce-weight', type=float, default=0.5)
    parser.add_argument('--route-negative-weight', type=float, default=0.2)
    parser.add_argument('--route-anchor-weight', type=float, default=0.25)
    route_train_args, remaining = parser.parse_known_args()

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *remaining]
        args = m511.parse_args()
    finally:
        sys.argv = old_argv

    args.output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root == m511.DEFAULT_OUTPUT_ROOT
        else args.output_root
    )
    args.json_name = (
        DEFAULT_JSON_NAME
        if args.json_name == m511.DEFAULT_JSON_NAME
        else args.json_name
    )
    args.report_name = (
        DEFAULT_REPORT_NAME
        if args.report_name == m511.DEFAULT_REPORT_NAME
        else args.report_name
    )
    for key, value in vars(route_train_args).items():
        setattr(args, key, value)
    return args


def log(message: str) -> None:
    print(f'[m512] {message}', flush=True)


def encode_texts(
    *,
    args: argparse.Namespace,
    query: bool,
    texts: Sequence[str],
    tokenizer: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    clipped = [text[:args.max_chars] for text in texts]
    values = [
        f'{args.query_prefix}{text}' if query and args.query_prefix else text
        for text in clipped
    ]
    encoded = tokenizer(
        values,
        max_length=args.max_seq_length,
        padding=True,
        truncation=True,
        return_tensors='pt',
    )
    return encoded['input_ids'], encoded['attention_mask']


def collect_route_groups(
    targets: Sequence[m509.DirectTaskTargets],
    *,
    args: argparse.Namespace,
) -> list[RouteGroup]:
    groups: list[RouteGroup] = []
    for task_index, target in enumerate(targets):
        seed = args.seed + sum(ord(ch) for ch in target.name) + 512
        train_queries, _eval_queries = m509.split_queries(
            len(target.query_texts),
            fraction=args.train_query_fraction,
            seed=args.seed + sum(ord(ch) for ch in target.name),
        )
        rng = np.random.default_rng(seed)
        if len(train_queries) > args.route_train_groups_per_task:
            train_queries = np.asarray(
                sorted(
                    rng.choice(
                        train_queries,
                        size=args.route_train_groups_per_task,
                        replace=False,
                    ),
                ),
                dtype=np.int64,
            )
        all_docs = np.arange(len(target.doc_texts), dtype=np.int64)
        for query_index in train_queries.tolist():
            scores = target.doc_dense @ target.query_dense[int(query_index)]
            positives = top_indices(
                scores,
                top_k=min(args.route_positive_k, len(all_docs)),
            )
            negative_pool = np.setdiff1d(all_docs, positives, assume_unique=False)
            negative_count = min(args.route_negative_k, len(negative_pool))
            negatives = (
                rng.choice(negative_pool, size=negative_count, replace=False)
                if negative_count > 0
                else np.empty((0,), dtype=np.int64)
            )
            doc_indices = np.concatenate([positives, negatives]).astype(np.int64)
            labels = np.concatenate([
                np.ones(len(positives), dtype=np.float32),
                np.zeros(len(negatives), dtype=np.float32),
            ])
            groups.append(RouteGroup(
                doc_indices=doc_indices,
                labels=labels,
                query_index=int(query_index),
                task_index=task_index,
            ))
    return groups


def direct_anchor_loss(
    *,
    dense_pred: torch.Tensor,
    support_pred: torch.Tensor,
    dense_target: np.ndarray,
    support_target: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    losses = m509.direct_losses(
        dense_pred=dense_pred,
        support_pred=support_pred,
        dense_target=torch.tensor(dense_target, dtype=torch.float32, device=device),
        support_target=torch.tensor(support_target, dtype=torch.float32, device=device),
        args=args,
    )
    return losses['loss']


def train_route_phase(
    *,
    args: argparse.Namespace,
    groups: Sequence[RouteGroup],
    model: m509.PplxDirectPostingEncoder,
    targets: Sequence[m509.DirectTaskTargets],
    tokenizer: Any,
) -> dict[str, Any]:
    if not groups or args.route_train_epochs <= 0:
        return {'groups': len(groups), 'route_train_epochs': 0}
    device = m509.resolve_device(args.device)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        m509.optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'anchor': [],
        'bce': [],
        'listwise': [],
        'loss': [],
        'negative': [],
    }
    rng = np.random.default_rng(args.seed + 512)
    for epoch in range(args.route_train_epochs):
        order = np.arange(len(groups), dtype=np.int64)
        rng.shuffle(order)
        values: dict[str, list[float]] = {key: [] for key in traces}
        for group_index in order.tolist():
            group = groups[int(group_index)]
            target = targets[group.task_index]
            query_text = target.query_texts[group.query_index]
            doc_texts = [
                target.doc_texts[int(index)]
                for index in group.doc_indices.tolist()
            ]
            query_input_ids, query_attention_mask = encode_texts(
                args=args,
                query=True,
                texts=[query_text],
                tokenizer=tokenizer,
            )
            doc_input_ids, doc_attention_mask = encode_texts(
                args=args,
                query=False,
                texts=doc_texts,
                tokenizer=tokenizer,
            )
            query_input_ids = query_input_ids.to(device)
            query_attention_mask = query_attention_mask.to(device)
            doc_input_ids = doc_input_ids.to(device)
            doc_attention_mask = doc_attention_mask.to(device)
            query_dense, query_support = model(
                input_ids=query_input_ids,
                attention_mask=query_attention_mask,
            )
            doc_dense, doc_support = model(
                input_ids=doc_input_ids,
                attention_mask=doc_attention_mask,
            )
            query_norm = F.normalize(query_support, dim=1, eps=1.0e-12)
            doc_norm = F.normalize(doc_support, dim=1, eps=1.0e-12)
            scores = (doc_norm @ query_norm[0]) / max(args.route_temperature, 1.0e-6)
            labels = torch.tensor(group.labels, dtype=torch.float32, device=device)
            bce = F.binary_cross_entropy_with_logits(scores, labels)
            pos_mask = labels > 0.5
            listwise = -(
                torch.logsumexp(scores[pos_mask], dim=0)
                - torch.logsumexp(scores, dim=0)
            )
            neg_scores = scores[~pos_mask]
            negative = (
                torch.sigmoid(neg_scores).mean()
                if len(neg_scores) > 0
                else torch.zeros((), dtype=torch.float32, device=device)
            )
            dense_pred = torch.cat([query_dense, doc_dense], dim=0)
            support_pred = torch.cat([query_support, doc_support], dim=0)
            dense_target = np.vstack([
                target.query_dense[group.query_index][None, :],
                target.doc_dense[group.doc_indices],
            ])
            support_target = np.vstack([
                target.query_support[group.query_index][None, :],
                target.doc_support[group.doc_indices],
            ])
            anchor = direct_anchor_loss(
                dense_pred=dense_pred,
                support_pred=support_pred,
                dense_target=dense_target,
                support_target=support_target,
                args=args,
                device=device,
            )
            loss = (
                args.route_bce_weight * bce
                + args.route_listwise_weight * listwise
                + args.route_negative_weight * negative
                + args.route_anchor_weight * anchor
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            values['anchor'].append(float(anchor.detach().cpu()))
            values['bce'].append(float(bce.detach().cpu()))
            values['listwise'].append(float(listwise.detach().cpu()))
            values['loss'].append(float(loss.detach().cpu()))
            values['negative'].append(float(negative.detach().cpu()))
        for key, row_values in values.items():
            traces[key].append(round(float(np.mean(row_values)), 8))
        log(
            f'route epoch {epoch + 1}/{args.route_train_epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"listwise={traces['listwise'][-1]:.6f} "
            f"neg={traces['negative'][-1]:.6f}",
        )
    model.eval()
    model.cpu()
    return {
        'groups': len(groups),
        'negative_k': args.route_negative_k,
        'positive_k': args.route_positive_k,
        'route_train_epochs': args.route_train_epochs,
        'temperature': args.route_temperature,
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M512 Route-Fanout LoRA',
        '',
        'M512 adds a no-BM25/no-qrels route-fanout fine-tune on top of the',
        'M510/M511 PPLX-LoRA support model.  Dense teacher top docs are treated',
        'as positives and sampled corpus docs as negatives.',
        '',
        '## Config',
        '',
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Route train groups: `{payload['route_training']['groups']}`",
        f"- Positive/negative k: `{payload['route_training']['positive_k']}` / "
        f"`{payload['route_training']['negative_k']}`",
        f"- Route prefixes: `{payload['config']['route_prefixes']}`",
        '',
        '## Macro Route Metrics',
        '',
        '| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | '
        'Cand R@100 | Touch |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: -float(item[1].get('ndcg_at_10', 0.0)),
    ):
        lines.append(
            f"| `{source}` | "
            f"{float(row['ndcg_at_10']):.5f} | "
            f"{float(row['recall_at_100']):.5f} | "
            f"{float(row['mrr_at_20']):.5f} | "
            f"{float(row['map_at_100']):.5f} | "
            f"{float(row['candidate_recall_at_100']):.5f} | "
            f"{float(row['touched_ratio']):.5f} |",
        )
    lines.extend([
        '',
        '## Route Training Trace',
        '',
        f"`{payload['route_training']}`",
        '',
        '## Base LoRA Training Trace',
        '',
        f"`{payload['base_training']}`",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    task_roots = m509.m508.resolve_task_roots(args.tasks, shared_root=args.shared_root)
    targets = [
        m509.build_direct_targets(task, root, index, args=args)
        for index, (task, root) in enumerate(task_roots)
    ]
    rows = m509.build_training_rows(targets, args=args)
    if not rows:
        raise ValueError('no training rows collected')
    dense_dims = int(targets[0].doc_dense.shape[1])
    log(f'train base LoRA rows={len(rows)} dense_dims={dense_dims}')
    model, tokenizer, base_training = m510.train_model(
        rows,
        args=args,
        dense_dims=dense_dims,
    )
    groups = collect_route_groups(targets, args=args)
    log(f'train route phase groups={len(groups)}')
    route_training = train_route_phase(
        args=args,
        groups=groups,
        model=model,
        targets=targets,
        tokenizer=tokenizer,
    )
    units = [
        m511.evaluate_route_task(
            task,
            root,
            task_index=index,
            target=targets[index],
            model=model,
            tokenizer=tokenizer,
            args=args,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'base_training': base_training,
        'config': {
            'active_dims': args.active_dims,
            'base_prefix': args.base_prefix,
            'model_name': args.model_name,
            'route_doc_limit': args.route_doc_limit,
            'route_prefixes': m511.m506.parse_csv(args.route_prefixes),
            'route_teacher_docs_per_query': args.route_teacher_docs_per_query,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'route_training': route_training,
        'summary': m511.summarize_payload(units),
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
