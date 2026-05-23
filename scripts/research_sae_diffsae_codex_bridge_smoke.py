#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from diffsae import (
    AdaptiveTopKSAE,
    DifferentiableSparseRetriever,
    RetrievalTrainingWeights,
    SparseDotConfig,
    retrieval_training_step,
)
from research_sae_common import write_json


DEFAULT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/m97-stage-a-validation-v2'
    '/m21_payload_root/m97_stage_a_eval',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/diffsae-codex-bridge-smoke-v0',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run a minimal diffsae-codex-style differentiable sparse '
            'retrieval training smoke on psql_bm25s_sae materialized '
            'candidate rows.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--max-rows', type=int, default=1024)
    parser.add_argument('--max-docs', type=int, default=0)
    parser.add_argument('--n-features', type=int, default=4096)
    parser.add_argument('--feature-k', type=int, default=64)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--st-after', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--lr', type=float, default=1.0e-4)
    parser.add_argument('--seed', type=int, default=1080)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def selected_rows(
    path: Path,
    *,
    max_rows: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = [
        row for row in read_jsonl(path)
        if any(float(value) > 0.0 for value in row.get('labels', ()))
    ]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_rows > 0:
        rows = rows[:max_rows]
    return sorted(rows, key=lambda row: str(row['id']))


def load_embeddings(
    path: Path,
    ids: set[str],
    *,
    max_docs: int,
) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            row_id = str(row['id'])
            if row_id not in ids:
                continue
            if not row.get('embedding'):
                continue
            output[row_id] = torch.tensor(row['embedding'], dtype=torch.float32)
            if max_docs > 0 and len(output) >= max_docs:
                break
    return output


def split_indices(rows: Sequence[dict[str, Any]], split: str) -> torch.Tensor:
    if split == 'eval':
        values = [
            index for index, row in enumerate(rows)
            if str(row.get('split')) != 'train'
        ]
    else:
        values = [
            index for index, row in enumerate(rows)
            if str(row.get('split')) == split
        ]
    return torch.tensor(values, dtype=torch.long)


def evaluate(
    retriever: DifferentiableSparseRetriever,
    *,
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    candidate_indices: torch.Tensor,
    relevant: torch.Tensor,
    rows: torch.Tensor,
    batch_size: int,
    device: torch.device,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    retriever.eval()
    hits = {k: 0 for k in ks}
    mrr = 0.0
    total = int(rows.numel())
    mean_query_k: list[float] = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_rows = rows[start: start + batch_size]
            query = query_embeddings[batch_rows].to(device)
            docs = doc_embeddings[candidate_indices[batch_rows]].to(device)
            labels = relevant[batch_rows].to(device)
            out = retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            )
            order = out.scores.float().argsort(dim=-1, descending=True)
            sorted_relevant = labels.gather(1, order)
            for k in ks:
                hits[k] += int(
                    (sorted_relevant[:, :k].sum(dim=-1) > 0.0).sum().item(),
                )
            first = (sorted_relevant[:, :10] > 0.0).float().argmax(dim=-1)
            has_hit = sorted_relevant[:, :10].sum(dim=-1) > 0.0
            mrr += float(((1.0 / (first.float() + 1.0)) * has_hit.float()).sum())
            mean_query_k.append(float((out.query.z != 0).float().sum(dim=-1).mean()))
    retriever.train()
    return {
        **{f'candidate_hit@{k}': hits[k] / max(1, total) for k in ks},
        'candidate_mrr@10': mrr / max(1, total),
        'mean_query_feature_count': sum(mean_query_k) / max(1, len(mean_query_k)),
        'rows': float(total),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    rows = selected_rows(
        args.corpus_root / 'candidate_rows.jsonl',
        max_rows=args.max_rows,
        seed=args.seed,
    )
    query_ids = {str(row['query_id']) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row['candidate_doc_ids']
    }
    query_by_id = load_embeddings(
        args.corpus_root / 'queries.jsonl',
        query_ids,
        max_docs=0,
    )
    doc_by_id = load_embeddings(
        args.corpus_root / 'documents.jsonl',
        doc_ids,
        max_docs=args.max_docs,
    )
    rows = [
        row for row in rows
        if str(row['query_id']) in query_by_id
        and all(str(doc_id) in doc_by_id for doc_id in row['candidate_doc_ids'])
    ]
    if not rows:
        raise ValueError('all rows were filtered by missing embeddings')
    lengths = Counter(len(row['candidate_doc_ids']) for row in rows)
    modal_length, _count = lengths.most_common(1)[0]
    rows = [
        row for row in rows
        if len(row['candidate_doc_ids']) == modal_length
        and len(row['labels']) == modal_length
        and len(row.get('dense_scores') or ()) == modal_length
    ]
    if not rows:
        raise ValueError('all rows were filtered by candidate length')

    doc_order = sorted(doc_by_id)
    doc_index = {doc_id: index for index, doc_id in enumerate(doc_order)}
    doc_embeddings = torch.stack([doc_by_id[doc_id] for doc_id in doc_order])
    query_embeddings = torch.stack([query_by_id[str(row['query_id'])] for row in rows])
    candidate_indices = torch.tensor(
        [
            [doc_index[str(doc_id)] for doc_id in row['candidate_doc_ids']]
            for row in rows
        ],
        dtype=torch.long,
    )
    relevant = torch.tensor([row['labels'] for row in rows], dtype=torch.float32)
    teacher_scores = torch.tensor(
        [row.get('dense_scores') or [0.0] * len(row['candidate_doc_ids']) for row in rows],
        dtype=torch.float32,
    )
    positive_index = relevant.argmax(dim=1).to(torch.long)
    d_model = int(doc_embeddings.shape[1])

    sae = AdaptiveTopKSAE(
        d_model=d_model,
        n_features=args.n_features,
        fixed_k=args.feature_k,
        dynamic_k=False,
        k_max=max(args.feature_k + 1, args.n_features),
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    ).to(device)
    optimizer = torch.optim.AdamW(retriever.parameters(), lr=args.lr, weight_decay=1.0e-4)
    weights = RetrievalTrainingWeights(
        recall=1.0,
        single_positive_ce=0.2,
        multi_positive_ce=0.7,
        teacher_kl=0.2,
        reconstruction=0.02,
        k_budget=0.001,
    )
    train_rows = split_indices(rows, 'train')
    if train_rows.numel() == 0:
        train_rows = torch.arange(max(1, int(len(rows) * 0.70)), dtype=torch.long)
    eval_rows = split_indices(rows, 'eval')
    if eval_rows.numel() == 0:
        eval_rows = torch.arange(len(rows), dtype=torch.long)

    before = evaluate(
        retriever,
        query_embeddings=query_embeddings,
        doc_embeddings=doc_embeddings,
        candidate_indices=candidate_indices,
        relevant=relevant,
        rows=eval_rows,
        batch_size=args.batch_size,
        device=device,
    )
    last_loss = 0.0
    for step in range(1, args.steps + 1):
        positions = train_rows[
            torch.randint(0, train_rows.numel(), (args.batch_size,))
        ]
        progress = step / max(1, args.steps)
        tau = 0.35 + (1.0 - 0.35) * (1.0 - progress)
        mode = 'soft' if step < args.st_after else 'straight_through'
        out = retrieval_training_step(
            retriever,
            query_emb=query_embeddings[positions].to(device),
            doc_embs=doc_embeddings[candidate_indices[positions]].to(device),
            relevant=relevant[positions].to(device),
            positive_index=positive_index[positions].to(device),
            teacher_scores=teacher_scores[positions].to(device),
            tau_features=tau,
            tau_docs=tau,
            feature_mode=mode,
            retrieval_mode=mode,
            weights=weights,
            target_mean_feature_k=float(args.feature_k),
            ce_temperature=0.2,
            distill_temperature=1.0,
        )
        optimizer.zero_grad(set_to_none=True)
        out['loss'].backward()
        torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
        optimizer.step()
        last_loss = float(out['loss'].detach().cpu())
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        'event': 'train',
                        'loss': last_loss,
                        'mode': mode,
                        'step': step,
                        'tau': tau,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    after = evaluate(
        retriever,
        query_embeddings=query_embeddings,
        doc_embeddings=doc_embeddings,
        candidate_indices=candidate_indices,
        relevant=relevant,
        rows=eval_rows,
        batch_size=args.batch_size,
        device=device,
    )
    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'candidate_rows': len(rows),
            'documents': len(doc_order),
            'd_model': d_model,
            'eval_rows': int(eval_rows.numel()),
            'train_rows': int(train_rows.numel()),
        },
        'metrics': {
            'before': before,
            'after': after,
        },
        'elapsed_seconds': time.perf_counter() - started,
        'last_loss': last_loss,
    }
    write_json(args.output_dir / 'diffsae_codex_bridge_smoke.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
