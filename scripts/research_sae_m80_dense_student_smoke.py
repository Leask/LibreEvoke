#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import ensure_dir, read_jsonl, tokenize, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m80/dense-student-smoke'


@dataclass(frozen=True)
class CandidateExample:
    row_id: str
    query_id: str
    doc_ids: tuple[str, ...]
    labels: tuple[float, ...]
    dense_scores: tuple[float, ...]
    split: str
    source_family: str


class DenseStudent(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        token_dim: int,
        hidden_dim: int,
        dense_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        pooled_dim = token_dim * 2 + 1
        self.query_tower = self._make_tower(
            input_dim=pooled_dim,
            hidden_dim=hidden_dim,
            dense_dim=dense_dim,
            dropout=dropout,
        )
        self.doc_tower = self._make_tower(
            input_dim=pooled_dim,
            hidden_dim=hidden_dim,
            dense_dim=dense_dim,
            dropout=dropout,
        )

    @staticmethod
    def _make_tower(
        *,
        input_dim: int,
        hidden_dim: int,
        dense_dim: int,
        dropout: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dense_dim),
        )

    def pooled_features(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids.ne(0)
        embedded = self.embedding(token_ids)
        raw_lengths = mask.sum(dim=1)
        lengths = raw_lengths.clamp(min=1).to(embedded.dtype)
        mean = (embedded * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        masked = embedded.masked_fill(~mask.unsqueeze(-1), -1.0e4)
        max_values = masked.max(dim=1).values
        max_values = torch.where(
            raw_lengths.unsqueeze(-1) > 0,
            max_values,
            torch.zeros_like(max_values),
        )
        log_len = torch.log1p(lengths).unsqueeze(-1) / 6.0
        return torch.cat([mean, max_values, log_len], dim=1)

    def encode_query(self, token_ids: torch.Tensor) -> torch.Tensor:
        values = self.query_tower(self.pooled_features(token_ids))
        return F.normalize(values, p=2, dim=-1)

    def encode_doc(self, token_ids: torch.Tensor) -> torch.Tensor:
        values = self.doc_tower(self.pooled_features(token_ids))
        return F.normalize(values, p=2, dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run an M80-A1 dense-student candidate-set smoke trainer.',
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--max-train-rows', type=int, default=320)
    parser.add_argument('--max-eval-rows', type=int, default=160)
    parser.add_argument('--max-vocab', type=int, default=50000)
    parser.add_argument('--max-tokens', type=int, default=160)
    parser.add_argument('--token-dim', type=int, default=128)
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--dense-dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--learning-rate', type=float, default=2.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--teacher-kl-weight', type=float, default=0.20)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=80)
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def choose_device(value: str) -> torch.device:
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_text_map(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for row in read_jsonl(path):
        row_id = row.get('id', row.get('record_id'))
        if row_id is None:
            continue
        rows[str(row_id)] = str(row.get('text') or '')
    return rows


def load_candidate_rows(path: Path) -> list[CandidateExample]:
    examples: list[CandidateExample] = []
    for row in read_jsonl(path):
        labels = tuple(float(value) for value in row.get('labels') or [])
        doc_ids = tuple(str(value) for value in row.get('candidate_doc_ids') or [])
        if not doc_ids or not any(value > 0.0 for value in labels):
            continue
        examples.append(
            CandidateExample(
                row_id=str(row.get('id')),
                query_id=str(row['query_id']),
                doc_ids=doc_ids,
                labels=labels,
                dense_scores=tuple(
                    float(value)
                    for value in row.get('dense_scores') or [0.0] * len(doc_ids)
                ),
                split=str(row.get('split') or 'train'),
                source_family=str(row.get('source_family') or 'unknown'),
            )
        )
    return examples


def build_vocab(
    *,
    texts: Sequence[str],
    max_vocab: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {'<pad>': 0, '<unk>': 1}
    for token, _ in counts.most_common(max(0, max_vocab - len(vocab))):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_text(
    text: str,
    *,
    vocab: dict[str, int],
    max_tokens: int,
) -> torch.Tensor:
    ids = [vocab.get(token, 1) for token in tokenize(text)[:max_tokens]]
    if len(ids) < max_tokens:
        ids.extend([0] * (max_tokens - len(ids)))
    return torch.tensor(ids, dtype=torch.long)


def cap_rows(
    rows: Sequence[CandidateExample],
    *,
    limit: int,
    seed: int,
) -> list[CandidateExample]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(len(rows), generator=generator).tolist()
    return [rows[index] for index in sorted(order[:limit])]


def example_loss(
    model: DenseStudent,
    example: CandidateExample,
    *,
    query_tokens: dict[str, torch.Tensor],
    doc_tokens: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    query = query_tokens[example.query_id].unsqueeze(0).to(device)
    docs = torch.stack([doc_tokens[doc_id] for doc_id in example.doc_ids]).to(device)
    query_vector = model.encode_query(query)
    doc_vectors = model.encode_doc(docs)
    scores = (doc_vectors @ query_vector.squeeze(0)) / args.student_temperature
    labels = torch.tensor(example.labels, dtype=torch.float32, device=device)
    positive_target = labels / labels.sum().clamp(min=1.0)
    log_probs = F.log_softmax(scores, dim=0)
    positive_ce = -(positive_target * log_probs).sum()

    teacher_scores = torch.tensor(
        example.dense_scores,
        dtype=torch.float32,
        device=device,
    )
    teacher_kl = torch.zeros((), dtype=torch.float32, device=device)
    if torch.count_nonzero(teacher_scores).item() > 0:
        teacher_target = F.softmax(
            teacher_scores / args.teacher_temperature,
            dim=0,
        )
        teacher_kl = F.kl_div(log_probs, teacher_target, reduction='sum')
    loss = positive_ce + args.teacher_kl_weight * teacher_kl
    with torch.no_grad():
        top_index = int(torch.argmax(scores).item())
        top_positive = 1.0 if labels[top_index].item() > 0.0 else 0.0
    return loss, {
        'positive_ce': float(positive_ce.detach().cpu()),
        'teacher_kl': float(teacher_kl.detach().cpu()),
        'top1_positive': top_positive,
    }


@torch.no_grad()
def evaluate(
    model: DenseStudent,
    rows: Sequence[CandidateExample],
    *,
    query_tokens: dict[str, torch.Tensor],
    doc_tokens: dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    accum: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for example in rows:
        query = query_tokens[example.query_id].unsqueeze(0).to(device)
        docs = torch.stack([doc_tokens[doc_id] for doc_id in example.doc_ids]).to(device)
        scores = model.encode_doc(docs) @ model.encode_query(query).squeeze(0)
        labels = torch.tensor(example.labels, dtype=torch.float32, device=device)
        metrics = ranking_metrics(scores, labels)
        for key, value in metrics.items():
            accum[key].append(value)
            by_family[example.source_family][key].append(value)
    return {
        key: float(sum(values) / max(1, len(values)))
        for key, values in accum.items()
    } | {
        'rows': len(rows),
        'by_family': {
            family: {
                key: float(sum(values) / max(1, len(values)))
                for key, values in metrics.items()
            }
            for family, metrics in by_family.items()
        },
    }


def ranking_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    order = torch.argsort(scores, descending=True)
    positives = labels > 0.0
    positive_count = int(torch.count_nonzero(positives).item())
    if positive_count == 0:
        return {
            'recall_at_1': 0.0,
            'recall_at_5': 0.0,
            'recall_at_10': 0.0,
            'mrr': 0.0,
            'ndcg_at_10': 0.0,
        }
    rows: dict[str, float] = {}
    for k in [1, 5, 10]:
        top = order[: min(k, len(order))]
        hit_count = int(torch.count_nonzero(positives[top]).item())
        rows[f'recall_at_{k}'] = hit_count / positive_count
    ranks = torch.nonzero(positives[order], as_tuple=False)
    rows['mrr'] = 1.0 / (int(ranks[0].item()) + 1) if len(ranks) else 0.0
    rows['ndcg_at_10'] = ndcg_at_k(labels[order], k=10)
    return rows


def ndcg_at_k(labels: torch.Tensor, *, k: int) -> float:
    values = labels[: min(k, len(labels))]
    gains = values / torch.log2(
        torch.arange(len(values), device=values.device, dtype=torch.float32) + 2.0,
    )
    ideal = torch.sort(labels, descending=True).values[: len(values)]
    ideal_gains = ideal / torch.log2(
        torch.arange(len(ideal), device=labels.device, dtype=torch.float32) + 2.0,
    )
    denom = float(ideal_gains.sum().item())
    if denom <= 0.0:
        return 0.0
    return float(gains.sum().item() / denom)


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M80-A1 Dense Student Smoke Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `corpus_dir`: `{payload['corpus_dir']}`",
        f"- `train_rows`: `{payload['train_rows']}`",
        f"- `eval_rows`: `{payload['eval_rows']}`",
        f"- `device`: `{payload['device']}`",
        '',
        '## Evaluation',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in payload['eval_metrics'].items():
        if key == 'by_family':
            continue
        if isinstance(value, float):
            lines.append(f'| `{key}` | {value:.4f} |')
        else:
            lines.append(f'| `{key}` | {value} |')
    lines.extend(['', '## Source-Family Breakdown', ''])
    lines.extend(['| Family | Recall@10 | MRR | NDCG@10 |', '| --- | ---: | ---: | ---: |'])
    for family, metrics in sorted(payload['eval_metrics']['by_family'].items()):
        lines.append(
            f"| `{family}` | {metrics.get('recall_at_10', 0.0):.4f} | "
            f"{metrics.get('mrr', 0.0):.4f} | "
            f"{metrics.get('ndcg_at_10', 0.0):.4f} |"
        )
    lines.extend(
        [
            '',
            'This is a smoke trainer for the M80-A1 loss/data path. It is not',
            'the final Snowflake-backed dense student. Promotion requires the',
            'larger Stage-A training run and teacher-neighborhood validation.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    device = choose_device(args.device)
    documents = load_text_map(args.corpus_dir / 'documents.jsonl')
    queries = load_text_map(args.corpus_dir / 'queries.jsonl')
    examples = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    if not examples:
        raise ValueError(f'No candidate rows found under {args.corpus_dir}')
    train_rows = [row for row in examples if row.split == 'train']
    eval_rows = [row for row in examples if row.split != 'train']
    if not eval_rows:
        eval_rows = train_rows
    train_rows = cap_rows(train_rows, limit=args.max_train_rows, seed=args.seed)
    eval_rows = cap_rows(eval_rows, limit=args.max_eval_rows, seed=args.seed + 1)
    used_doc_ids = sorted({doc_id for row in train_rows + eval_rows for doc_id in row.doc_ids})
    used_query_ids = sorted({row.query_id for row in train_rows + eval_rows})
    vocab = build_vocab(
        texts=[documents[doc_id] for doc_id in used_doc_ids]
        + [queries[query_id] for query_id in used_query_ids],
        max_vocab=args.max_vocab,
    )
    doc_tokens = {
        doc_id: encode_text(documents[doc_id], vocab=vocab, max_tokens=args.max_tokens)
        for doc_id in used_doc_ids
    }
    query_tokens = {
        query_id: encode_text(queries[query_id], vocab=vocab, max_tokens=args.max_tokens)
        for query_id in used_query_ids
    }
    model = DenseStudent(
        vocab_size=len(vocab),
        token_dim=args.token_dim,
        hidden_dim=args.hidden_dim,
        dense_dim=args.dense_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    train_history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        top1 = 0.0
        for example in train_rows:
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = example_loss(
                model,
                example,
                query_tokens=query_tokens,
                doc_tokens=doc_tokens,
                args=args,
                device=device,
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            top1 += metrics['top1_positive']
        train_history.append(
            {
                'epoch': float(epoch + 1),
                'loss': total_loss / max(1, len(train_rows)),
                'top1_positive': top1 / max(1, len(train_rows)),
            }
        )
    eval_metrics = evaluate(
        model,
        eval_rows,
        query_tokens=query_tokens,
        doc_tokens=doc_tokens,
        args=args,
        device=device,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'corpus_dir': str(args.corpus_dir),
        'output_dir': str(args.output_dir),
        'device': str(device),
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'vocab_size': len(vocab),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'train_history': train_history,
        'eval_metrics': eval_metrics,
    }
    write_json(args.output_dir / 'metrics.json', payload)
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'vocab': vocab,
            'args': payload['arguments'],
        },
        args.output_dir / 'dense_student_smoke.pt',
    )
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote M80-A1 dense student smoke -> {args.output_dir}')
    print(json.dumps(eval_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
