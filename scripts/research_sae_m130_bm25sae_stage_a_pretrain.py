#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import score_kl_distillation_loss, topk_recall_loss
from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import write_json


DEFAULT_CORPUS_ROOT = Path('/home/huoju/leask/runs/m130-pplx-all-data-corpus')
DEFAULT_OUTPUT_DIR = Path('/home/huoju/leask/runs/bm25sae-pplx16384k96-stagea-v1')


@dataclass
class EmbeddingBatch:
    ids: list[str]
    sources: list[str]
    embeddings: torch.Tensor


@dataclass(frozen=True)
class InputSpec:
    path: Path
    source: str
    repeats: int
    unique_rows: int | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Stage A full-corpus PPLX DiffSAE pretraining for the canonical '
            'M130 bm25sae route. This script trains on document/query '
            'embeddings directly, not on candidate rows.'
        ),
    )
    parser.add_argument(
        '--documents',
        type=Path,
        default=DEFAULT_CORPUS_ROOT / 'documents.jsonl',
    )
    parser.add_argument(
        '--documents-list',
        type=Path,
        default=None,
        help='Newline-delimited document embedding JSONL paths.',
    )
    parser.add_argument(
        '--queries',
        type=Path,
        default=DEFAULT_CORPUS_ROOT / 'queries.jsonl',
    )
    parser.add_argument(
        '--queries-list',
        type=Path,
        default=None,
        help='Newline-delimited query embedding JSONL paths.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', default='bm25sae-pplx16384k96-stagea-v1')
    parser.add_argument('--n-features', type=int, default=16384)
    parser.add_argument('--feature-k', type=int, default=96)
    parser.add_argument('--retrieval-k', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--expected-records', type=int, default=1198395)
    parser.add_argument('--max-records-per-epoch', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument(
        '--schedule-total-steps',
        type=int,
        default=0,
        help=(
            'Override the tau / straight-through schedule length without '
            'changing the hard stop. This is useful for short smoke runs '
            'that should keep the full-run annealing shape.'
        ),
    )
    parser.add_argument('--batch-size', type=int, default=384)
    parser.add_argument('--shuffle-buffer', type=int, default=8192)
    parser.add_argument('--query-repeat', type=int, default=1)
    parser.add_argument(
        '--stream-mode',
        choices=('legacy_doc_query', 'combined_row_weighted'),
        default='legacy_doc_query',
        help=(
            'legacy_doc_query preserves the original 1:query_repeat outer '
            'document/query stream. combined_row_weighted samples all input '
            'specs by remaining rows so manifest proportions are respected.'
        ),
    )
    parser.add_argument('--lr', type=float, default=2.0e-4)
    parser.add_argument('--weight-reconstruction', type=float, default=1.0)
    parser.add_argument('--weight-cosine', type=float, default=0.25)
    parser.add_argument('--weight-neighborhood-kl', type=float, default=0.5)
    parser.add_argument('--weight-neighborhood-mse', type=float, default=0.1)
    parser.add_argument('--weight-activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--weight-fanout', type=float, default=0.05)
    parser.add_argument('--max-batch-df', type=float, default=0.08)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--tau-start', type=float, default=1.0)
    parser.add_argument('--tau-end', type=float, default=0.35)
    parser.add_argument('--straight-through-after-frac', type=float, default=0.8)
    parser.add_argument('--topk-impl', default='sigmoid')
    parser.add_argument('--topk-iters', type=int, default=32)
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--neighbor-k', type=int, default=10)
    parser.add_argument('--candidate-eval-root', type=Path, default=None)
    parser.add_argument('--candidate-eval-k', type=int, default=80)
    parser.add_argument('--candidate-eval-batch-size', type=int, default=64)
    parser.add_argument('--max-candidate-eval-rows', type=int, default=0)
    parser.add_argument(
        '--coverage-train-root',
        type=Path,
        default=None,
        help=(
            'Optional candidate-row root used as a Stage A recall-coverage '
            'auxiliary. This keeps Stage A representation-first, but teaches '
            'the sparse space to cover positives that BM25 does not already '
            'cover well.'
        ),
    )
    parser.add_argument('--coverage-candidate-k', type=int, default=80)
    parser.add_argument('--coverage-max-rows', type=int, default=0)
    parser.add_argument('--coverage-batch-size', type=int, default=24)
    parser.add_argument('--coverage-every', type=int, default=4)
    parser.add_argument('--coverage-start-frac', type=float, default=0.05)
    parser.add_argument('--coverage-temperature', type=float, default=0.2)
    parser.add_argument('--coverage-distill-temperature', type=float, default=1.0)
    parser.add_argument('--weight-coverage-recall', type=float, default=0.0)
    parser.add_argument('--weight-coverage-complement-ce', type=float, default=0.0)
    parser.add_argument('--weight-coverage-dense-kl', type=float, default=0.0)
    parser.add_argument(
        '--weight-coverage-pairwise-rank',
        type=float,
        default=0.0,
        help=(
            'Optional Stage-A rank-aware coverage auxiliary. It promotes '
            'qrel positives over high-BM25 / low-dense negatives, so the '
            'representation learns BM25-complement admission without turning '
            'Stage A into full fusion scoring.'
        ),
    )
    parser.add_argument('--coverage-rank-margin', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=1300)
    parser.add_argument('--device', default='auto')
    parser.add_argument(
        '--resume-checkpoint',
        type=Path,
        default=None,
        help=(
            'Optional Stage-A checkpoint to initialize model weights from. '
            'Use this only for explicit continuation runs; metrics and '
            'source counters remain scoped to the new run.'
        ),
    )
    add_aim_args(parser)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def read_embedding_rows(
    path: Path,
    *,
    source: str,
    max_rows: int,
) -> Iterable[tuple[str, str, list[float]]]:
    seen = 0
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            embedding = row.get('embedding')
            if not embedding:
                continue
            yield str(row['id']), source, [float(value) for value in embedding]
            seen += 1
            if max_rows > 0 and seen >= max_rows:
                return


def parse_input_spec_line(
    line: str,
    *,
    default_source: str,
) -> InputSpec:
    parts = [part.strip() for part in line.split('\t')]
    if not parts or not parts[0]:
        raise ValueError('empty input spec line')
    source = default_source
    repeats = 1
    if len(parts) >= 2 and parts[1]:
        source = parts[1]
    if len(parts) >= 3 and parts[2]:
        repeats = int(parts[2])
    if repeats < 1:
        raise ValueError(f'input repeat must be positive: {line}')
    unique_rows = None
    if len(parts) >= 4 and parts[3]:
        unique_rows = int(parts[3])
        if unique_rows < 1:
            raise ValueError(f'input row count must be positive: {line}')
    return InputSpec(
        path=Path(parts[0]).expanduser(),
        source=source,
        repeats=repeats,
        unique_rows=unique_rows,
    )


def load_input_specs(
    single_path: Path,
    list_path: Path | None,
    *,
    label: str,
) -> list[InputSpec]:
    if list_path is None:
        specs = [
            InputSpec(
                path=single_path,
                source=label,
                repeats=1,
            ),
        ]
    else:
        specs = []
        with list_path.open(encoding='utf-8') as handle:
            for line in handle:
                value = line.strip()
                if not value or value.startswith('#'):
                    continue
                specs.append(
                    parse_input_spec_line(
                        value,
                        default_source=label,
                    ),
                )
    if not specs:
        raise ValueError(f'empty {label} input path list')
    missing = [str(spec.path) for spec in specs if not spec.path.is_file()]
    if missing:
        sample = ', '.join(missing[:5])
        raise FileNotFoundError(f'missing {label} embedding files: {sample}')
    return specs


def read_embedding_rows_specs(
    specs: Sequence[InputSpec],
    *,
    max_rows: int,
    rng: random.Random | None = None,
) -> Iterable[tuple[str, str, list[float]]]:
    if rng is not None:
        yield from weighted_interleaved_embedding_rows_specs(
            specs,
            max_rows=max_rows,
            rng=rng,
        )
        return
    seen = 0
    for spec in specs:
        for _ in range(spec.repeats):
            for row in read_embedding_rows(
                spec.path,
                source=spec.source,
                max_rows=0,
            ):
                yield row
                seen += 1
                if max_rows > 0 and seen >= max_rows:
                    return


def weighted_interleaved_embedding_rows_specs(
    specs: Sequence[InputSpec],
    *,
    max_rows: int,
    rng: random.Random,
) -> Iterable[tuple[str, str, list[float]]]:
    active: list[dict[str, Any]] = []
    for spec in specs:
        rows_per_repeat = max(1, int(spec.unique_rows or 1))
        active.append(
            {
                'iterator': iter(
                    read_embedding_rows(
                        spec.path,
                        source=spec.source,
                        max_rows=0,
                    ),
                ),
                'remaining_in_repeat': rows_per_repeat,
                'remaining_repeats': spec.repeats,
                'rows_per_repeat': rows_per_repeat,
                'spec': spec,
            },
        )
    seen = 0
    while active:
        total = sum(
            float(item['remaining_in_repeat'])
            + float(max(0, int(item['remaining_repeats']) - 1))
            * float(item['rows_per_repeat'])
            for item in active
        )
        choice = rng.random() * total
        upto = 0.0
        index = 0
        for index, item in enumerate(active):
            upto += (
                float(item['remaining_in_repeat'])
                + float(max(0, int(item['remaining_repeats']) - 1))
                * float(item['rows_per_repeat'])
            )
            if choice <= upto:
                break
        item = active[index]
        try:
            yield next(item['iterator'])  # type: ignore[arg-type]
            seen += 1
            item['remaining_in_repeat'] = max(
                0,
                int(item['remaining_in_repeat']) - 1,
            )
            if max_rows > 0 and seen >= max_rows:
                return
        except StopIteration:
            item['remaining_in_repeat'] = 0
            remaining = int(item['remaining_repeats']) - 1
            if remaining <= 0:
                active.pop(index)
                continue
            spec = item['spec']
            item['remaining_repeats'] = remaining
            item['remaining_in_repeat'] = int(item['rows_per_repeat'])
            item['iterator'] = iter(
                read_embedding_rows(
                    spec.path,
                    source=spec.source,
                    max_rows=0,
                ),
            )


def shuffled_stream(
    sources: Sequence[tuple[Path, str, int]],
    *,
    rng: random.Random,
    shuffle_buffer: int,
) -> Iterable[tuple[str, str, list[float]]]:
    buffer: list[tuple[str, str, list[float]]] = []
    order = list(sources)
    rng.shuffle(order)
    for path, source, max_rows in order:
        for record in read_embedding_rows(path, source=source, max_rows=max_rows):
            if shuffle_buffer <= 1:
                yield record
                continue
            if len(buffer) < shuffle_buffer:
                buffer.append(record)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record
    rng.shuffle(buffer)
    while buffer:
        yield buffer.pop()


def interleaved_stream(
    *,
    documents: Sequence[InputSpec],
    queries: Sequence[InputSpec],
    query_repeat: int,
    max_rows: int,
    rng: random.Random,
) -> Iterable[tuple[str, str, list[float]]]:
    repeated_queries = [
        InputSpec(
            path=spec.path,
            source=spec.source,
            repeats=spec.repeats * max(1, query_repeat),
        )
        for spec in queries
    ]
    streams = [
        {
            'iterator': iter(
                read_embedding_rows_specs(
                    documents,
                    max_rows=max_rows,
                    rng=rng,
                ),
            ),
            'source': 'document',
            'weight': 1.0,
        },
        {
            'iterator': iter(
                read_embedding_rows_specs(
                    repeated_queries,
                    max_rows=max_rows,
                    rng=rng,
                ),
            ),
            'source': 'query',
            'weight': float(max(1, query_repeat)),
        },
    ]
    while streams:
        total = sum(float(stream['weight']) for stream in streams)
        choice = rng.random() * total
        upto = 0.0
        index = 0
        for index, stream in enumerate(streams):
            upto += float(stream['weight'])
            if choice <= upto:
                break
        stream = streams[index]
        try:
            yield next(stream['iterator'])  # type: ignore[arg-type]
        except StopIteration:
            streams.pop(index)


def iter_batches(
    *,
    args: argparse.Namespace,
    rng: random.Random,
) -> Iterable[tuple[int, EmbeddingBatch]]:
    document_specs = load_input_specs(
        args.documents,
        args.documents_list,
        label='document',
    )
    query_specs = load_input_specs(
        args.queries,
        args.queries_list,
        label='query',
    )
    for epoch in range(1, args.epochs + 1):
        ids: list[str] = []
        source_names: list[str] = []
        vectors: list[list[float]] = []
        if args.stream_mode == 'combined_row_weighted':
            repeated_queries = [
                InputSpec(
                    path=spec.path,
                    source=spec.source,
                    repeats=spec.repeats * max(1, args.query_repeat),
                    unique_rows=spec.unique_rows,
                )
                for spec in query_specs
            ]
            stream = read_embedding_rows_specs(
                [*document_specs, *repeated_queries],
                max_rows=args.max_records_per_epoch,
                rng=rng,
            )
        else:
            stream = interleaved_stream(
                documents=document_specs,
                queries=query_specs,
                query_repeat=args.query_repeat,
                max_rows=args.max_records_per_epoch,
                rng=rng,
            )
        for record_id, source, embedding in stream:
            ids.append(record_id)
            source_names.append(source)
            vectors.append(embedding)
            if len(vectors) < args.batch_size:
                continue
            yield epoch, EmbeddingBatch(
                ids=ids,
                sources=source_names,
                embeddings=torch.tensor(vectors, dtype=torch.float32),
            )
            ids = []
            source_names = []
            vectors = []
        if vectors:
            yield epoch, EmbeddingBatch(
                ids=ids,
                sources=source_names,
                embeddings=torch.tensor(vectors, dtype=torch.float32),
            )


def masked_similarity_loss(
    dense_scores: torch.Tensor,
    sparse_scores: torch.Tensor,
    *,
    teacher_temperature: float,
    student_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if dense_scores.size(0) <= 1:
        zero = dense_scores.new_zeros(())
        return zero, zero
    mask = torch.eye(
        dense_scores.size(0),
        dtype=torch.bool,
        device=dense_scores.device,
    )
    teacher_logits = dense_scores.masked_fill(mask, -1.0e4)
    student_logits = sparse_scores.masked_fill(mask, -1.0e4)
    teacher = F.softmax(teacher_logits / teacher_temperature, dim=-1)
    student_log = F.log_softmax(student_logits / student_temperature, dim=-1)
    kl = F.kl_div(student_log, teacher, reduction='batchmean')
    pair_mask = ~mask
    mse = F.mse_loss(sparse_scores[pair_mask], dense_scores[pair_mask])
    return kl, mse


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def positive_weighted_multi_ce(
    scores: torch.Tensor,
    relevant: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    relevant = relevant.to(dtype=torch.bool, device=scores.device)
    logits = scores / temperature
    positive_logits = logits.masked_fill(~relevant, torch.finfo(logits.dtype).min)
    row_loss = -(
        torch.logsumexp(positive_logits, dim=-1)
        - torch.logsumexp(logits, dim=-1)
    )
    weight = row_weight.to(device=scores.device, dtype=scores.dtype).detach()
    return (row_loss * weight).sum() / weight.sum().clamp_min(1.0)


def bm25_complement_pairwise_rank_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    bm25_scores: torch.Tensor,
    dense_scores: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    positive_mask = labels > 0.0
    negative_mask = ~positive_mask
    if not bool(positive_mask.any()) or not bool(negative_mask.any()):
        return scores.new_zeros(())

    bm25_norm = row_minmax(bm25_scores)
    dense_norm = row_minmax(dense_scores)

    # Stage A should learn semantic coverage that BM25 does not already cover.
    # The negative side focuses on lexical false positives, not dense-near
    # misses, to avoid destroying the dense-neighborhood geometry.
    positive_weight = labels.clamp_min(0.0) * (1.0 - bm25_norm).clamp(0.0, 1.0)
    positive_weight = positive_weight + 0.25 * labels.clamp_min(0.0)
    negative_weight = (
        negative_mask.to(scores.dtype)
        * bm25_norm.clamp(0.0, 1.0)
        * (1.0 - dense_norm).clamp(0.0, 1.0)
    )

    pair_weight = positive_weight.unsqueeze(-1) * negative_weight.unsqueeze(-2)
    if not bool((pair_weight > 0.0).any()):
        return scores.new_zeros(())

    positive_scores = scores.unsqueeze(-1)
    negative_scores = scores.unsqueeze(-2)
    pair_loss = F.softplus(float(margin) - positive_scores + negative_scores)
    return (pair_loss * pair_weight).sum() / pair_weight.sum().clamp_min(1.0)


def neighbor_overlap(
    dense_scores: torch.Tensor,
    sparse_scores: torch.Tensor,
    *,
    k: int,
) -> float:
    if dense_scores.size(0) <= 1:
        return 0.0
    use_k = min(k, dense_scores.size(0) - 1)
    mask = torch.eye(
        dense_scores.size(0),
        dtype=torch.bool,
        device=dense_scores.device,
    )
    dense_order = dense_scores.masked_fill(mask, -1.0e4).topk(use_k, dim=-1).indices
    sparse_order = sparse_scores.masked_fill(mask, -1.0e4).topk(use_k, dim=-1).indices
    dense_hit = torch.zeros_like(dense_scores, dtype=torch.bool)
    sparse_hit = torch.zeros_like(sparse_scores, dtype=torch.bool)
    dense_hit.scatter_(1, dense_order, True)
    sparse_hit.scatter_(1, sparse_order, True)
    return float((dense_hit & sparse_hit).sum(dim=-1).float().mean() / use_k)


def flatten_numeric_metrics(
    payload: dict[str, Any],
    *,
    prefix: str = '',
) -> dict[str, float]:
    output: dict[str, float] = {}
    for key, value in payload.items():
        name = f'{prefix}/{key}' if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[name] = float(value)
        elif isinstance(value, dict):
            output.update(flatten_numeric_metrics(value, prefix=name))
    return output


def make_checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    event: dict[str, Any],
    source_counts: dict[str, int],
    activation_counts: torch.Tensor,
    total_examples: int,
) -> dict[str, Any]:
    active_atoms = int((activation_counts > 0).sum().item())
    top_counts = torch.topk(
        activation_counts,
        k=min(20, activation_counts.numel()),
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            'd_model': 1024,
            'model_family': 'bm25sae',
            'stage': 'stage_a_full_corpus_diffsae_pretrain',
        },
    )
    return {
        'activation_summary': {
            'active_atoms': active_atoms,
            'examples': int(total_examples),
            'source_counts': source_counts,
            'top_atom_counts': [
                {
                    'atom': int(atom),
                    'count': int(count),
                    'rate': float(count / max(1, total_examples)),
                }
                for count, atom in zip(top_counts.values.tolist(), top_counts.indices.tolist())
            ],
        },
        'best_event': event,
        'config': config,
        'model': retriever.state_dict(),
    }


def load_resume_checkpoint(
    *,
    checkpoint_path: Path | None,
    retriever: DifferentiableSparseRetriever,
    device: torch.device,
) -> dict[str, Any] | None:
    if checkpoint_path is None:
        return None
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'missing resume checkpoint: {checkpoint_path}')
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model_state = checkpoint.get('model')
    if not isinstance(model_state, dict):
        raise ValueError(f'checkpoint has no model state: {checkpoint_path}')
    retriever.load_state_dict(model_state)
    return {
        'best_event': checkpoint.get('best_event'),
        'config': checkpoint.get('config'),
        'path': str(checkpoint_path),
    }


def load_candidate_eval(args: argparse.Namespace) -> tuple[Any, Any, Any, Any] | None:
    if args.candidate_eval_root is None:
        return None
    from research_sae_m109_diffsae_aligned_train import (
        evaluate_all_groups,
        load_candidate_bank,
        summarize_bank,
    )

    bank = load_candidate_bank(
        args.candidate_eval_root,
        name='candidate_eval',
        candidate_k=args.candidate_eval_k,
        max_rows=args.max_candidate_eval_rows,
        seed=args.seed + 7,
    )
    return bank, evaluate_all_groups, summarize_bank, None


def load_coverage_train(args: argparse.Namespace) -> Any | None:
    if args.coverage_train_root is None:
        return None
    from research_sae_m109_diffsae_aligned_train import load_candidate_bank

    return load_candidate_bank(
        args.coverage_train_root,
        name='coverage_train',
        candidate_k=args.coverage_candidate_k,
        max_rows=args.coverage_max_rows,
        seed=args.seed + 11,
    )


def evaluate_candidate_bank(
    candidate_eval: tuple[Any, Any, Any, Any] | None,
    retriever: DifferentiableSparseRetriever,
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any] | None:
    if candidate_eval is None:
        return None
    bank, evaluate_all_groups, _summarize_bank, _ = candidate_eval
    return evaluate_all_groups(
        retriever,
        bank,
        batch_size=args.candidate_eval_batch_size,
        device=device,
    )


def coverage_training_loss(
    retriever: DifferentiableSparseRetriever,
    bank: Any,
    *,
    args: argparse.Namespace,
    device: torch.device,
    mode: str,
    tau: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    positions = torch.randint(
        0,
        bank.kept_rows,
        (args.coverage_batch_size,),
        dtype=torch.long,
    )
    query = bank.query_embeddings[positions].to(device)
    docs = bank.doc_embeddings[positions].to(device)
    labels = bank.labels[positions].to(device)
    dense_scores = bank.dense_scores[positions].to(device)
    bm25_scores = bank.bm25_scores[positions].to(device)
    out = retriever(
        query_emb=query,
        doc_embs=docs,
        feature_mode=mode,
        retrieval_mode=mode,
        tau_features=tau,
        tau_docs=tau,
    )
    bm25_norm = row_minmax(bm25_scores)
    positive_bm25 = (bm25_norm * labels).amax(dim=-1).clamp(0.0, 1.0)
    complement_weight = 1.0 - positive_bm25
    recall = topk_recall_loss(out.retrieval_mask, labels)
    complement = positive_weighted_multi_ce(
        out.scores,
        labels,
        complement_weight,
        temperature=args.coverage_temperature,
    )
    dense_kl = score_kl_distillation_loss(
        out.scores,
        dense_scores,
        temperature=args.coverage_distill_temperature,
    )
    pairwise_rank = bm25_complement_pairwise_rank_loss(
        out.scores,
        labels,
        bm25_scores,
        dense_scores,
        margin=args.coverage_rank_margin,
    )
    loss = (
        args.weight_coverage_recall * recall
        + args.weight_coverage_complement_ce * complement
        + args.weight_coverage_dense_kl * dense_kl
        + args.weight_coverage_pairwise_rank * pairwise_rank
    )
    metrics = {
        'loss_coverage': float(loss.detach().cpu()),
        'loss_coverage_complement_ce': float(complement.detach().cpu()),
        'loss_coverage_dense_kl': float(dense_kl.detach().cpu()),
        'loss_coverage_pairwise_rank': float(pairwise_rank.detach().cpu()),
        'loss_coverage_recall': float(recall.detach().cpu()),
        'mean_coverage_complement_weight': float(
            complement_weight.detach().mean().cpu(),
        ),
    }
    return loss, metrics


def main() -> int:
    args = parse_args()
    if not (
        str(args.run_name).startswith('bm25sae-')
        or str(args.run_name).startswith('ii42-')
    ):
        raise ValueError(
            'M130 mainline run names must start with bm25sae- or ii42-',
        )

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(str(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.output_dir / 'events.jsonl'

    sae = AdaptiveTopKSAE(
        d_model=1024,
        n_features=args.n_features,
        fixed_k=args.feature_k,
        dynamic_k=False,
        k_max=max(args.feature_k + 1, args.n_features),
        topk_impl=args.topk_impl,
    )
    retriever = DifferentiableSparseRetriever(
        query_sae=sae,
        retrieval_k=args.retrieval_k,
        scoring=SparseDotConfig(normalize=True, score_scale=20.0),
    ).to(device)
    resume_info = load_resume_checkpoint(
        checkpoint_path=args.resume_checkpoint,
        retriever=retriever,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        retriever.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
    )

    estimated_steps = math.ceil(
        (args.expected_records * max(1, args.epochs)) / max(1, args.batch_size),
    )
    if args.schedule_total_steps > 0:
        total_steps = args.schedule_total_steps
    elif args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = estimated_steps
    st_after = int(total_steps * float(args.straight_through_after_frac))
    candidate_eval = load_candidate_eval(args)
    coverage_train = load_coverage_train(args)
    has_coverage_loss = (
        coverage_train is not None
        and (
            args.weight_coverage_recall > 0.0
            or args.weight_coverage_complement_ce > 0.0
            or args.weight_coverage_dense_kl > 0.0
            or args.weight_coverage_pairwise_rank > 0.0
        )
    )
    tracking_run = make_aim_run(
        args=args,
        run_kind='m130_bm25sae_stage_a_pretrain',
        hparams={
            **vars(args),
            'estimated_steps': estimated_steps,
            'resume_info': resume_info,
            'stage': 'stage_a',
        },
    )

    source_counts: dict[str, int] = {}
    activation_counts = torch.zeros(args.n_features, dtype=torch.float64)
    best_metric = -1.0e30
    best_event: dict[str, Any] | None = None
    started = time.perf_counter()
    global_step = 0
    total_examples = 0
    latest_path = args.output_dir / 'bm25sae_stagea_latest.pt'
    best_path = args.output_dir / 'bm25sae_stagea_best.pt'

    try:
        with events_path.open('w', encoding='utf-8') as event_handle:
            for epoch, batch in iter_batches(args=args, rng=rng):
                global_step += 1
                progress = min(1.0, global_step / max(1, total_steps))
                tau = args.tau_end + (args.tau_start - args.tau_end) * (1.0 - progress)
                mode = 'soft' if global_step < st_after else 'straight_through'
                x = F.normalize(batch.embeddings.to(device), dim=-1)
                recon, encoded = sae(
                    x,
                    mode=mode,
                    tau=tau,
                    topk_impl=args.topk_impl,
                    topk_iters=args.topk_iters,
                )
                z = encoded.z
                dense_scores = x @ x.transpose(0, 1)
                sparse_scores = (
                    F.normalize(z, dim=-1, eps=1.0e-8)
                    @ F.normalize(z, dim=-1, eps=1.0e-8).transpose(0, 1)
                )
                neighborhood_kl, neighborhood_mse = masked_similarity_loss(
                    dense_scores,
                    sparse_scores,
                    teacher_temperature=args.teacher_temperature,
                    student_temperature=args.student_temperature,
                )
                reconstruction = F.mse_loss(recon, x)
                cosine = (1.0 - F.cosine_similarity(recon, x, dim=-1)).mean()
                activation_l1 = z.abs().mean()
                # Use the differentiable top-k mask for fanout regularization.
                # Hard nonzero counts are logged separately for diagnostics.
                batch_df = encoded.mask.float().mean(dim=0)
                fanout = F.relu(batch_df - args.max_batch_df).pow(2).mean()
                loss = (
                    args.weight_reconstruction * reconstruction
                    + args.weight_cosine * cosine
                    + args.weight_neighborhood_kl * neighborhood_kl
                    + args.weight_neighborhood_mse * neighborhood_mse
                    + args.weight_activation_l1 * activation_l1
                    + args.weight_fanout * fanout
                )
                coverage_metrics: dict[str, float] = {}
                coverage_start = int(total_steps * args.coverage_start_frac)
                if (
                    has_coverage_loss
                    and global_step >= coverage_start
                    and global_step % max(1, args.coverage_every) == 0
                ):
                    coverage_loss, coverage_metrics = coverage_training_loss(
                        retriever,
                        coverage_train,
                        args=args,
                        device=device,
                        mode=mode,
                        tau=tau,
                    )
                    loss = loss + coverage_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
                optimizer.step()

                examples = int(x.shape[0])
                total_examples += examples
                for source in batch.sources:
                    source_counts[source] = source_counts.get(source, 0) + 1
                activation_counts += (z.detach().cpu() > 0.0).sum(dim=0).double()

                should_eval = (
                    global_step == 1
                    or global_step % args.eval_every == 0
                    or global_step == total_steps
                )
                should_save = (
                    global_step == 1
                    or global_step % args.save_every == 0
                    or global_step == total_steps
                )
                if should_eval or should_save:
                    overlap = neighbor_overlap(
                        dense_scores.detach(),
                        sparse_scores.detach(),
                        k=args.neighbor_k,
                    )
                    source_counts_snapshot = dict(sorted(source_counts.items()))
                    source_beir = sum(
                        value
                        for source, value in source_counts_snapshot.items()
                        if source.startswith('beir')
                    )
                    source_neutral = sum(
                        value
                        for source, value in source_counts_snapshot.items()
                        if source.startswith('neutral')
                    )
                    metrics: dict[str, Any] = {
                        'elapsed_seconds': time.perf_counter() - started,
                        'epoch': epoch,
                        'event': 'train',
                        'examples': total_examples,
                        'loss': float(loss.detach().cpu()),
                        'loss_activation_l1': float(activation_l1.detach().cpu()),
                        'loss_cosine': float(cosine.detach().cpu()),
                        'loss_fanout': float(fanout.detach().cpu()),
                        'loss_neighborhood_kl': float(neighborhood_kl.detach().cpu()),
                        'loss_neighborhood_mse': float(neighborhood_mse.detach().cpu()),
                        'loss_reconstruction': float(reconstruction.detach().cpu()),
                        'mean_batch_df': float(batch_df.mean().detach().cpu()),
                        'mean_feature_k': float(encoded.k.detach().mean().cpu()),
                        'mode': mode,
                        'neighbor_overlap': overlap,
                        'source_beir': source_beir,
                        'source_counts': source_counts_snapshot,
                        'source_document': source_counts.get('document', 0),
                        'source_neutral': source_neutral,
                        'source_query': source_counts.get('query', 0),
                        'step': global_step,
                        'tau': tau,
                    }
                    metrics.update(coverage_metrics)
                    candidate_metrics = evaluate_candidate_bank(
                        candidate_eval,
                        retriever,
                        args=args,
                        device=device,
                    )
                    if candidate_metrics is not None:
                        metrics['candidate_eval'] = candidate_metrics
                    event_handle.write(json.dumps(metrics, sort_keys=True) + '\n')
                    event_handle.flush()
                    print(json.dumps(metrics, sort_keys=True), flush=True)
                    track_aim_metrics(
                        tracking_run,
                        flatten_numeric_metrics(metrics),
                        step=global_step,
                        context={'stage': 'stage_a'},
                    )
                    # Select checkpoints by the actual Stage A objective while
                    # still rewarding local dense-neighborhood preservation.
                    # A pure overlap metric can pick the random first batch,
                    # because batch-level top-k overlap is noisy before the
                    # autoencoder has learned a usable reconstruction.
                    selection_metric = (
                        overlap
                        - float(loss.detach().cpu())
                        - 0.1 * float(fanout.detach().cpu())
                    )
                    if candidate_metrics is not None:
                        candidate_model = candidate_metrics['all']['model']
                        selection_metric += float(candidate_model.get('mrr@10', 0.0))
                    if selection_metric > best_metric:
                        best_metric = selection_metric
                        best_event = metrics
                        torch.save(
                            make_checkpoint_payload(
                                args=args,
                                retriever=retriever,
                                event=metrics,
                                source_counts=source_counts,
                                activation_counts=activation_counts,
                                total_examples=total_examples,
                            ),
                            best_path,
                        )
                    if should_save:
                        torch.save(
                            make_checkpoint_payload(
                                args=args,
                                retriever=retriever,
                                event=metrics,
                                source_counts=source_counts,
                                activation_counts=activation_counts,
                                total_examples=total_examples,
                            ),
                            latest_path,
                        )
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
            summary = {
                'best_event': best_event,
                'best_metric': best_metric,
                'best_path': str(best_path),
                'elapsed_seconds': time.perf_counter() - started,
                'examples': total_examples,
                'latest_path': str(latest_path),
                'run_name': args.run_name,
                'source_counts': source_counts,
                'steps': global_step,
            }
            write_json(args.output_dir / 'bm25sae_stagea_summary.json', summary)
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        close_aim_run(tracking_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
