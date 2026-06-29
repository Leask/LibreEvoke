#!/usr/bin/env python3

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import json
import math
import random
from types import SimpleNamespace
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

from diffsae import AdaptiveTopKSAE, DifferentiableSparseRetriever, SparseDotConfig
from diffsae.losses import score_kl_distillation_loss, topk_recall_loss
from diffsae.sae import SAEEncodeOutput
from diffsae.scoring import sparse_dot_scores
from diffsae.topk import topk_mask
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
    parser.add_argument('--batch-size', type=int, default=384)
    parser.add_argument('--shuffle-buffer', type=int, default=8192)
    parser.add_argument('--query-repeat', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2.0e-4)
    parser.add_argument('--weight-reconstruction', type=float, default=1.0)
    parser.add_argument('--weight-cosine', type=float, default=0.25)
    parser.add_argument('--weight-neighborhood-kl', type=float, default=0.5)
    parser.add_argument('--weight-neighborhood-mse', type=float, default=0.1)
    parser.add_argument('--weight-activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--weight-fanout', type=float, default=0.05)
    parser.add_argument(
        '--weight-auxk-dead-latent',
        type=float,
        default=0.0,
        help=(
            'AuxK-style dead-latent residual reconstruction weight. Zero '
            'preserves historical Stage-A behavior.'
        ),
    )
    parser.add_argument('--auxk-dead-latent-k', type=int, default=512)
    parser.add_argument(
        '--auxk-dead-min-steps',
        type=int,
        default=0,
        help='Delay dead-latent AuxK until this many optimizer steps have run.',
    )
    parser.add_argument('--max-batch-df', type=float, default=0.08)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--tau-start', type=float, default=1.0)
    parser.add_argument('--tau-end', type=float, default=0.35)
    parser.add_argument('--straight-through-after-frac', type=float, default=0.8)
    parser.add_argument('--topk-impl', default='sigmoid')
    parser.add_argument('--topk-iters', type=int, default=32)
    parser.add_argument(
        '--amp-dtype',
        choices=('none', 'bf16', 'fp16'),
        default='none',
        help='Optional CUDA autocast dtype for faster Stage-A training.',
    )
    parser.add_argument(
        '--matmul-precision',
        choices=('highest', 'high', 'medium'),
        default='highest',
        help='Float32 matmul precision; high/medium enable TF32 on CUDA.',
    )
    parser.add_argument(
        '--optimizer-fused',
        choices=('off', 'auto', 'on'),
        default='off',
        help='Use fused AdamW on CUDA when available.',
    )
    parser.add_argument(
        '--torch-compile',
        choices=('off', 'on'),
        default='off',
        help='Compile the SAE training forward path with torch.compile.',
    )
    parser.add_argument(
        '--torch-compile-mode',
        choices=('default', 'reduce-overhead', 'max-autotune'),
        default='default',
        help='torch.compile mode when --torch-compile=on.',
    )
    parser.add_argument(
        '--torch-compile-scope',
        choices=('sae', 'stage_a_loss'),
        default='sae',
        help='Module scope to compile when --torch-compile=on.',
    )
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument(
        '--save-checkpoint-steps',
        default='',
        help=(
            'Comma-separated train steps at which to save additional opt-in '
            'checkpoints, e.g. 500,1000,1500. Empty by default.'
        ),
    )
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
    parser.add_argument(
        '--coverage-row-sampling',
        choices=('prefix', 'reservoir', 'stratified'),
        default='prefix',
        help=(
            'How to select rows when --coverage-max-rows truncates a '
            'candidate root. prefix preserves historical behavior; reservoir '
            'and stratified read the full candidate_rows.jsonl to avoid '
            'prefix-only coverage training.'
        ),
    )
    parser.add_argument(
        '--coverage-indexed-doc-bank',
        action='store_true',
        help=(
            'Store coverage doc embeddings as a unique-doc bank plus row '
            'indices instead of materializing [rows, candidates, dim].'
        ),
    )
    parser.add_argument(
        '--coverage-rotate-shards',
        type=int,
        default=1,
        help=(
            'Number of deterministic disjoint coverage shards to rotate '
            'through. Each shard applies --coverage-max-rows after sharding.'
        ),
    )
    parser.add_argument(
        '--coverage-rotate-every',
        type=int,
        default=0,
        help=(
            'Optimizer-step interval for rotating coverage shards. Zero keeps '
            'one shard loaded for the whole run.'
        ),
    )
    parser.add_argument('--coverage-batch-size', type=int, default=24)
    parser.add_argument(
        '--coverage-batch-sampling',
        choices=('random', 'family_balanced'),
        default='random',
        help=(
            'How to sample rows inside each coverage loss batch. random '
            'preserves historical behavior; family_balanced samples source '
            'families uniformly, then rows uniformly within each family.'
        ),
    )
    parser.add_argument('--coverage-every', type=int, default=4)
    parser.add_argument('--coverage-start-frac', type=float, default=0.05)
    parser.add_argument('--coverage-temperature', type=float, default=0.2)
    parser.add_argument('--coverage-distill-temperature', type=float, default=1.0)
    parser.add_argument(
        '--coverage-score-norm',
        choices=('raw', 'row_minmax', 'row_zscore'),
        default='raw',
        help='Score normalization for coverage CE/pairwise sparse-dot losses.',
    )
    parser.add_argument('--coverage-query-active-k', type=int, default=0)
    parser.add_argument('--coverage-doc-active-k', type=int, default=0)
    parser.add_argument('--weight-multiactive-wide-ce', type=float, default=0.0)
    parser.add_argument('--multiactive-wide-query-k', type=int, default=96)
    parser.add_argument('--multiactive-wide-doc-k', type=int, default=192)
    parser.add_argument('--weight-multiactive-narrow-ce', type=float, default=0.0)
    parser.add_argument('--multiactive-narrow-query-k', type=int, default=32)
    parser.add_argument('--multiactive-narrow-doc-k', type=int, default=48)
    parser.add_argument('--weight-coverage-recall', type=float, default=0.0)
    parser.add_argument('--weight-coverage-admission-noharm', type=float, default=0.0)
    parser.add_argument('--coverage-admission-k', type=int, default=100)
    parser.add_argument('--coverage-admission-margin', type=float, default=0.0)
    parser.add_argument(
        '--coverage-admission-source-rank-k',
        type=int,
        default=100,
        help=(
            'Only rows whose source positive_index is below this rank are '
            'eligible for admission no-harm. Zero means all rows.'
        ),
    )
    parser.add_argument('--weight-coverage-complement-ce', type=float, default=0.0)
    parser.add_argument('--weight-coverage-dense-kl', type=float, default=0.0)
    parser.add_argument('--weight-first-positive', type=float, default=0.0)
    parser.add_argument('--weight-coverage-old-pairwise', type=float, default=0.0)
    parser.add_argument('--first-positive-temperature', type=float, default=0.2)
    parser.add_argument('--first-positive-late-rank', type=int, default=20)
    parser.add_argument('--first-positive-late-multiplier', type=float, default=2.0)
    parser.add_argument('--coverage-pairwise-temperature', type=float, default=1.0)
    parser.add_argument(
        '--coverage-pairwise-old-only-only',
        action='store_true',
        help=(
            'Apply old-teacher pairwise loss only to rows flagged as '
            'old_only_positive_flag in teacher-v2 candidate rows.'
        ),
    )
    parser.add_argument('--coverage-old-only-multiplier', type=float, default=1.0)
    parser.add_argument('--coverage-bridge-heavy-multiplier', type=float, default=1.0)
    parser.add_argument('--coverage-bridge-loss-ratio-multiplier', type=float, default=0.0)
    parser.add_argument('--coverage-row-weight-max', type=float, default=8.0)
    parser.add_argument('--seed', type=int, default=1300)
    parser.add_argument('--device', default='auto')
    parser.add_argument(
        '--checkpoint-id',
        default='',
        help='Optional stable experiment/checkpoint identifier for Q0 lineage.',
    )
    parser.add_argument(
        '--lineage',
        default='fresh Stage-A only',
        help='Human-readable Q0 lineage label written to checkpoints/reports.',
    )
    parser.add_argument(
        '--experiment-stage',
        default='Q1-A',
        help='Stage label for Q0/Q1-A/Q1-B0/Q1-B report grouping.',
    )
    parser.add_argument(
        '--stage-a-objective',
        default='retrieval-native sparse pretraining',
        help='Short Stage-A objective description for lineage reports.',
    )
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
    parser.add_argument(
        '--override-resume-optimizer-lr',
        action='store_true',
        help=(
            'After loading the optimizer state from --resume-checkpoint, '
            'overwrite optimizer param-group learning rates with --lr. '
            'Use for controlled continuation sweeps that should preserve '
            'optimizer moments but test a smaller LR.'
        ),
    )
    parser.add_argument(
        '--no-resume-skip-batches',
        action='store_true',
        help=(
            'When resuming in a new output directory, keep the checkpoint '
            'global step but start reading training batches immediately '
            'instead of replay-skipping resume_global_step batches.'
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


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == 'none':
        return None
    if device.type != 'cuda':
        print(
            f'AMP disabled because device is {device.type}, not cuda',
            flush=True,
        )
        return None
    if name == 'bf16':
        return torch.bfloat16
    if name == 'fp16':
        return torch.float16
    raise ValueError(f'unknown amp dtype: {name}')


def configure_matmul_precision(value: str, device: torch.device) -> None:
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision(value)
    if device.type == 'cuda':
        allow_tf32 = value in {'high', 'medium'}
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32


def make_adamw(
    parameters: Iterable[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    fused_policy: str,
    device: torch.device,
) -> torch.optim.Optimizer:
    if fused_policy == 'off':
        return torch.optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=weight_decay,
        )
    use_fused = device.type == 'cuda'
    if fused_policy == 'on' and not use_fused:
        raise ValueError('fused AdamW requires CUDA')
    if use_fused:
        try:
            return torch.optim.AdamW(
                parameters,
                lr=lr,
                weight_decay=weight_decay,
                fused=True,
            )
        except TypeError:
            if fused_policy == 'on':
                raise
        except RuntimeError:
            if fused_policy == 'on':
                raise
    return torch.optim.AdamW(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
    )


def maybe_compile_module(
    module: torch.nn.Module,
    *,
    compile_policy: str,
    compile_mode: str,
    device: torch.device,
) -> torch.nn.Module:
    if compile_policy == 'off':
        return module
    if device.type != 'cuda':
        print(
            f'torch.compile disabled because device is {device.type}, not cuda',
            flush=True,
        )
        return module
    if not hasattr(torch, 'compile'):
        raise RuntimeError('torch.compile is unavailable in this PyTorch build')
    mode_arg = None if compile_mode == 'default' else compile_mode
    return torch.compile(
        module,
        mode=mode_arg,
        fullgraph=False,
        dynamic=False,
    )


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
    return InputSpec(
        path=Path(parts[0]).expanduser(),
        source=source,
        repeats=repeats,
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
        active.append(
            {
                'iterator': iter(
                    read_embedding_rows(
                        spec.path,
                        source=spec.source,
                        max_rows=0,
                    ),
                ),
                'remaining_repeats': spec.repeats,
                'spec': spec,
            },
        )
    seen = 0
    while active:
        total = sum(
            float(item['remaining_repeats'])
            for item in active
        )
        choice = rng.random() * total
        upto = 0.0
        index = 0
        for index, item in enumerate(active):
            upto += float(item['remaining_repeats'])
            if choice <= upto:
                break
        item = active[index]
        try:
            yield next(item['iterator'])  # type: ignore[arg-type]
            seen += 1
            if max_rows > 0 and seen >= max_rows:
                return
        except StopIteration:
            remaining = int(item['remaining_repeats']) - 1
            if remaining <= 0:
                active.pop(index)
                continue
            spec = item['spec']
            item['remaining_repeats'] = remaining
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


class StageAForwardLoss(torch.nn.Module):
    def __init__(
        self,
        *,
        sae: torch.nn.Module,
        topk_impl: str,
        topk_iters: int,
        teacher_temperature: float,
        student_temperature: float,
        max_batch_df: float,
        weight_reconstruction: float,
        weight_cosine: float,
        weight_neighborhood_kl: float,
        weight_neighborhood_mse: float,
        weight_activation_l1: float,
        weight_fanout: float,
        weight_auxk_dead_latent: float,
        auxk_dead_latent_k: int,
    ) -> None:
        super().__init__()
        self.sae = sae
        self.topk_impl = topk_impl
        self.topk_iters = int(topk_iters)
        self.teacher_temperature = float(teacher_temperature)
        self.student_temperature = float(student_temperature)
        self.max_batch_df = float(max_batch_df)
        self.weight_reconstruction = float(weight_reconstruction)
        self.weight_cosine = float(weight_cosine)
        self.weight_neighborhood_kl = float(weight_neighborhood_kl)
        self.weight_neighborhood_mse = float(weight_neighborhood_mse)
        self.weight_activation_l1 = float(weight_activation_l1)
        self.weight_fanout = float(weight_fanout)
        self.weight_auxk_dead_latent = float(weight_auxk_dead_latent)
        self.auxk_dead_latent_k = int(auxk_dead_latent_k)

    def dead_latent_aux_loss(
        self,
        *,
        x: torch.Tensor,
        recon: torch.Tensor,
        activations: torch.Tensor,
        dead_latent_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        zero = activations.sum() * 0.0
        if self.weight_auxk_dead_latent == 0.0:
            return zero
        if dead_latent_mask is None:
            return zero
        dead_latent_mask = dead_latent_mask.to(
            device=activations.device,
            dtype=torch.bool,
        )
        dead_count = int(dead_latent_mask.sum().detach().cpu())
        if dead_count <= 0:
            return zero
        k = min(max(1, self.auxk_dead_latent_k), dead_count)
        dead_activations = activations.masked_fill(
            ~dead_latent_mask.unsqueeze(0),
            0.0,
        )
        values, indices = dead_activations.topk(k=k, dim=-1)
        aux_z = torch.zeros_like(activations)
        aux_z.scatter_(dim=-1, index=indices, src=values)
        decoder = getattr(self.sae, 'decoder', None)
        if decoder is None and hasattr(self.sae, '_orig_mod'):
            decoder = getattr(self.sae._orig_mod, 'decoder', None)
        if decoder is None:
            aux_recon = self.sae.reconstruct(aux_z)
            bias = getattr(getattr(self.sae, 'decoder', None), 'bias', None)
            if bias is not None:
                aux_recon = aux_recon - bias
        else:
            aux_recon = F.linear(aux_z, decoder.weight, None)
        residual = (x - recon).detach()
        return F.mse_loss(aux_recon, residual)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mode: str,
        tau: torch.Tensor | float,
        dead_latent_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        recon, encoded = self.sae(
            x,
            mode=mode,
            tau=tau,
            topk_impl=self.topk_impl,
            topk_iters=self.topk_iters,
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
            teacher_temperature=self.teacher_temperature,
            student_temperature=self.student_temperature,
        )
        reconstruction = F.mse_loss(recon, x)
        cosine = (1.0 - F.cosine_similarity(recon, x, dim=-1)).mean()
        activation_l1 = z.abs().mean()
        batch_df = encoded.mask.float().mean(dim=0)
        fanout = F.relu(batch_df - self.max_batch_df).pow(2).mean()
        auxk_dead = self.dead_latent_aux_loss(
            x=x,
            recon=recon,
            activations=encoded.activations,
            dead_latent_mask=dead_latent_mask,
        )
        loss = (
            self.weight_reconstruction * reconstruction
            + self.weight_cosine * cosine
            + self.weight_neighborhood_kl * neighborhood_kl
            + self.weight_neighborhood_mse * neighborhood_mse
            + self.weight_activation_l1 * activation_l1
            + self.weight_fanout * fanout
            + self.weight_auxk_dead_latent * auxk_dead
        )
        return (
            loss,
            reconstruction,
            cosine,
            neighborhood_kl,
            neighborhood_mse,
            activation_l1,
            fanout,
            auxk_dead,
            batch_df,
            encoded.k,
            z,
            dense_scores,
            sparse_scores,
        )


def row_minmax(scores: torch.Tensor) -> torch.Tensor:
    lo = scores.amin(dim=-1, keepdim=True)
    hi = scores.amax(dim=-1, keepdim=True)
    return (scores - lo) / (hi - lo).clamp_min(1.0e-8)


def row_zscore(scores: torch.Tensor) -> torch.Tensor:
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False)
    return (scores - mean) / std.clamp_min(1.0e-6)


def normalize_row_scores(scores: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == 'raw':
        return scores
    if mode == 'row_minmax':
        return row_minmax(scores)
    if mode == 'row_zscore':
        return row_zscore(scores)
    raise ValueError(f'unsupported score normalization: {mode}')


def optional_positive_int(value: int) -> int | None:
    value = int(value)
    return value if value > 0 else None


def sample_coverage_positions(
    bank: Any,
    *,
    batch_size: int,
    mode: str,
) -> torch.Tensor:
    if mode == 'random':
        return torch.randint(
            0,
            bank.kept_rows,
            (batch_size,),
            dtype=torch.long,
        )
    if mode != 'family_balanced':
        raise ValueError(f'unsupported coverage batch sampling: {mode}')
    cached_buckets = getattr(bank, '_ii42_family_balanced_buckets', None)
    if cached_buckets is None:
        buckets: dict[str, list[int]] = {}
        for index, family in enumerate(bank.source_families):
            buckets.setdefault(str(family or 'unknown'), []).append(index)
        cached_buckets = [
            torch.tensor(rows, dtype=torch.long)
            for _family, rows in sorted(buckets.items())
            if rows
        ]
        setattr(bank, '_ii42_family_balanced_buckets', cached_buckets)
    if not cached_buckets:
        return torch.randint(
            0,
            bank.kept_rows,
            (batch_size,),
            dtype=torch.long,
        )
    sampled: list[int] = []
    family_indices = torch.randint(0, len(cached_buckets), (batch_size,))
    for _ in range(batch_size):
        rows = cached_buckets[int(family_indices[_].item())]
        sampled.append(int(rows[torch.randint(0, rows.numel(), ()).item()].item()))
    return torch.tensor(sampled, dtype=torch.long)


def coverage_batch_family_unique_count(
    bank: Any,
    positions: torch.Tensor,
) -> int:
    return len(
        {
            str(bank.source_families[int(index)])
            for index in positions.detach().cpu().tolist()
        },
    )


def retriever_supports_active_k_override(
    retriever: DifferentiableSparseRetriever,
) -> bool:
    target = getattr(retriever, '_orig_mod', retriever)
    cached = getattr(target, '_ii42_supports_active_k_override', None)
    if cached is not None:
        return bool(cached)
    params = inspect.signature(target.forward).parameters
    supported = (
        'query_active_k_override' in params
        and 'doc_active_k_override' in params
    )
    setattr(target, '_ii42_supports_active_k_override', supported)
    return supported


def call_retriever(
    retriever: DifferentiableSparseRetriever,
    *,
    query_emb: torch.Tensor,
    doc_embs: torch.Tensor,
    feature_mode: str,
    retrieval_mode: str,
    tau_features: torch.Tensor | float = 1.0,
    tau_docs: torch.Tensor | float = 1.0,
    query_active_k_override: int | None = None,
    doc_active_k_override: int | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        'query_emb': query_emb,
        'doc_embs': doc_embs,
        'feature_mode': feature_mode,
        'retrieval_mode': retrieval_mode,
        'tau_features': tau_features,
        'tau_docs': tau_docs,
    }
    if query_active_k_override is not None or doc_active_k_override is not None:
        if retriever_supports_active_k_override(retriever):
            kwargs['query_active_k_override'] = query_active_k_override
            kwargs['doc_active_k_override'] = doc_active_k_override
            return retriever(**kwargs)
        return call_retriever_active_k_fallback(
            retriever,
            query_emb=query_emb,
            doc_embs=doc_embs,
            feature_mode=feature_mode,
            retrieval_mode=retrieval_mode,
            tau_features=tau_features,
            tau_docs=tau_docs,
            query_active_k_override=query_active_k_override,
            doc_active_k_override=doc_active_k_override,
        )
    return retriever(**kwargs)


def encode_with_fixed_k(
    sae: AdaptiveTopKSAE,
    x: torch.Tensor,
    *,
    active_k: int | None,
    mode: str,
    tau: torch.Tensor | float,
) -> SAEEncodeOutput:
    old_fixed_k = sae.fixed_k
    if active_k is not None:
        sae.fixed_k = int(active_k)
    try:
        return sae.encode(x, mode=mode, tau=tau)
    finally:
        sae.fixed_k = old_fixed_k


def call_retriever_active_k_fallback(
    retriever: DifferentiableSparseRetriever,
    *,
    query_emb: torch.Tensor,
    doc_embs: torch.Tensor,
    feature_mode: str,
    retrieval_mode: str,
    tau_features: torch.Tensor | float,
    tau_docs: torch.Tensor | float,
    query_active_k_override: int | None,
    doc_active_k_override: int | None,
) -> Any:
    if query_emb.ndim == 1:
        query_emb = query_emb.unsqueeze(0)
    if doc_embs.ndim == 2:
        doc_embs = doc_embs.unsqueeze(0).expand(query_emb.size(0), -1, -1)
    if doc_embs.ndim != 3:
        raise ValueError('doc_embs must be [B, C, D] or [C, D]')
    if query_emb.size(0) != doc_embs.size(0):
        raise ValueError('query_emb and doc_embs must have the same batch size')

    batch, candidates, dim = doc_embs.shape
    query = encode_with_fixed_k(
        retriever.query_sae,
        query_emb,
        active_k=query_active_k_override,
        mode=feature_mode,
        tau=tau_features,
    )
    flat_docs = doc_embs.reshape(batch * candidates, dim)
    flat_doc_output = encode_with_fixed_k(
        retriever.doc_sae,
        flat_docs,
        active_k=doc_active_k_override,
        mode=feature_mode,
        tau=tau_features,
    )
    docs = SAEEncodeOutput(
        z=flat_doc_output.z.reshape(batch, candidates, -1),
        activations=flat_doc_output.activations.reshape(batch, candidates, -1),
        preactivations=flat_doc_output.preactivations.reshape(batch, candidates, -1),
        mask=flat_doc_output.mask.reshape(batch, candidates, -1),
        k=flat_doc_output.k.reshape(batch, candidates),
    )
    scores = sparse_dot_scores(query.z, docs.z, retriever.scoring)
    retrieval_mask = topk_mask(
        scores,
        retriever.retrieval_k,
        mode=retrieval_mode,
        tau=tau_docs,
        impl=retriever.retrieval_topk_impl,
    )
    weights = retriever._document_weights(scores, retrieval_mask)
    return SimpleNamespace(
        scores=scores,
        retrieval_mask=retrieval_mask,
        weights=weights,
        query=query,
        docs=docs,
    )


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


def coverage_admission_noharm_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    positive_index: torch.Tensor,
    teacher_row_weights: torch.Tensor,
    *,
    admission_k: int,
    margin: float,
    source_rank_k: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    zero = scores.sum() * 0.0
    candidate_count = int(scores.shape[-1])
    admission_k = min(max(1, int(admission_k)), candidate_count)
    source_rank_k = int(source_rank_k)
    eligible = labels.sum(dim=-1) > 0.0
    if source_rank_k > 0:
        eligible = eligible & (positive_index < source_rank_k)
    eligible_count = int(eligible.detach().sum().cpu())
    if eligible_count <= 0:
        return zero, {
            'mean_coverage_admission_rows': float(scores.shape[0]),
            'mean_coverage_admission_eligible': 0.0,
            'mean_coverage_admission_margin': 0.0,
        }

    negative_scores = scores.masked_fill(labels > 0.0, float('-inf'))
    boundary = negative_scores.topk(k=admission_k, dim=-1).values[:, -1]
    pos_score = scores.masked_fill(labels <= 0.0, float('-inf')).amax(dim=-1)
    raw_margin = boundary + float(margin) - pos_score
    per_row = F.relu(raw_margin)
    weights = teacher_row_weights * eligible.to(dtype=teacher_row_weights.dtype)
    loss = (per_row * weights).sum() / weights.sum().clamp_min(1.0)
    eligible_margin = raw_margin[eligible]
    finite_margin = eligible_margin[torch.isfinite(eligible_margin)]
    mean_margin = (
        float(finite_margin.detach().mean().cpu())
        if finite_margin.numel() > 0
        else 0.0
    )
    return loss, {
        'mean_coverage_admission_rows': float(scores.shape[0]),
        'mean_coverage_admission_eligible': float(
            eligible.float().detach().mean().cpu(),
        ),
        'mean_coverage_admission_margin': mean_margin,
    }


def teacher_v2_row_weight(
    bank: Any,
    positions: torch.Tensor,
    *,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    row_weights = bank.row_weights[positions].to(device=device, dtype=dtype)
    old_only = bank.old_only_positive_flags[positions].to(device=device, dtype=dtype)
    bridge_heavy = bank.bridge_heavy_flags[positions].to(device=device, dtype=dtype)
    bridge_loss_ratio = bank.bridge_score_loss_ratios[positions].to(
        device=device,
        dtype=dtype,
    )
    multiplier = (
        1.0
        + max(0.0, float(args.coverage_old_only_multiplier) - 1.0) * old_only
        + max(0.0, float(args.coverage_bridge_heavy_multiplier) - 1.0)
        * bridge_heavy
        + max(0.0, float(args.coverage_bridge_loss_ratio_multiplier))
        * bridge_loss_ratio.clamp_min(0.0)
    )
    weight = row_weights * multiplier
    if float(args.coverage_row_weight_max) > 0.0:
        weight = weight.clamp_max(float(args.coverage_row_weight_max))
    return weight


def teacher_pairwise_preference_loss(
    scores: torch.Tensor,
    pair_positive_index: torch.Tensor,
    pair_negative_index: torch.Tensor,
    pair_mask: torch.Tensor,
    row_weight: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError('--coverage-pairwise-temperature must be positive')
    pair_mask = pair_mask.to(device=scores.device, dtype=scores.dtype)
    if float(pair_mask.sum().detach().cpu()) <= 0.0:
        return scores.new_zeros(())
    positive_scores = scores.gather(
        1,
        pair_positive_index.to(device=scores.device, dtype=torch.long),
    )
    negative_scores = scores.gather(
        1,
        pair_negative_index.to(device=scores.device, dtype=torch.long),
    )
    pair_loss = F.softplus(-(positive_scores - negative_scores) / temperature)
    weights = pair_mask * row_weight.to(device=scores.device, dtype=scores.dtype).unsqueeze(1)
    return (pair_loss * weights).sum() / weights.sum().clamp_min(1.0)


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


def parse_checkpoint_steps(raw: str) -> set[int]:
    steps: set[int] = set()
    if not raw:
        return steps
    for chunk in raw.split(','):
        value = chunk.strip()
        if not value:
            continue
        try:
            step = int(value)
        except ValueError as exc:
            raise ValueError(
                f'--save-checkpoint-steps must contain integers: {raw!r}',
            ) from exc
        if step <= 0:
            raise ValueError(
                f'--save-checkpoint-steps must be positive: {raw!r}',
            )
        steps.add(step)
    return steps


def stage_a_q1_protocol(
    *,
    args: argparse.Namespace,
    source_counts: dict[str, int],
    total_examples: int,
    global_step: int,
) -> dict[str, Any]:
    checkpoint_id = str(args.checkpoint_id or args.run_name)
    has_coverage = args.coverage_train_root is not None and (
        args.weight_coverage_recall > 0.0
        or args.weight_coverage_complement_ce > 0.0
        or args.weight_coverage_dense_kl > 0.0
        or args.weight_first_positive > 0.0
        or args.weight_coverage_admission_noharm > 0.0
        or args.weight_coverage_old_pairwise > 0.0
        or args.weight_multiactive_wide_ce > 0.0
        or args.weight_multiactive_narrow_ce > 0.0
    )
    return {
        'candidate_k': None,
        'checkpoint_id': checkpoint_id,
        'directly_comparable_to_simple_c6': False,
        'effective_stage_b_steps': 0,
        'effective_supervised_rows': 0,
        'experiment_stage': str(args.experiment_stage),
        'init_checkpoint': (
            str(args.resume_checkpoint)
            if args.resume_checkpoint is not None
            else None
        ),
        'lineage': str(args.lineage),
        'loss_recipe': {
            'coverage_enabled': bool(has_coverage),
            'weight_activation_l1': float(args.weight_activation_l1),
            'weight_cosine': float(args.weight_cosine),
            'weight_coverage_complement_ce': float(
                args.weight_coverage_complement_ce,
            ),
            'weight_coverage_dense_kl': float(args.weight_coverage_dense_kl),
            'weight_coverage_admission_noharm': float(
                args.weight_coverage_admission_noharm,
            ),
            'coverage_admission_k': int(args.coverage_admission_k),
            'coverage_admission_margin': float(args.coverage_admission_margin),
            'coverage_admission_source_rank_k': int(
                args.coverage_admission_source_rank_k,
            ),
            'weight_coverage_old_pairwise': float(
                args.weight_coverage_old_pairwise,
            ),
            'weight_coverage_recall': float(args.weight_coverage_recall),
            'coverage_old_only_multiplier': float(
                args.coverage_old_only_multiplier,
            ),
            'coverage_bridge_heavy_multiplier': float(
                args.coverage_bridge_heavy_multiplier,
            ),
            'coverage_bridge_loss_ratio_multiplier': float(
                args.coverage_bridge_loss_ratio_multiplier,
            ),
            'coverage_pairwise_old_only_only': bool(
                args.coverage_pairwise_old_only_only,
            ),
            'coverage_query_active_k': optional_positive_int(
                args.coverage_query_active_k,
            ),
            'coverage_doc_active_k': optional_positive_int(
                args.coverage_doc_active_k,
            ),
            'coverage_indexed_doc_bank': bool(args.coverage_indexed_doc_bank),
            'coverage_max_rows': int(args.coverage_max_rows),
            'coverage_rotate_every': int(args.coverage_rotate_every),
            'coverage_rotate_shards': int(args.coverage_rotate_shards),
            'coverage_batch_sampling': str(args.coverage_batch_sampling),
            'coverage_row_sampling': str(args.coverage_row_sampling),
            'coverage_score_norm': str(args.coverage_score_norm),
            'multiactive_wide': {
                'weight': float(args.weight_multiactive_wide_ce),
                'query_active_k': int(args.multiactive_wide_query_k),
                'doc_active_k': int(args.multiactive_wide_doc_k),
            },
            'multiactive_narrow': {
                'weight': float(args.weight_multiactive_narrow_ce),
                'query_active_k': int(args.multiactive_narrow_query_k),
                'doc_active_k': int(args.multiactive_narrow_doc_k),
            },
            'weight_fanout': float(args.weight_fanout),
            'weight_first_positive': float(args.weight_first_positive),
            'weight_neighborhood_kl': float(args.weight_neighborhood_kl),
            'weight_neighborhood_mse': float(args.weight_neighborhood_mse),
            'weight_reconstruction': float(args.weight_reconstruction),
        },
        'pretrain_samples': int(total_examples),
        'pretrain_steps': int(global_step),
        'scorer_profile': 'stage_a_sparse_geometry',
        'selection_metric': (
            'legacy best: neighbor_overlap - loss - 0.1 * fanout '
            '+ optional_candidate_mrr@10; explicit candidate-best checkpoints '
            'are saved separately when candidate eval is enabled'
        ),
        'source_counts': dict(sorted(source_counts.items())),
        'stage': str(args.experiment_stage),
        'stage_a_objective': str(args.stage_a_objective),
        'stage_b_rows': None,
        'stage_b_steps': 0,
        'total_optimizer_updates': int(global_step),
        'total_seen_positives': None,
        'total_seen_query_doc_pairs': None,
    }


def make_checkpoint_payload(
    *,
    args: argparse.Namespace,
    retriever: DifferentiableSparseRetriever,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    event: dict[str, Any],
    source_counts: dict[str, int],
    activation_counts: torch.Tensor,
    total_examples: int,
    global_step: int,
    best_metric: float,
    best_candidate_scores: dict[str, float] | None = None,
    best_candidate_events: dict[str, dict[str, Any]] | None = None,
    best_candidate_paths: dict[str, str] | None = None,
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
            'checkpoint_id': str(args.checkpoint_id or args.run_name),
            'd_model': 1024,
            'experiment_stage': str(args.experiment_stage),
            'lineage': str(args.lineage),
            'model_family': 'bm25sae',
            'stage': 'stage_a_full_corpus_diffsae_pretrain',
            'stage_a_objective': str(args.stage_a_objective),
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
        'best_metric': float(best_metric),
        'best_candidate_events': best_candidate_events or {},
        'best_candidate_paths': best_candidate_paths or {},
        'best_candidate_scores': best_candidate_scores or {},
        'config': config,
        'global_step': int(global_step),
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'q1_protocol': stage_a_q1_protocol(
            args=args,
            source_counts=source_counts,
            total_examples=total_examples,
            global_step=global_step,
        ),
        'scaler': scaler.state_dict() if scaler is not None else None,
        'model': retriever.state_dict(),
        'source_counts': dict(source_counts),
        'total_examples': int(total_examples),
        'activation_counts': activation_counts.detach().cpu(),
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
        'activation_counts': checkpoint.get('activation_counts'),
        'best_event': checkpoint.get('best_event'),
        'best_metric': checkpoint.get('best_metric'),
        'config': checkpoint.get('config'),
        'global_step': checkpoint.get('global_step'),
        'optimizer': checkpoint.get('optimizer'),
        'path': str(checkpoint_path),
        'scaler': checkpoint.get('scaler'),
        'source_counts': checkpoint.get('source_counts'),
        'total_examples': checkpoint.get('total_examples'),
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


@dataclass
class CoverageBankLoader:
    root: Path
    candidate_k: int
    max_rows: int
    seed: int
    row_sampling: str
    materialize_doc_embeddings: bool
    rotate_shards: int
    rotate_every: int
    active_shard: int = -1
    active_bank: Any | None = None

    def shard_for_step(self, global_step: int) -> int:
        if self.rotate_shards <= 1 or self.rotate_every <= 0:
            return 0
        return ((max(1, int(global_step)) - 1) // self.rotate_every) % self.rotate_shards

    def bank_for_step(self, global_step: int) -> Any:
        shard = self.shard_for_step(global_step)
        if self.active_bank is not None and self.active_shard == shard:
            return self.active_bank
        from research_sae_m109_diffsae_aligned_train import load_candidate_bank

        self.active_bank = load_candidate_bank(
            self.root,
            name=f'coverage_train_shard{shard}',
            candidate_k=self.candidate_k,
            max_rows=self.max_rows,
            seed=self.seed + shard,
            materialize_doc_embeddings=self.materialize_doc_embeddings,
            row_sampling=self.row_sampling,
            sample_shard_index=shard,
            sample_shard_count=max(1, self.rotate_shards),
        )
        self.active_shard = shard
        return self.active_bank


def load_coverage_train(args: argparse.Namespace) -> CoverageBankLoader | None:
    if args.coverage_train_root is None:
        return None
    return CoverageBankLoader(
        root=args.coverage_train_root,
        candidate_k=int(args.coverage_candidate_k),
        max_rows=int(args.coverage_max_rows),
        seed=int(args.seed) + 11,
        row_sampling=str(args.coverage_row_sampling),
        materialize_doc_embeddings=not bool(args.coverage_indexed_doc_bank),
        rotate_shards=max(1, int(args.coverage_rotate_shards)),
        rotate_every=max(0, int(args.coverage_rotate_every)),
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
    positions = sample_coverage_positions(
        bank,
        batch_size=int(args.coverage_batch_size),
        mode=str(args.coverage_batch_sampling),
    )
    query = bank.query_embeddings[positions].to(device)
    docs = bank.doc_embeddings[positions].to(device)
    labels = bank.labels[positions].to(device)
    dense_scores = bank.dense_scores[positions].to(device)
    bm25_scores = bank.bm25_scores[positions].to(device)
    positive_index = bank.positive_index[positions].to(device)
    query_active_k = optional_positive_int(args.coverage_query_active_k)
    doc_active_k = optional_positive_int(args.coverage_doc_active_k)
    out = call_retriever(
        retriever,
        query_emb=query,
        doc_embs=docs,
        feature_mode=mode,
        retrieval_mode=mode,
        tau_features=tau,
        tau_docs=tau,
        query_active_k_override=query_active_k,
        doc_active_k_override=doc_active_k,
    )
    teacher_row_weights = teacher_v2_row_weight(
        bank,
        positions,
        args=args,
        device=device,
        dtype=out.scores.dtype,
    )
    coverage_scores = normalize_row_scores(
        out.scores,
        str(args.coverage_score_norm),
    )
    bm25_norm = row_minmax(bm25_scores)
    positive_bm25 = (bm25_norm * labels).amax(dim=-1).clamp(0.0, 1.0)
    complement_weight = (1.0 - positive_bm25) * teacher_row_weights
    recall = topk_recall_loss(out.retrieval_mask, labels)
    complement = positive_weighted_multi_ce(
        coverage_scores,
        labels,
        complement_weight,
        temperature=args.coverage_temperature,
    )
    dense_kl = score_kl_distillation_loss(
        out.scores,
        dense_scores,
        temperature=args.coverage_distill_temperature,
    )
    late_positive = (
        positive_index >= max(1, int(args.first_positive_late_rank))
    ).to(dtype=out.scores.dtype)
    first_positive_weight = teacher_row_weights * (
        1.0
        + max(0.0, float(args.first_positive_late_multiplier) - 1.0)
        * late_positive
    )
    first_positive = positive_weighted_multi_ce(
        coverage_scores,
        labels,
        first_positive_weight,
        temperature=args.first_positive_temperature,
    )
    admission_noharm, admission_metrics = coverage_admission_noharm_loss(
        coverage_scores,
        labels,
        positive_index,
        teacher_row_weights,
        admission_k=int(args.coverage_admission_k),
        margin=float(args.coverage_admission_margin),
        source_rank_k=int(args.coverage_admission_source_rank_k),
    )
    zero = out.scores.sum() * 0.0
    wide_ce = zero
    if float(args.weight_multiactive_wide_ce) != 0.0:
        wide_out = call_retriever(
            retriever,
            query_emb=query,
            doc_embs=docs,
            feature_mode=mode,
            retrieval_mode=mode,
            tau_features=tau,
            tau_docs=tau,
            query_active_k_override=int(args.multiactive_wide_query_k),
            doc_active_k_override=int(args.multiactive_wide_doc_k),
        )
        wide_ce = positive_weighted_multi_ce(
            normalize_row_scores(wide_out.scores, str(args.coverage_score_norm)),
            labels,
            first_positive_weight,
            temperature=args.first_positive_temperature,
        )
    narrow_ce = zero
    if float(args.weight_multiactive_narrow_ce) != 0.0:
        narrow_out = call_retriever(
            retriever,
            query_emb=query,
            doc_embs=docs,
            feature_mode=mode,
            retrieval_mode=mode,
            tau_features=tau,
            tau_docs=tau,
            query_active_k_override=int(args.multiactive_narrow_query_k),
            doc_active_k_override=int(args.multiactive_narrow_doc_k),
        )
        narrow_ce = positive_weighted_multi_ce(
            normalize_row_scores(narrow_out.scores, str(args.coverage_score_norm)),
            labels,
            first_positive_weight,
            temperature=args.first_positive_temperature,
        )
    old_only = bank.old_only_positive_flags[positions].to(
        device=device,
        dtype=out.scores.dtype,
    )
    bridge_heavy = bank.bridge_heavy_flags[positions].to(device)
    bridge_loss_ratio = bank.bridge_score_loss_ratios[positions].to(device)
    pairwise_row_weights = teacher_row_weights
    if args.coverage_pairwise_old_only_only:
        pairwise_row_weights = pairwise_row_weights * old_only
    old_pairwise = teacher_pairwise_preference_loss(
        coverage_scores,
        bank.teacher_pair_positive_index[positions],
        bank.teacher_pair_negative_index[positions],
        bank.teacher_pair_mask[positions],
        pairwise_row_weights,
        temperature=args.coverage_pairwise_temperature,
    )
    pair_count = bank.teacher_pair_mask[positions].to(device).sum(dim=1)
    loss = (
        args.weight_coverage_recall * recall
        + args.weight_coverage_complement_ce * complement
        + args.weight_coverage_dense_kl * dense_kl
        + args.weight_first_positive * first_positive
        + args.weight_coverage_admission_noharm * admission_noharm
        + args.weight_coverage_old_pairwise * old_pairwise
        + args.weight_multiactive_wide_ce * wide_ce
        + args.weight_multiactive_narrow_ce * narrow_ce
    )
    metrics = {
        'loss_coverage': float(loss.detach().cpu()),
        'loss_coverage_complement_ce': float(complement.detach().cpu()),
        'loss_coverage_dense_kl': float(dense_kl.detach().cpu()),
        'loss_first_positive': float(first_positive.detach().cpu()),
        'loss_coverage_admission_noharm': float(admission_noharm.detach().cpu()),
        'coverage_admission_k': int(args.coverage_admission_k),
        'coverage_admission_source_rank_k': int(
            args.coverage_admission_source_rank_k,
        ),
        'coverage_admission_margin': float(args.coverage_admission_margin),
        'loss_multiactive_wide_ce': float(wide_ce.detach().cpu()),
        'loss_multiactive_narrow_ce': float(narrow_ce.detach().cpu()),
        'loss_coverage_old_pairwise': float(old_pairwise.detach().cpu()),
        'loss_coverage_recall': float(recall.detach().cpu()),
        'coverage_batch_sampling': (
            1.0 if str(args.coverage_batch_sampling) == 'family_balanced' else 0.0
        ),
        'coverage_sampled_family_unique_count': float(
            coverage_batch_family_unique_count(bank, positions),
        ),
        'coverage_score_norm': str(args.coverage_score_norm),
        'coverage_query_active_k': query_active_k or 0,
        'coverage_doc_active_k': doc_active_k or 0,
        'multiactive_wide_query_k': int(args.multiactive_wide_query_k),
        'multiactive_wide_doc_k': int(args.multiactive_wide_doc_k),
        'multiactive_narrow_query_k': int(args.multiactive_narrow_query_k),
        'multiactive_narrow_doc_k': int(args.multiactive_narrow_doc_k),
        'mean_coverage_complement_weight': float(
            complement_weight.detach().mean().cpu(),
        ),
        'mean_coverage_teacher_v2_row_weight': float(
            teacher_row_weights.detach().mean().cpu(),
        ),
        'mean_coverage_pairwise_row_weight': float(
            pairwise_row_weights.detach().mean().cpu(),
        ),
        'mean_first_positive_late': float(late_positive.detach().mean().cpu()),
        'mean_first_positive_weight': float(
            first_positive_weight.detach().mean().cpu(),
        ),
        'mean_teacher_v2_bridge_heavy': float(bridge_heavy.float().mean().detach().cpu()),
        'mean_teacher_v2_bridge_loss_ratio': float(
            bridge_loss_ratio.float().mean().detach().cpu(),
        ),
        'mean_teacher_v2_old_only': float(old_only.float().mean().detach().cpu()),
        'mean_teacher_v2_pair_count': float(pair_count.float().mean().detach().cpu()),
    }
    metrics.update(admission_metrics)
    return loss, metrics


def main() -> int:
    args = parse_args()
    if not (
        str(args.run_name).startswith('bm25sae-')
        or str(args.run_name).startswith('ii42-')
    ):
        raise ValueError('M130 mainline run names must start with bm25sae- or ii42-')

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(str(args.device))
    configure_matmul_precision(str(args.matmul_precision), device)
    amp_dtype = resolve_amp_dtype(str(args.amp_dtype), device)
    amp_enabled = amp_dtype is not None
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_dtype == torch.float16 and device.type == 'cuda',
    )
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
    compile_scope = str(args.torch_compile_scope)
    sae_for_loss: torch.nn.Module = (
        maybe_compile_module(
            sae,
            compile_policy=str(args.torch_compile),
            compile_mode=str(args.torch_compile_mode),
            device=device,
        )
        if compile_scope == 'sae'
        else sae
    )
    stage_a_forward = StageAForwardLoss(
        sae=sae_for_loss,
        topk_impl=str(args.topk_impl),
        topk_iters=int(args.topk_iters),
        teacher_temperature=float(args.teacher_temperature),
        student_temperature=float(args.student_temperature),
        max_batch_df=float(args.max_batch_df),
        weight_reconstruction=float(args.weight_reconstruction),
        weight_cosine=float(args.weight_cosine),
        weight_neighborhood_kl=float(args.weight_neighborhood_kl),
        weight_neighborhood_mse=float(args.weight_neighborhood_mse),
        weight_activation_l1=float(args.weight_activation_l1),
        weight_fanout=float(args.weight_fanout),
        weight_auxk_dead_latent=float(args.weight_auxk_dead_latent),
        auxk_dead_latent_k=int(args.auxk_dead_latent_k),
    )
    stage_a_forward_for_train = (
        maybe_compile_module(
            stage_a_forward,
            compile_policy=str(args.torch_compile),
            compile_mode=str(args.torch_compile_mode),
            device=device,
        )
        if compile_scope == 'stage_a_loss'
        else stage_a_forward
    )
    optimizer = make_adamw(
        retriever.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
        fused_policy=str(args.optimizer_fused),
        device=device,
    )
    if resume_info is not None and resume_info.get('optimizer') is not None:
        optimizer.load_state_dict(resume_info['optimizer'])
        if args.override_resume_optimizer_lr:
            for param_group in optimizer.param_groups:
                param_group['lr'] = float(args.lr)
    if resume_info is not None and resume_info.get('scaler') is not None:
        scaler.load_state_dict(resume_info['scaler'])

    estimated_steps = math.ceil(
        (args.expected_records * max(1, args.epochs)) / max(1, args.batch_size),
    )
    total_steps = args.max_steps if args.max_steps > 0 else estimated_steps
    st_after = int(total_steps * float(args.straight_through_after_frac))
    candidate_eval = load_candidate_eval(args)
    coverage_train = load_coverage_train(args)
    has_coverage_loss = (
        coverage_train is not None
        and (
            args.weight_coverage_recall > 0.0
            or args.weight_coverage_complement_ce > 0.0
            or args.weight_coverage_dense_kl > 0.0
            or args.weight_first_positive > 0.0
            or args.weight_coverage_admission_noharm > 0.0
            or args.weight_coverage_old_pairwise > 0.0
            or args.weight_multiactive_wide_ce > 0.0
            or args.weight_multiactive_narrow_ce > 0.0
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
    if resume_info is not None:
        global_step = int(resume_info.get('global_step') or 0)
        total_examples = int(resume_info.get('total_examples') or 0)
        if isinstance(resume_info.get('source_counts'), dict):
            source_counts = {
                str(key): int(value)
                for key, value in resume_info['source_counts'].items()
            }
        loaded_activation_counts = resume_info.get('activation_counts')
        if isinstance(loaded_activation_counts, torch.Tensor):
            activation_counts = loaded_activation_counts.detach().cpu().double()
        if resume_info.get('best_metric') is not None:
            best_metric = float(resume_info['best_metric'])
        if isinstance(resume_info.get('best_event'), dict):
            best_event = resume_info['best_event']
    resume_global_step = global_step
    latest_path = args.output_dir / 'bm25sae_stagea_latest.pt'
    best_path = args.output_dir / 'bm25sae_stagea_best.pt'
    checkpoint_steps = parse_checkpoint_steps(args.save_checkpoint_steps)
    saved_step_checkpoints: dict[str, str] = {}
    candidate_best_specs = (
        ('mrr@20', 'candidate_mrr20'),
        ('mrr@10', 'candidate_mrr10'),
        ('hit@10', 'candidate_hit10'),
        ('hit@20', 'candidate_hit20'),
        ('hit@50', 'candidate_hit50'),
        ('hit@100', 'candidate_hit100'),
    )
    best_candidate_scores: dict[str, float] = {
        metric_name: -1.0e30 for metric_name, _label in candidate_best_specs
    }
    best_candidate_events: dict[str, dict[str, Any]] = {}
    best_candidate_paths: dict[str, str] = {}
    if resume_info is not None:
        loaded_scores = resume_info.get('best_candidate_scores')
        if isinstance(loaded_scores, dict):
            for metric_name in best_candidate_scores:
                if loaded_scores.get(metric_name) is not None:
                    best_candidate_scores[metric_name] = float(
                        loaded_scores[metric_name],
                    )
        loaded_events = resume_info.get('best_candidate_events')
        if isinstance(loaded_events, dict):
            best_candidate_events = {
                str(key): value
                for key, value in loaded_events.items()
                if isinstance(value, dict)
            }
        loaded_paths = resume_info.get('best_candidate_paths')
        if isinstance(loaded_paths, dict):
            best_candidate_paths = {
                str(key): str(value) for key, value in loaded_paths.items()
            }

    try:
        event_mode = 'a' if resume_global_step > 0 and events_path.exists() else 'w'
        skipped_resume_batches = 0
        with events_path.open(event_mode, encoding='utf-8') as event_handle:
            for epoch, batch in iter_batches(args=args, rng=rng):
                if (
                    not args.no_resume_skip_batches
                    and skipped_resume_batches < resume_global_step
                ):
                    skipped_resume_batches += 1
                    continue
                global_step += 1
                progress = min(1.0, global_step / max(1, total_steps))
                tau = args.tau_end + (args.tau_start - args.tau_end) * (1.0 - progress)
                mode = 'soft' if global_step < st_after else 'straight_through'
                x = F.normalize(batch.embeddings.to(device), dim=-1)
                tau_for_sae = (
                    torch.as_tensor(tau, dtype=x.dtype, device=x.device)
                    if args.torch_compile == 'on'
                    else tau
                )
                autocast_context = (
                    torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=amp_enabled,
                    )
                    if amp_enabled
                    else nullcontext()
                )
                with autocast_context:
                    (
                        loss,
                        reconstruction,
                        cosine,
                        neighborhood_kl,
                        neighborhood_mse,
                        activation_l1,
                        fanout,
                        auxk_dead,
                        batch_df,
                        encoded_k,
                        z,
                        dense_scores,
                        sparse_scores,
                    ) = stage_a_forward_for_train(
                        x,
                        mode=mode,
                        tau=tau_for_sae,
                        dead_latent_mask=(
                            (activation_counts <= 0).to(device)
                            if (
                                args.weight_auxk_dead_latent != 0.0
                                and global_step > args.auxk_dead_min_steps
                            )
                            else None
                        ),
                    )
                coverage_metrics: dict[str, float] = {}
                coverage_start = int(total_steps * args.coverage_start_frac)
                if (
                    has_coverage_loss
                    and global_step >= coverage_start
                    and global_step % max(1, args.coverage_every) == 0
                ):
                    coverage_bank = coverage_train.bank_for_step(global_step)
                    coverage_loss, coverage_metrics = coverage_training_loss(
                        retriever,
                        coverage_bank,
                        args=args,
                        device=device,
                        mode=mode,
                        tau=tau,
                    )
                    coverage_metrics['coverage_shard_index'] = float(
                        coverage_train.active_shard,
                    )
                    coverage_metrics['coverage_bank_rows'] = float(
                        coverage_bank.kept_rows,
                    )
                    loss = loss + coverage_loss
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(retriever.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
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
                    or global_step in checkpoint_steps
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
                        'loss_auxk_dead_latent': float(auxk_dead.detach().cpu()),
                        'loss_cosine': float(cosine.detach().cpu()),
                        'loss_fanout': float(fanout.detach().cpu()),
                        'loss_neighborhood_kl': float(neighborhood_kl.detach().cpu()),
                        'loss_neighborhood_mse': float(neighborhood_mse.detach().cpu()),
                        'loss_reconstruction': float(reconstruction.detach().cpu()),
                        'mean_batch_df': float(batch_df.mean().detach().cpu()),
                        'mean_feature_k': float(encoded_k.detach().mean().cpu()),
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
                                optimizer=optimizer,
                                scaler=scaler,
                                event=metrics,
                                source_counts=source_counts,
                                activation_counts=activation_counts,
                                total_examples=total_examples,
                                global_step=global_step,
                                best_metric=best_metric,
                                best_candidate_scores=best_candidate_scores,
                                best_candidate_events=best_candidate_events,
                                best_candidate_paths=best_candidate_paths,
                            ),
                            best_path,
                        )
                    if candidate_metrics is not None:
                        candidate_model = candidate_metrics['all']['model']
                        for metric_name, label in candidate_best_specs:
                            value = float(candidate_model.get(metric_name, 0.0))
                            if value <= best_candidate_scores[metric_name]:
                                continue
                            best_candidate_scores[metric_name] = value
                            best_candidate_events[metric_name] = metrics
                            metric_path = (
                                args.output_dir / f'bm25sae_stagea_best_{label}.pt'
                            )
                            torch.save(
                                make_checkpoint_payload(
                                    args=args,
                                    retriever=retriever,
                                    optimizer=optimizer,
                                    scaler=scaler,
                                    event=metrics,
                                    source_counts=source_counts,
                                    activation_counts=activation_counts,
                                    total_examples=total_examples,
                                    global_step=global_step,
                                    best_metric=value,
                                    best_candidate_scores=best_candidate_scores,
                                    best_candidate_events=best_candidate_events,
                                    best_candidate_paths=best_candidate_paths,
                                ),
                                metric_path,
                            )
                            best_candidate_paths[metric_name] = str(metric_path)
                    if global_step in checkpoint_steps:
                        step_path = (
                            args.output_dir / f'bm25sae_stagea_step{global_step}.pt'
                        )
                        torch.save(
                            make_checkpoint_payload(
                                args=args,
                                retriever=retriever,
                                optimizer=optimizer,
                                scaler=scaler,
                                event=metrics,
                                source_counts=source_counts,
                                activation_counts=activation_counts,
                                total_examples=total_examples,
                                global_step=global_step,
                                best_metric=best_metric,
                                best_candidate_scores=best_candidate_scores,
                                best_candidate_events=best_candidate_events,
                                best_candidate_paths=best_candidate_paths,
                            ),
                            step_path,
                        )
                        saved_step_checkpoints[str(global_step)] = str(step_path)
                    if should_save:
                        torch.save(
                            make_checkpoint_payload(
                                args=args,
                                retriever=retriever,
                                optimizer=optimizer,
                                scaler=scaler,
                                event=metrics,
                                source_counts=source_counts,
                                activation_counts=activation_counts,
                                total_examples=total_examples,
                                global_step=global_step,
                                best_metric=best_metric,
                                best_candidate_scores=best_candidate_scores,
                                best_candidate_events=best_candidate_events,
                                best_candidate_paths=best_candidate_paths,
                            ),
                            latest_path,
                        )
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
            summary = {
                'best_event': best_event,
                'best_metric': best_metric,
                'best_candidate_events': best_candidate_events,
                'best_candidate_paths': best_candidate_paths,
                'best_candidate_scores': best_candidate_scores,
                'best_path': str(best_path),
                'checkpoint_id': str(args.checkpoint_id or args.run_name),
                'elapsed_seconds': time.perf_counter() - started,
                'experiment_stage': str(args.experiment_stage),
                'examples': total_examples,
                'latest_path': str(latest_path),
                'lineage': str(args.lineage),
                'manifest': stage_a_q1_protocol(
                    args=args,
                    source_counts=source_counts,
                    total_examples=total_examples,
                    global_step=global_step,
                ),
                'q1_protocol': stage_a_q1_protocol(
                    args=args,
                    source_counts=source_counts,
                    total_examples=total_examples,
                    global_step=global_step,
                ),
                'run_name': args.run_name,
                'saved_step_checkpoints': saved_step_checkpoints,
                'source_counts': source_counts,
                'stage_a_objective': str(args.stage_a_objective),
                'steps': global_step,
            }
            write_json(args.output_dir / 'bm25sae_stagea_summary.json', summary)
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        close_aim_run(tracking_run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
