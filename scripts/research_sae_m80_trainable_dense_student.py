#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import ensure_dir, parse_vector, read_jsonl, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m80/trainable-dense-student'
DEFAULT_MODEL_ID = 'Snowflake/snowflake-arctic-embed-m-v2.0'

TrainMode = Literal['frozen', 'last_n', 'full']
ProjectionMode = Literal['truncate', 'linear', 'mlp']


@dataclass(frozen=True)
class TextRow:
    row_id: str
    text: str
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class CandidateExample:
    row_id: str
    query_id: str
    doc_ids: tuple[str, ...]
    labels: tuple[float, ...]
    dense_scores: tuple[float, ...]
    split: str
    source_family: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train an M80-A1 SentenceTransformer-backed dense student over '
            'M80 candidate rows.'
        ),
    )
    parser.add_argument('--corpus-dir', type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--model-id', default=DEFAULT_MODEL_ID)
    parser.add_argument('--trust-remote-code', action='store_true', default=True)
    parser.add_argument(
        '--no-trust-remote-code',
        action='store_false',
        dest='trust_remote_code',
    )
    parser.add_argument(
        '--encoder-train-mode',
        choices=['frozen', 'last_n', 'full'],
        default='last_n',
    )
    parser.add_argument('--train-last-n-layers', type=int, default=2)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument(
        '--attn-implementation',
        choices=['default', 'eager', 'sdpa', 'flash_attention_2'],
        default='default',
    )
    parser.add_argument(
        '--disable-memory-efficient-attention',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--disable-unpad-inputs',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--projection-mode',
        choices=['truncate', 'linear', 'mlp'],
        default='linear',
    )
    parser.add_argument('--output-dim', type=int, default=256)
    parser.add_argument('--projection-hidden-dim', type=int, default=512)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--query-prefix', default='query: ')
    parser.add_argument('--document-prefix', default='')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-rows', type=int, default=2)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--max-train-rows', type=int, default=320)
    parser.add_argument('--max-eval-rows', type=int, default=160)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--projection-learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--teacher-kl-weight', type=float, default=0.20)
    parser.add_argument('--embedding-distill-weight', type=float, default=0.05)
    parser.add_argument('--student-temperature', type=float, default=0.05)
    parser.add_argument('--teacher-temperature', type=float, default=0.05)
    parser.add_argument(
        '--selection-metric',
        choices=['recall_at_1', 'recall_at_5', 'recall_at_10', 'mrr', 'ndcg_at_10'],
        default='ndcg_at_10',
    )
    parser.add_argument(
        '--selection-family',
        default='',
        help='Optional source-family key used for best-epoch selection.',
    )
    parser.add_argument('--eval-every-epoch', action='store_true', default=True)
    parser.add_argument('--no-eval-every-epoch', action='store_false', dest='eval_every_epoch')
    parser.add_argument('--seed', type=int, default=80)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--amp', choices=['none', 'bf16', 'fp16'], default='none')
    parser.add_argument(
        '--save-sentence-transformer',
        action='store_true',
        help='Save the underlying SentenceTransformer directory.',
    )
    parser.add_argument(
        '--save-checkpoint',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--save-best-checkpoint',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def choose_device(value: str) -> torch.device:
    if value != 'auto':
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def autocast_context(device: torch.device, amp: str):
    if device.type != 'cuda' or amp == 'none':
        return nullcontext()
    if amp == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    if amp == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    raise ValueError('--amp must be one of none, bf16, fp16')


def patch_transformers_cache_compatibility() -> None:
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return
    if hasattr(DynamicCache, 'get_usable_length'):
        return

    def get_usable_length(
        self: object,
        _new_seq_length: int | None = None,
        layer_idx: int = 0,
    ) -> int:
        get_seq_length = getattr(self, 'get_seq_length')
        return int(get_seq_length(layer_idx=layer_idx))

    setattr(DynamicCache, 'get_usable_length', get_usable_length)


def model_is_snowflake(model_id: str) -> bool:
    return 'snowflake-arctic-embed' in model_id.lower()


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def first_sentence_transformer_module(model: nn.Module) -> nn.Module | None:
    modules = getattr(model, '_modules', None)
    if not modules:
        return None
    return next(iter(modules.values()), None)


def nested_attr(obj: Any, path: str) -> Any | None:
    current = obj
    for part in path.split('.'):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current


def find_hf_auto_model(model: nn.Module) -> nn.Module | None:
    first = first_sentence_transformer_module(model)
    if first is not None and hasattr(first, 'auto_model'):
        auto_model = getattr(first, 'auto_model')
        if isinstance(auto_model, nn.Module):
            return auto_model
    for module in model.modules():
        if hasattr(module, 'auto_model'):
            auto_model = getattr(module, 'auto_model')
            if isinstance(auto_model, nn.Module):
                return auto_model
    return None


def find_transformer_layers(auto_model: nn.Module) -> list[nn.Module]:
    candidates = (
        'encoder.layer',
        'encoder.layers',
        'transformer.layer',
        'transformer.layers',
        'layers',
        'model.encoder.layer',
        'model.encoder.layers',
        'model.layers',
        'backbone.encoder.layer',
        'backbone.encoder.layers',
    )
    for path in candidates:
        layers = nested_attr(auto_model, path)
        if isinstance(layers, (nn.ModuleList, list, tuple)) and all(
            isinstance(layer, nn.Module)
            for layer in layers
        ):
            return list(layers)
    return []


def enable_gradient_checkpointing(model: nn.Module) -> bool:
    for module in model.modules():
        method = getattr(module, 'gradient_checkpointing_enable', None)
        if callable(method):
            method()
            return True
    return False


def configure_trainability(
    model: nn.Module,
    *,
    mode: TrainMode,
    train_last_n_layers: int,
) -> None:
    if mode == 'full':
        set_module_trainable(model, True)
        return
    set_module_trainable(model, False)
    if mode == 'frozen':
        return
    auto_model = find_hf_auto_model(model)
    if auto_model is None:
        raise ValueError('could not locate HuggingFace auto_model')
    layers = find_transformer_layers(auto_model)
    if not layers:
        raise ValueError('could not locate transformer layers')
    for layer in layers[-max(0, train_last_n_layers):]:
        set_module_trainable(layer, True)
    for name, parameter in auto_model.named_parameters():
        lname = name.lower()
        if (
            'pooler' in lname
            or lname in {'norm.weight', 'norm.bias'}
            or lname.endswith('final_layer_norm.weight')
            or lname.endswith('final_layer_norm.bias')
            or lname.endswith('ln_f.weight')
            or lname.endswith('ln_f.bias')
        ):
            parameter.requires_grad_(True)
    modules = list(getattr(model, '_modules', {}).values())
    for module in modules[1:]:
        set_module_trainable(module, True)


def move_features_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    to_method = getattr(value, 'to', None)
    if callable(to_method):
        try:
            return to_method(device)
        except (AttributeError, TypeError, RuntimeError):
            pass
    if isinstance(value, dict):
        return {
            key: move_features_to_device(item, device)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [move_features_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_features_to_device(item, device) for item in value)
    return value


class SentenceTransformerDenseStudent(nn.Module):
    def __init__(
        self,
        *,
        model_id: str,
        output_dim: int,
        projection_mode: ProjectionMode,
        projection_hidden_dim: int,
        device: torch.device,
        trust_remote_code: bool,
        train_mode: TrainMode,
        train_last_n_layers: int,
        gradient_checkpointing: bool,
        max_seq_length: int,
        attn_implementation: str,
        disable_memory_efficient_attention: bool,
        disable_unpad_inputs: bool,
        encode_batch_size: int,
    ) -> None:
        super().__init__()
        if encode_batch_size <= 0:
            raise ValueError('encode_batch_size must be positive')
        self.encode_batch_size = encode_batch_size
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError('sentence-transformers is required for M80-A1') from exc

        patch_transformers_cache_compatibility()
        model_kwargs: dict[str, Any] = {}
        if attn_implementation != 'default':
            model_kwargs['attn_implementation'] = attn_implementation
        config_kwargs: dict[str, Any] = {}
        if model_is_snowflake(model_id) and disable_memory_efficient_attention:
            config_kwargs['use_memory_efficient_attention'] = False
        if model_is_snowflake(model_id) and disable_unpad_inputs:
            config_kwargs['unpad_inputs'] = False
        self.model = SentenceTransformer(
            model_id,
            trust_remote_code=trust_remote_code,
            device=str(device),
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs or None,
        )
        self.model.max_seq_length = max_seq_length
        first = first_sentence_transformer_module(self.model)
        if first is not None and hasattr(first, 'max_seq_length'):
            setattr(first, 'max_seq_length', max_seq_length)
        if gradient_checkpointing:
            enable_gradient_checkpointing(self.model)
        configure_trainability(
            self.model,
            mode=train_mode,
            train_last_n_layers=train_last_n_layers,
        )

        base_dim = int(self.model.get_sentence_embedding_dimension())
        if output_dim <= 0 or output_dim > base_dim:
            raise ValueError(f'output_dim must be in [1, {base_dim}]')
        self.output_dim = output_dim
        self.projection_mode = projection_mode
        if projection_mode == 'truncate':
            self.projection = nn.Identity()
        elif projection_mode == 'linear':
            self.projection = nn.Linear(base_dim, output_dim)
        elif projection_mode == 'mlp':
            self.projection = nn.Sequential(
                nn.Linear(base_dim, projection_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(projection_hidden_dim),
                nn.Linear(projection_hidden_dim, output_dim),
            )
        else:
            raise ValueError(f'unsupported projection mode: {projection_mode}')

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode_chunk(self, texts: Sequence[str]) -> torch.Tensor:
        features = self.model.tokenize(list(texts))
        features = move_features_to_device(features, self.device)
        output = self.model(features)
        embeddings = (
            output['sentence_embedding']
            if isinstance(output, dict)
            else output
        )
        return embeddings.float()

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        texts = list(texts)
        if not texts:
            return torch.empty(0, self.output_dim, device=self.device)
        embeddings = torch.cat(
            [
                self.encode_chunk(texts[start:start + self.encode_batch_size])
                for start in range(0, len(texts), self.encode_batch_size)
            ],
            dim=0,
        )
        if self.projection_mode == 'truncate':
            projected = embeddings[:, : self.output_dim]
        else:
            projected = self.projection(embeddings)
        return F.normalize(projected, dim=-1)

    def save_sentence_transformer(self, path: Path) -> None:
        ensure_dir(path)
        self.model.save(str(path))


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def load_text_rows(path: Path) -> dict[str, TextRow]:
    rows: dict[str, TextRow] = {}
    for row in read_jsonl(path):
        row_id = row.get('id', row.get('record_id'))
        if row_id is None:
            continue
        rows[str(row_id)] = TextRow(
            row_id=str(row_id),
            text=str(row.get('text') or ''),
            embedding=tuple(parse_vector(row.get('embedding'))),
        )
    return rows


def load_candidate_rows(path: Path) -> list[CandidateExample]:
    rows: list[CandidateExample] = []
    for row in read_jsonl(path):
        labels = tuple(float(value) for value in row.get('labels') or [])
        doc_ids = tuple(str(value) for value in row.get('candidate_doc_ids') or [])
        if not doc_ids or not any(value > 0.0 for value in labels):
            continue
        rows.append(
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
    return rows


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


def batches(
    rows: Sequence[CandidateExample],
    *,
    batch_size: int,
) -> list[list[CandidateExample]]:
    if batch_size <= 0:
        raise ValueError('--batch-rows must be positive')
    return [
        list(rows[start:start + batch_size])
        for start in range(0, len(rows), batch_size)
    ]


def build_batch(
    rows: Sequence[CandidateExample],
    *,
    documents: dict[str, TextRow],
    queries: dict[str, TextRow],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    max_docs = max(len(row.doc_ids) for row in rows)
    labels = torch.zeros((len(rows), max_docs), dtype=torch.float32, device=device)
    dense_scores = torch.zeros_like(labels)
    mask = torch.zeros((len(rows), max_docs), dtype=torch.bool, device=device)
    query_texts: list[str] = []
    doc_texts: list[str] = []
    query_teacher: list[tuple[float, ...]] = []
    doc_teacher: list[tuple[float, ...]] = []
    for row_index, row in enumerate(rows):
        query = queries[row.query_id]
        query_texts.append(args.query_prefix + query.text)
        query_teacher.append(query.embedding)
        for doc_index, doc_id in enumerate(row.doc_ids):
            doc = documents[doc_id]
            doc_texts.append(args.document_prefix + doc.text)
            doc_teacher.append(doc.embedding)
            labels[row_index, doc_index] = row.labels[doc_index]
            dense_scores[row_index, doc_index] = row.dense_scores[doc_index]
            mask[row_index, doc_index] = True
        missing = max_docs - len(row.doc_ids)
        if missing:
            first_doc = documents[row.doc_ids[0]]
            doc_texts.extend([args.document_prefix + first_doc.text] * missing)
            doc_teacher.extend([first_doc.embedding] * missing)
    return {
        'query_texts': query_texts,
        'doc_texts': doc_texts,
        'labels': labels,
        'dense_scores': dense_scores,
        'mask': mask,
        'query_teacher': query_teacher,
        'doc_teacher': doc_teacher,
        'candidate_count': max_docs,
    }


def masked_log_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return F.log_softmax(masked, dim=-1)


def multi_positive_ce(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    logits = scores / temperature
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    positives = (labels > 0.0) & mask
    positive_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    return -(torch.logsumexp(positive_logits, dim=-1) - torch.logsumexp(logits, dim=-1)).mean()


def teacher_kl_loss(
    scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    student_temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    valid_teacher = teacher_scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    if int(torch.count_nonzero(teacher_scores[mask]).item()) == 0:
        return torch.zeros((), dtype=scores.dtype, device=scores.device)
    log_student = masked_log_softmax(scores / student_temperature, mask)
    teacher = F.softmax(valid_teacher / teacher_temperature, dim=-1)
    teacher = teacher.masked_fill(~mask, 0.0)
    return F.kl_div(log_student, teacher, reduction='batchmean')


def teacher_embedding_tensor(
    rows: Sequence[tuple[float, ...]],
    *,
    output_dim: int,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor | None:
    if not rows or any(len(row) < output_dim for row in rows):
        return None
    tensor = torch.tensor(
        [list(row[:output_dim]) for row in rows],
        dtype=torch.float32,
        device=device,
    )
    tensor = F.normalize(tensor, dim=-1)
    return tensor.reshape(*shape, output_dim)


def embedding_distill_loss(
    *,
    query_vectors: torch.Tensor,
    doc_vectors: torch.Tensor,
    query_teacher: Sequence[tuple[float, ...]],
    doc_teacher: Sequence[tuple[float, ...]],
    output_dim: int,
    candidate_count: int,
    device: torch.device,
) -> torch.Tensor:
    query_target = teacher_embedding_tensor(
        query_teacher,
        output_dim=output_dim,
        shape=(len(query_teacher),),
        device=device,
    )
    doc_target = teacher_embedding_tensor(
        doc_teacher,
        output_dim=output_dim,
        shape=(len(query_teacher), candidate_count),
        device=device,
    )
    if query_target is None or doc_target is None:
        return torch.zeros((), dtype=query_vectors.dtype, device=device)
    return (
        1.0 - (query_vectors * query_target).sum(dim=-1)
    ).mean() + (
        1.0 - (doc_vectors * doc_target).sum(dim=-1)
    ).mean()


def forward_loss(
    model: SentenceTransformerDenseStudent,
    batch: dict[str, Any],
    *,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    query_vectors = model(batch['query_texts'])
    flat_docs = model(batch['doc_texts'])
    doc_vectors = flat_docs.reshape(
        len(batch['query_texts']),
        batch['candidate_count'],
        -1,
    )
    scores = torch.einsum('bd,bnd->bn', query_vectors, doc_vectors)
    ce = multi_positive_ce(
        scores,
        batch['labels'],
        batch['mask'],
        temperature=args.student_temperature,
    )
    teacher_kl = teacher_kl_loss(
        scores,
        batch['dense_scores'],
        batch['mask'],
        student_temperature=args.student_temperature,
        teacher_temperature=args.teacher_temperature,
    )
    emb_distill = embedding_distill_loss(
        query_vectors=query_vectors,
        doc_vectors=doc_vectors,
        query_teacher=batch['query_teacher'],
        doc_teacher=batch['doc_teacher'],
        output_dim=args.output_dim,
        candidate_count=batch['candidate_count'],
        device=device,
    )
    loss = (
        ce
        + args.teacher_kl_weight * teacher_kl
        + args.embedding_distill_weight * emb_distill
    )
    return loss, {
        'loss_ce': float(ce.detach().cpu()),
        'loss_teacher_kl': float(teacher_kl.detach().cpu()),
        'loss_embedding_distill': float(emb_distill.detach().cpu()),
    }


@torch.no_grad()
def evaluate(
    model: SentenceTransformerDenseStudent,
    rows: Sequence[CandidateExample],
    *,
    documents: dict[str, TextRow],
    queries: dict[str, TextRow],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    accum: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for batch_rows in batches(rows, batch_size=args.batch_rows):
        batch = build_batch(
            batch_rows,
            documents=documents,
            queries=queries,
            args=args,
            device=device,
        )
        query_vectors = model(batch['query_texts'])
        flat_docs = model(batch['doc_texts'])
        doc_vectors = flat_docs.reshape(
            len(batch_rows),
            batch['candidate_count'],
            -1,
        )
        scores = torch.einsum('bd,bnd->bn', query_vectors, doc_vectors)
        scores = scores.masked_fill(~batch['mask'], -1.0e9)
        for index, row in enumerate(batch_rows):
            metrics = ranking_metrics(scores[index], batch['labels'][index])
            for key, value in metrics.items():
                accum[key].append(value)
                by_family[row.source_family][key].append(value)
    metrics_out = {
        key: float(sum(values) / max(1, len(values)))
        for key, values in accum.items()
    }
    return metrics_out | {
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
    valid = torch.isfinite(scores)
    labels = labels.masked_fill(~valid, 0.0)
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
    out: dict[str, float] = {}
    for k in [1, 5, 10]:
        top = order[: min(k, len(order))]
        hit_count = int(torch.count_nonzero(positives[top]).item())
        out[f'recall_at_{k}'] = hit_count / positive_count
    ranks = torch.nonzero(positives[order], as_tuple=False)
    out['mrr'] = 1.0 / (int(ranks[0].item()) + 1) if len(ranks) else 0.0
    out['ndcg_at_10'] = ndcg_at_k(labels[order], k=10)
    return out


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


def parameter_groups(
    model: SentenceTransformerDenseStudent,
    *,
    encoder_lr: float,
    projection_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    encoder_params = [
        parameter
        for parameter in model.model.parameters()
        if parameter.requires_grad
    ]
    projection_params = [
        parameter
        for parameter in model.projection.parameters()
        if parameter.requires_grad
    ]
    groups: list[dict[str, Any]] = []
    if encoder_params:
        groups.append(
            {
                'params': encoder_params,
                'lr': encoder_lr,
                'weight_decay': weight_decay,
            }
        )
    if projection_params:
        groups.append(
            {
                'params': projection_params,
                'lr': projection_lr,
                'weight_decay': weight_decay,
            }
        )
    return groups


def render_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M80-A1 Trainable Dense Student Report',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `model_id`: `{payload['arguments']['model_id']}`",
        f"- `corpus_dir`: `{payload['corpus_dir']}`",
        f"- `train_rows`: `{payload['train_rows']}`",
        f"- `eval_rows`: `{payload['eval_rows']}`",
        f"- `device`: `{payload['device']}`",
        f"- `trainable_parameters`: `{payload['trainable_parameters']:,}`",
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
    if payload.get('best_epoch') is not None:
        lines.extend(
            [
                '',
                '## Best Epoch',
                '',
                f"- `selection_metric`: `{payload['arguments']['selection_metric']}`",
                f"- `selection_family`: `{payload['arguments']['selection_family']}`",
                f"- `best_epoch`: `{payload['best_epoch']}`",
                f"- `best_score`: `{payload['best_score']:.4f}`",
            ]
        )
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
            'This is the real M80-A1 entrypoint for a trainable text encoder.',
            'Local small-model or frozen runs validate the path; promotion',
            'requires the Snowflake-backed scaled run plus teacher-neighborhood',
            'overlap and later SAE sparse-tax evaluation.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_progress(output_dir: Path, payload: dict[str, Any]) -> None:
    write_json(output_dir / 'progress.json', payload)


def selected_metrics(
    metrics: dict[str, Any],
    *,
    source_family: str,
) -> dict[str, Any]:
    if not source_family:
        return metrics
    by_family = metrics.get('by_family')
    if not isinstance(by_family, dict):
        return metrics
    selected = by_family.get(source_family)
    if isinstance(selected, dict):
        return selected
    return metrics


def selected_score(
    metrics: dict[str, Any],
    *,
    metric: str,
    source_family: str,
) -> float:
    values = selected_metrics(metrics, source_family=source_family)
    return float(values.get(metric, float('-inf')))


def checkpoint_payload(
    model: SentenceTransformerDenseStudent,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        'model_state_dict': model.state_dict(),
        'args': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    ensure_dir(args.output_dir)
    device = choose_device(args.device)
    documents = load_text_rows(args.corpus_dir / 'documents.jsonl')
    queries = load_text_rows(args.corpus_dir / 'queries.jsonl')
    examples = load_candidate_rows(args.corpus_dir / 'candidate_rows.jsonl')
    if not examples:
        raise ValueError(f'No candidate rows found under {args.corpus_dir}')

    train_rows = [row for row in examples if row.split == 'train']
    eval_rows = [row for row in examples if row.split != 'train']
    if not eval_rows:
        eval_rows = train_rows
    train_rows = cap_rows(train_rows, limit=args.max_train_rows, seed=args.seed)
    eval_rows = cap_rows(eval_rows, limit=args.max_eval_rows, seed=args.seed + 1)

    model = SentenceTransformerDenseStudent(
        model_id=args.model_id,
        output_dim=args.output_dim,
        projection_mode=args.projection_mode,
        projection_hidden_dim=args.projection_hidden_dim,
        device=device,
        trust_remote_code=args.trust_remote_code,
        train_mode=args.encoder_train_mode,
        train_last_n_layers=args.train_last_n_layers,
        gradient_checkpointing=args.gradient_checkpointing,
        max_seq_length=args.max_seq_length,
        attn_implementation=args.attn_implementation,
        disable_memory_efficient_attention=(
            args.disable_memory_efficient_attention
        ),
        disable_unpad_inputs=args.disable_unpad_inputs,
        encode_batch_size=args.encode_batch_size,
    ).to(device)
    groups = parameter_groups(
        model,
        encoder_lr=args.learning_rate,
        projection_lr=args.projection_learning_rate,
        weight_decay=args.weight_decay,
    )
    if not groups and args.epochs > 0:
        raise ValueError(
            'No trainable parameters. Use a projection mode with parameters '
            'or unfreeze the encoder.',
        )
    optimizer = torch.optim.AdamW(groups) if groups else None

    history: list[dict[str, float]] = []
    best_epoch: int | None = None
    best_score = float('-inf')
    best_eval_metrics: dict[str, Any] | None = None
    progress_payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running',
        'corpus_dir': str(args.corpus_dir),
        'output_dir': str(args.output_dir),
        'device': str(device),
        'train_rows': len(train_rows),
        'eval_rows': len(eval_rows),
        'trainable_parameters': trainable_parameter_count(model),
        'epochs': args.epochs,
        'history': history,
    }
    write_progress(args.output_dir, progress_payload)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_rows = 0
        epoch_started = time.perf_counter()
        loss_parts: dict[str, float] = defaultdict(float)
        for batch_rows in batches(train_rows, batch_size=args.batch_rows):
            if optimizer is None:
                raise AssertionError('optimizer is required when epochs > 0')
            optimizer.zero_grad(set_to_none=True)
            batch = build_batch(
                batch_rows,
                documents=documents,
                queries=queries,
                args=args,
                device=device,
            )
            with autocast_context(device, args.amp):
                loss, logs = forward_loss(model, batch, args=args, device=device)
            loss.backward()
            optimizer.step()
            batch_size = len(batch_rows)
            total_rows += batch_size
            total_loss += float(loss.detach().cpu()) * batch_size
            for key, value in logs.items():
                loss_parts[key] += value * batch_size
        row = {
            'epoch': float(epoch + 1),
            'loss': total_loss / max(1, total_rows),
            'elapsed_seconds': time.perf_counter() - epoch_started,
        }
        row.update(
            {
                key: value / max(1, total_rows)
                for key, value in loss_parts.items()
            }
        )
        if args.eval_every_epoch:
            row['eval'] = evaluate(
                model,
                eval_rows,
                documents=documents,
                queries=queries,
                args=args,
                device=device,
            )
            score = selected_score(
                row['eval'],
                metric=args.selection_metric,
                source_family=args.selection_family,
            )
            row['selection_score'] = score
            if score > best_score:
                best_epoch = epoch + 1
                best_score = score
                best_eval_metrics = row['eval']
                if args.save_checkpoint and args.save_best_checkpoint:
                    torch.save(
                        checkpoint_payload(model, args=args),
                        args.output_dir / 'trainable_dense_student.best.pt',
                    )
        history.append(row)
        progress_payload['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        progress_payload['completed_epochs'] = epoch + 1
        progress_payload['best_epoch'] = best_epoch
        progress_payload['best_score'] = best_score
        write_progress(args.output_dir, progress_payload)
        print(
            json.dumps(
                {
                    'epoch': epoch + 1,
                    'loss': row['loss'],
                    'elapsed_seconds': row['elapsed_seconds'],
                    'eval': row.get('eval'),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        sys.stdout.flush()

    eval_metrics = evaluate(
        model,
        eval_rows,
        documents=documents,
        queries=queries,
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
        'trainable_parameters': trainable_parameter_count(model),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'train_history': history,
        'eval_metrics': eval_metrics,
        'best_epoch': best_epoch,
        'best_score': best_score,
        'best_eval_metrics': best_eval_metrics,
    }
    progress_payload['status'] = 'completed'
    progress_payload['completed_at'] = payload['created_at']
    progress_payload['eval_metrics'] = eval_metrics
    write_progress(args.output_dir, progress_payload)
    write_json(args.output_dir / 'metrics.json', payload)
    if args.save_checkpoint:
        torch.save(
            checkpoint_payload(model, args=args),
            args.output_dir / 'trainable_dense_student.pt',
        )
    if args.save_sentence_transformer:
        model.save_sentence_transformer(args.output_dir / 'sentence_transformer')
    render_report(args.output_dir / 'summary.md', payload)
    print(f'wrote M80-A1 trainable dense student -> {args.output_dir}')
    print(json.dumps(eval_metrics, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
