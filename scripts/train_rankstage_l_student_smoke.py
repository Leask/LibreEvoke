#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import subprocess
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Sequence

from rankstage_l_common import SURFACE_ROOTS, read_jsonl, stable_bucket, write_json, write_jsonl
from score_rankstage_l_teacher import (
    BEIR_OFFICIAL_ROOT,
    DEFAULT_M150_ROOT,
    load_texts,
)


DEFAULT_TRAIN_SLATE = Path(
    '/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/'
    'train_qall_depth100_Qwen3-Reranker-4B-fixedtok/'
    'rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100.jsonl'
)
DEFAULT_MODEL_PATH = Path(
    '/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/'
    'snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473'
)
DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l-p4-student-smoke-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train a small RankStage-L yes/no reranker student smoke on Qwen teacher slate rows.'
    )
    parser.add_argument('--train-slate', type=Path, default=DEFAULT_TRAIN_SLATE)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', default='')
    parser.add_argument('--model-id', default='Qwen3-Reranker-0.6B-student-smoke')
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--beir-root', type=Path, default=BEIR_OFFICIAL_ROOT)
    parser.add_argument('--m150-root', type=Path, default=DEFAULT_M150_ROOT)
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--max-queries-per-surface', type=int, default=16)
    parser.add_argument('--max-docs-per-query', type=int, default=16)
    parser.add_argument('--teacher-top-k', type=int, default=8)
    parser.add_argument('--boundary-start', type=int, default=16)
    parser.add_argument('--boundary-end', type=int, default=25)
    parser.add_argument('--doc-batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument(
        '--query-instruction',
        default='Given a web search query, retrieve relevant passages that answer the query',
    )
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=2.0e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--grad-accum-steps', type=int, default=4)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--teacher-temperature', type=float, default=1.0)
    parser.add_argument('--teacher-kl-weight', type=float, default=0.7)
    parser.add_argument('--teacher-pair-weight', type=float, default=0.5)
    parser.add_argument('--teacher-pair-min-rank-gap', type=int, default=4)
    parser.add_argument('--qrel-pair-weight', type=float, default=1.0)
    parser.add_argument('--guard-pair-weight', type=float, default=2.0)
    parser.add_argument('--pair-margin', type=float, default=0.10)
    parser.add_argument('--b800-prior-pair-weight', type=float, default=0.0)
    parser.add_argument(
        '--trainable-mode',
        choices=('last_n', 'lm_head', 'all'),
        default='last_n',
    )
    parser.add_argument('--trainable-last-n-layers', type=int, default=4)
    parser.add_argument(
        '--train-lm-head',
        action='store_true',
        help='Also train lm_head. Off by default for last_n smoke because it dominates parameter count.',
    )
    parser.add_argument(
        '--torch-dtype',
        choices=('auto', 'float16', 'bfloat16', 'float32'),
        default='auto',
    )
    parser.add_argument(
        '--attn-implementation',
        choices=('auto', 'sdpa', 'flash_attention_2', 'eager'),
        default='sdpa',
    )
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--adamw-fused', action='store_true', default=True)
    parser.add_argument('--no-adamw-fused', dest='adamw_fused', action='store_false')
    parser.add_argument('--adamw-foreach', action='store_true')
    parser.add_argument('--skip-checkpoint-save', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--fail-on-nonfinite-loss', action='store_true', default=True)
    parser.add_argument('--no-fail-on-nonfinite-loss', dest='fail_on_nonfinite_loss', action='store_false')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=4)
    parser.add_argument('--allow-existing-output', action='store_true')
    return parser.parse_args()


def safe_name(value: str) -> str:
    output = ''.join(ch if ch.isalnum() or ch in '._=-' else '_' for ch in value)
    return output.strip('._') or 'run'


def git_sha() -> str | None:
    repo = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        output = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(output):
        return None
    return output


def load_slate_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    selected_surfaces = set(args.surface or [])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.train_slate):
        surface = str(row.get('surface') or '')
        if selected_surfaces and surface not in selected_surfaces:
            continue
        grouped[surface].append(row)

    rows: list[dict[str, Any]] = []
    for surface, surface_rows in sorted(grouped.items()):
        surface_rows.sort(
            key=lambda row: (
                stable_bucket(str(row.get('query_id') or '')),
                str(row.get('query_id') or ''),
            )
        )
        if args.max_queries_per_surface > 0:
            surface_rows = surface_rows[: args.max_queries_per_surface]
        rows.extend(surface_rows)

    rows.sort(
        key=lambda row: (
            stable_bucket(str(row.get('query_id') or '')),
            str(row.get('surface') or ''),
            str(row.get('query_id') or ''),
        )
    )
    if args.max_queries > 0:
        rows = rows[: args.max_queries]
    return rows


def ranked_candidate_indexes(
    candidates: Sequence[dict[str, Any]],
    *,
    key: str,
    reverse: bool = False,
) -> list[int]:
    indexed: list[tuple[float, int]] = []
    for index, candidate in enumerate(candidates):
        value = finite_float(candidate.get(key))
        if value is None:
            continue
        indexed.append((value, index))
    indexed.sort(key=lambda item: (item[0], item[1]), reverse=reverse)
    return [index for _value, index in indexed]


def select_candidate_indexes(
    row: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[int], dict[str, list[str]]]:
    candidates = list(row.get('candidates') or [])
    eligible = {
        index
        for index, candidate in enumerate(candidates)
        if finite_float(candidate.get('teacher_score_depth100')) is not None
    }
    selected: list[int] = []
    reasons: dict[int, list[str]] = defaultdict(list)

    def add(index: int, reason: str) -> None:
        if index not in eligible:
            return
        if index not in selected:
            selected.append(index)
        reasons[index].append(reason)

    for index, candidate in enumerate(candidates):
        if bool(candidate.get('b800_top20_positive_guard')):
            add(index, 'guard_top20_positive')

    for index, candidate in enumerate(candidates):
        if finite_float(candidate.get('label') or 0.0) and float(candidate.get('label') or 0.0) > 0.0:
            add(index, 'qrel_positive')

    for index in ranked_candidate_indexes(candidates, key='teacher_rank_depth100'):
        rank = int(candidates[index].get('teacher_rank_depth100') or 10**9)
        if rank <= args.teacher_top_k:
            add(index, 'teacher_top')

    for index, candidate in enumerate(candidates):
        rank = int(candidate.get('original_rank') or index + 1)
        if args.boundary_start <= rank <= args.boundary_end:
            add(index, 'b800_top20_boundary')

    for index in ranked_candidate_indexes(candidates, key='teacher_rank_depth100'):
        rank = int(candidates[index].get('teacher_rank_depth100') or 10**9)
        if args.boundary_start <= rank <= args.boundary_end:
            add(index, 'teacher_top20_boundary')

    for index, candidate in enumerate(candidates):
        rank = int(candidate.get('original_rank') or index + 1)
        if 21 <= rank <= 100 and float(candidate.get('label') or 0.0) > 0.0:
            add(index, 'headroom_positive_21_100')

    for index, _candidate in enumerate(candidates):
        add(index, 'b800_fill')
        if len(selected) >= args.max_docs_per_query:
            break

    if len(selected) < args.max_docs_per_query:
        for index in ranked_candidate_indexes(candidates, key='teacher_rank_depth100'):
            add(index, 'teacher_fill')
            if len(selected) >= args.max_docs_per_query:
                break

    selected = selected[: args.max_docs_per_query]
    reason_by_doc = {
        str(candidates[index].get('doc_id') or ''): reasons.get(index, [])
        for index in selected
    }
    return selected, reason_by_doc


def build_examples(
    rows: Sequence[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]], dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    text_rows: list[tuple[str, dict[str, Any]]] = []
    stats: Counter[str] = Counter()
    by_surface: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        stats['input_rows'] += 1
        surface = str(row.get('surface') or '')
        query_id = str(row.get('query_id') or '')
        candidates = list(row.get('candidates') or [])
        selected_indexes, reasons_by_doc = select_candidate_indexes(row, args)
        if len(selected_indexes) < 2:
            stats['too_few_selected'] += 1
            continue
        selected_candidates = [candidates[index] for index in selected_indexes]
        doc_ids = [str(candidate.get('doc_id') or '') for candidate in selected_candidates]
        if not query_id or any(not doc_id for doc_id in doc_ids):
            stats['missing_ids'] += 1
            continue
        labels = [float(candidate.get('label') or 0.0) for candidate in selected_candidates]
        guards = [bool(candidate.get('b800_top20_positive_guard')) for candidate in selected_candidates]
        if not any(guards) and not any(label > 0.0 for label in labels):
            stats['teacher_only_examples'] += 1
        examples.append({
            'surface': surface,
            'query_id': query_id,
            'dataset': str(row.get('dataset') or ''),
            'teacher_label': str(row.get('teacher_label') or ''),
            'selected_candidates': selected_candidates,
            'selected_reasons_by_doc': reasons_by_doc,
        })
        text_rows.append((surface, {'query_id': query_id, 'candidate_doc_ids': doc_ids}))
        stats['examples'] += 1
        stats['selected_docs'] += len(doc_ids)
        stats['selected_guard_docs'] += sum(1 for value in guards if value)
        stats['selected_positive_docs'] += sum(1 for value in labels if value > 0.0)
        by_surface[surface]['examples'] += 1
        by_surface[surface]['selected_docs'] += len(doc_ids)
        by_surface[surface]['selected_guard_docs'] += sum(1 for value in guards if value)
        by_surface[surface]['selected_positive_docs'] += sum(1 for value in labels if value > 0.0)

    return examples, text_rows, {
        'counts': dict(sorted(stats.items())),
        'by_surface': {key: dict(value) for key, value in sorted(by_surface.items())},
    }


def filter_examples_with_texts(
    examples: Sequence[dict[str, Any]],
    query_texts: dict[str, str],
    doc_texts: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    missing_samples: list[dict[str, Any]] = []
    for example in examples:
        query_id = str(example['query_id'])
        if query_id not in query_texts:
            stats['missing_query_text'] += 1
            missing_samples.append({'query_id': query_id, 'kind': 'query'})
            continue
        doc_ids = [str(candidate.get('doc_id') or '') for candidate in example['selected_candidates']]
        missing_docs = [doc_id for doc_id in doc_ids if doc_id not in doc_texts]
        if missing_docs:
            stats['missing_doc_text_queries'] += 1
            stats['missing_doc_text_total'] += len(missing_docs)
            missing_samples.append({'query_id': query_id, 'kind': 'doc', 'doc_ids': missing_docs[:5]})
            continue
        output.append(dict(example))
        stats['trainable_examples'] += 1
    return output, {
        'counts': dict(sorted(stats.items())),
        'missing_samples': missing_samples[:20],
    }


def resolve_torch_dtype(torch: Any, args: argparse.Namespace, device: str) -> Any:
    if device == 'cpu':
        return torch.float32
    if args.torch_dtype == 'float16':
        return torch.float16
    if args.torch_dtype == 'bfloat16':
        return torch.bfloat16
    if args.torch_dtype == 'float32':
        return torch.float32
    if getattr(torch.cuda, 'is_bf16_supported', lambda: False)():
        return torch.bfloat16
    return torch.float16


def set_trainable_parameters(model: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.trainable_mode == 'all':
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        mode_info = {'mode': 'all'}
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        train_lm_head = args.trainable_mode == 'lm_head' or bool(args.train_lm_head)
        if train_lm_head and hasattr(model, 'lm_head'):
            for parameter in model.lm_head.parameters():
                parameter.requires_grad_(True)
        if args.trainable_mode == 'last_n':
            core = getattr(model, 'model', None)
            layers = getattr(core, 'layers', None) if core is not None else None
            if layers is None:
                layers = getattr(core, 'h', None) if core is not None else None
            if layers is None:
                raise RuntimeError('could not locate transformer layers for --trainable-mode last_n')
            last_n = max(0, min(int(args.trainable_last_n_layers), len(layers)))
            for layer in layers[-last_n:]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)
            norm = getattr(core, 'norm', None) if core is not None else None
            if norm is not None:
                for parameter in norm.parameters():
                    parameter.requires_grad_(True)
            mode_info = {
                'mode': 'last_n',
                'trainable_last_n_layers': last_n,
                'total_layers': len(layers),
                'lm_head_trainable': bool(train_lm_head and hasattr(model, 'lm_head')),
                'final_norm_trainable': norm is not None,
            }
        else:
            mode_info = {'mode': 'lm_head', 'lm_head_trainable': hasattr(model, 'lm_head')}

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    mode_info.update({
        'total_params': total_params,
        'trainable_params': trainable_params,
        'trainable_fraction': trainable_params / total_params if total_params else 0.0,
    })
    return mode_info


class QwenYesNoStudent:
    def __init__(self, tokenizer: Any, model: Any, args: argparse.Namespace, device: str, torch: Any) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.args = args
        self.device = device
        self.torch = torch
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        self.false_token_id = self._single_token_id('no')
        self.true_token_id = self._single_token_id('yes')
        self.prefix = (
            '<|im_start|>system\n'
            'Judge whether the Document meets the requirements based on the Query '
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
            '<|im_end|>\n'
            '<|im_start|>user\n'
        )
        self.suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        self.middle_max_length = args.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if self.middle_max_length <= 0:
            raise ValueError(
                f'max_length={args.max_length} is too small for prompt prefix/suffix '
                f'({len(self.prefix_tokens) + len(self.suffix_tokens)} tokens)'
            )

    def _single_token_id(self, text: str) -> int:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            token_ids = self.tokenizer.encode(' ' + text, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f'could not encode token {text!r}')
        return int(token_ids[-1])

    def middle_text(self, query_text: str, doc_text: str) -> str:
        return (
            f'<Instruct>: {self.args.query_instruction}\n'
            f'<Query>: {query_text}\n'
            f'<Document>: {doc_text}'
        )

    def encode(self, query_text: str, doc_texts: Sequence[str]) -> dict[str, Any]:
        middle_texts = [self.middle_text(query_text, doc_text) for doc_text in doc_texts]
        encoded = self.tokenizer(
            middle_texts,
            padding=False,
            truncation=True,
            max_length=self.middle_max_length,
            add_special_tokens=False,
        )
        input_ids = [
            self.prefix_tokens + list(token_ids) + self.suffix_tokens
            for token_ids in encoded['input_ids']
        ]
        batch = self.tokenizer.pad(
            {'input_ids': input_ids},
            padding=True,
            pad_to_multiple_of=8,
            return_tensors='pt',
            max_length=self.args.max_length,
        )
        return {key: value.to(self.device) for key, value in batch.items()}

    def score_batch(self, query_text: str, doc_texts: Sequence[str]) -> Any:
        batch = self.encode(query_text, doc_texts)
        outputs = self.model(**batch, use_cache=False)
        logits = outputs.logits[:, -1, :]
        yes_no_logits = logits[:, [self.false_token_id, self.true_token_id]]
        return yes_no_logits.float().log_softmax(dim=-1)[:, 1]

    def score_docs(self, query_text: str, doc_texts: Sequence[str]) -> Any:
        chunks = []
        for start in range(0, len(doc_texts), self.args.doc_batch_size):
            batch_docs = doc_texts[start : start + self.args.doc_batch_size]
            chunks.append(self.score_batch(query_text, batch_docs))
        return self.torch.cat(chunks)


def tensor_from(values: Sequence[float], torch: Any, device: str) -> Any:
    return torch.tensor(list(values), dtype=torch.float32, device=device)


def zero_loss(scores: Any) -> Any:
    return scores.sum() * 0.0


def masked_pair_loss(scores: Any, positive_mask: Any, negative_mask: Any, margin: float, torch: Any) -> Any:
    if int(positive_mask.sum().item()) == 0 or int(negative_mask.sum().item()) == 0:
        return zero_loss(scores)
    diffs = scores[positive_mask].unsqueeze(1) - scores[negative_mask].unsqueeze(0)
    return torch.nn.functional.softplus(margin - diffs).mean()


def compute_losses(
    *,
    scores: Any,
    selected_candidates: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    torch: Any,
    device: str,
) -> tuple[Any, dict[str, float]]:
    import torch.nn.functional as F

    labels = tensor_from([float(candidate.get('label') or 0.0) for candidate in selected_candidates], torch, device)
    teacher_scores = tensor_from(
        [float(candidate.get('teacher_score_depth100')) for candidate in selected_candidates],
        torch,
        device,
    )
    original_ranks = tensor_from(
        [float(candidate.get('original_rank') or index + 1) for index, candidate in enumerate(selected_candidates)],
        torch,
        device,
    )
    teacher_ranks = tensor_from(
        [float(candidate.get('teacher_rank_depth100') or 10**6) for candidate in selected_candidates],
        torch,
        device,
    )
    guard_mask = torch.tensor(
        [bool(candidate.get('b800_top20_positive_guard')) for candidate in selected_candidates],
        dtype=torch.bool,
        device=device,
    )
    positive_mask = labels > 0.0
    non_positive_mask = ~positive_mask
    boundary_mask = (~guard_mask) & ((original_ranks > 20.0) | (teacher_ranks <= 20.0) | non_positive_mask)
    if int(boundary_mask.sum().item()) == 0:
        boundary_mask = ~guard_mask

    temperature = max(float(args.teacher_temperature), 1.0e-6)
    teacher_probs = F.softmax(teacher_scores / temperature, dim=0)
    student_log_probs = F.log_softmax(scores / temperature, dim=0)
    teacher_kl = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * temperature * temperature

    guard_pair = masked_pair_loss(
        scores,
        positive_mask=guard_mask,
        negative_mask=boundary_mask,
        margin=float(args.pair_margin),
        torch=torch,
    )
    qrel_pair = masked_pair_loss(
        scores,
        positive_mask=positive_mask,
        negative_mask=non_positive_mask,
        margin=float(args.pair_margin),
        torch=torch,
    )

    teacher_gap = teacher_ranks.unsqueeze(1) - teacher_ranks.unsqueeze(0)
    teacher_pair_mask = teacher_gap <= -float(args.teacher_pair_min_rank_gap)
    teacher_pair_values = F.softplus(float(args.pair_margin) - (scores.unsqueeze(1) - scores.unsqueeze(0)))
    teacher_pair = (
        teacher_pair_values[teacher_pair_mask].mean()
        if int(teacher_pair_mask.sum().item()) > 0
        else zero_loss(scores)
    )

    b800_gap = original_ranks.unsqueeze(1) - original_ranks.unsqueeze(0)
    b800_pair_mask = b800_gap <= -1.0
    b800_pair_values = F.softplus(float(args.pair_margin) - (scores.unsqueeze(1) - scores.unsqueeze(0)))
    b800_prior_pair = (
        b800_pair_values[b800_pair_mask].mean()
        if int(b800_pair_mask.sum().item()) > 0
        else zero_loss(scores)
    )

    total = (
        float(args.teacher_kl_weight) * teacher_kl
        + float(args.teacher_pair_weight) * teacher_pair
        + float(args.qrel_pair_weight) * qrel_pair
        + float(args.guard_pair_weight) * guard_pair
        + float(args.b800_prior_pair_weight) * b800_prior_pair
    )
    metrics = {
        'loss': float(total.detach().cpu().item()),
        'teacher_kl': float(teacher_kl.detach().cpu().item()),
        'teacher_pair': float(teacher_pair.detach().cpu().item()),
        'qrel_pair': float(qrel_pair.detach().cpu().item()),
        'guard_pair': float(guard_pair.detach().cpu().item()),
        'b800_prior_pair': float(b800_prior_pair.detach().cpu().item()),
        'guard_docs': int(guard_mask.sum().detach().cpu().item()),
        'positive_docs': int(positive_mask.sum().detach().cpu().item()),
    }
    return total, metrics


def aggregate_metric_rows(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row if isinstance(row.get(key), (int, float))})
    output: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        if values:
            output[key] = sum(values) / len(values)
    return output


def make_output_dir(args: argparse.Namespace) -> Path:
    run_name = args.run_name
    if not run_name:
        subset = (
            f'qps{args.max_queries_per_surface}'
            if args.max_queries_per_surface > 0
            else f'q{args.max_queries}'
            if args.max_queries > 0
            else 'qall'
        )
        run_name = (
            f'{safe_name(args.model_id)}_{subset}_d{args.max_docs_per_query}_'
            f'e{args.epochs}_{args.trainable_mode}_{dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
        )
    output_dir = args.output_root / safe_name(run_name)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.allow_existing_output:
        raise FileExistsError(f'output dir already exists: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def init_model(args: argparse.Namespace, device: str) -> tuple[Any, Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    dtype = resolve_torch_dtype(torch, args, device)
    model_kwargs: dict[str, Any] = {
        'local_files_only': True,
        'trust_remote_code': bool(args.trust_remote_code),
        'torch_dtype': dtype,
    }
    if args.attn_implementation != 'auto':
        model_kwargs['attn_implementation'] = args.attn_implementation
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path),
        local_files_only=True,
        trust_remote_code=bool(args.trust_remote_code),
    )
    raw_model = AutoModelForCausalLM.from_pretrained(str(args.model_path), **model_kwargs)
    raw_model.to(device)
    raw_model.config.use_cache = False
    if args.gradient_checkpointing:
        raw_model.gradient_checkpointing_enable()
    trainable_info = set_trainable_parameters(raw_model, args)
    raw_model.train()
    model = torch.compile(raw_model) if args.compile else raw_model
    setattr(model, 'torch', torch)
    info = {
        'torch_dtype': str(dtype).replace('torch.', ''),
        'device': device,
        'attn_implementation': args.attn_implementation,
        'gradient_checkpointing': bool(args.gradient_checkpointing),
        'compile': bool(args.compile),
        'trainable': trainable_info,
    }
    return torch, tokenizer, raw_model, model, info


def train(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    random.seed(args.seed)
    output_dir = make_output_dir(args)
    metrics_path = output_dir / 'metrics.jsonl'
    progress_path = output_dir / 'progress.json'
    selected_examples_path = output_dir / 'selected_examples.jsonl'

    rows = load_slate_rows(args)
    examples, text_rows, selection_info = build_examples(rows, args)
    query_texts, doc_texts, text_coverage = load_texts(
        rows=text_rows,
        top_k=args.max_docs_per_query,
        beir_root=args.beir_root,
        m150_root=args.m150_root,
        surface_roots=SURFACE_ROOTS,
        prefer_surface_roots=True,
    )
    examples, text_filter_info = filter_examples_with_texts(examples, query_texts, doc_texts)
    if not examples:
        raise RuntimeError('no trainable examples after text loading')

    device = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '' else 'cuda'
    import torch

    if not torch.cuda.is_available():
        device = 'cpu'
    if device == 'cuda':
        torch.cuda.set_device(0)

    torch_module, tokenizer, raw_model, model, model_info = init_model(args, device)
    student = QwenYesNoStudent(tokenizer, model, args, device, torch_module)
    trainable_params = [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
    optimizer_kwargs: dict[str, Any] = {
        'lr': args.learning_rate,
        'weight_decay': args.weight_decay,
    }
    optimizer_info: dict[str, Any] = {
        'name': 'AdamW',
        'fused_requested': bool(args.adamw_fused),
        'foreach_requested': bool(args.adamw_foreach),
        'fused': False,
        'foreach': False,
    }
    if device == 'cuda' and bool(args.adamw_fused):
        optimizer_kwargs['fused'] = True
        optimizer_info['fused'] = True
    elif bool(args.adamw_foreach):
        optimizer_kwargs['foreach'] = True
        optimizer_info['foreach'] = True
    try:
        optimizer = torch_module.optim.AdamW(trainable_params, **optimizer_kwargs)
    except TypeError as error:
        if 'fused' not in optimizer_kwargs and 'foreach' not in optimizer_kwargs:
            raise
        optimizer_info['fallback_reason'] = str(error)
        optimizer_info['fused'] = False
        optimizer_info['foreach'] = False
        optimizer_kwargs.pop('fused', None)
        optimizer_kwargs.pop('foreach', None)
        optimizer = torch_module.optim.AdamW(trainable_params, **optimizer_kwargs)

    selected_rows_for_record: list[dict[str, Any]] = []
    for example in examples:
        selected_rows_for_record.append({
            'surface': example['surface'],
            'query_id': example['query_id'],
            'teacher_label': example['teacher_label'],
            'doc_ids': [candidate.get('doc_id') for candidate in example['selected_candidates']],
            'reasons_by_doc': example['selected_reasons_by_doc'],
        })
    write_jsonl(selected_examples_path, selected_rows_for_record)

    config = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'git_sha': git_sha(),
        'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'output_dir': str(output_dir),
        'train_slate': str(args.train_slate),
        'base_model_path': str(args.model_path),
        'examples': len(examples),
        'selection': selection_info,
        'text_coverage': text_coverage,
        'text_filter': text_filter_info,
        'model': model_info,
        'optimizer': optimizer_info,
        'score_definition': 'Qwen yes/no prompt; score=log P(yes) over {no,yes}; suffix preserved',
        'primary_objective': (
            'depth100 teacher distillation with explicit B800 top20 judged-positive '
            'pairwise preservation loss'
        ),
    }
    write_json(output_dir / 'config.json', config)
    print(json.dumps({'event': 'config', **config}, ensure_ascii=False, sort_keys=True), flush=True)

    all_epoch_summaries: list[dict[str, Any]] = []
    global_query_step = 0
    optimizer.zero_grad(set_to_none=True)
    amp_dtype = (
        torch_module.bfloat16
        if model_info['torch_dtype'] == 'bfloat16'
        else torch_module.float16
        if model_info['torch_dtype'] == 'float16'
        else torch_module.float32
    )
    amp_enabled = device == 'cuda' and amp_dtype in (torch_module.float16, torch_module.bfloat16)

    with metrics_path.open('w', encoding='utf-8') as metrics_handle:
        for epoch in range(1, args.epochs + 1):
            epoch_examples = list(examples)
            random.Random(args.seed + epoch).shuffle(epoch_examples)
            epoch_metrics: list[dict[str, float]] = []
            for index, example in enumerate(epoch_examples, start=1):
                query_id = str(example['query_id'])
                query_text = query_texts[query_id]
                selected_candidates = example['selected_candidates']
                doc_ids = [str(candidate.get('doc_id') or '') for candidate in selected_candidates]
                doc_batch = [doc_texts[doc_id] for doc_id in doc_ids]
                context = (
                    torch_module.autocast(device_type='cuda', dtype=amp_dtype)
                    if amp_enabled
                    else nullcontext()
                )
                with context:
                    scores = student.score_docs(query_text, doc_batch)
                    loss, metric_row = compute_losses(
                        scores=scores,
                        selected_candidates=selected_candidates,
                        args=args,
                        torch=torch_module,
                        device=device,
                    )
                    if bool(args.fail_on_nonfinite_loss) and (
                        not bool(torch_module.isfinite(scores).all().detach().cpu().item())
                        or not bool(torch_module.isfinite(loss).detach().cpu().item())
                    ):
                        raise FloatingPointError(
                            f'non-finite score/loss at epoch={epoch} '
                            f'query_index={index} query_id={query_id}'
                        )
                    scaled_loss = loss / max(1, args.grad_accum_steps)
                scaled_loss.backward()
                global_query_step += 1
                if global_query_step % max(1, args.grad_accum_steps) == 0:
                    if args.max_grad_norm > 0:
                        torch_module.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                metric_row.update({
                    'epoch': epoch,
                    'epoch_query_index': index,
                    'global_query_step': global_query_step,
                    'surface': example['surface'],
                    'query_id': query_id,
                    'selected_docs': len(selected_candidates),
                })
                epoch_metrics.append(metric_row)
                should_log = index == 1 or index == len(epoch_examples) or index % max(1, args.log_every) == 0
                if should_log:
                    rolling = aggregate_metric_rows(epoch_metrics[-max(1, args.log_every):])
                    log_row = {
                        'event': 'train_progress',
                        'time': dt.datetime.now(dt.timezone.utc).isoformat(),
                        'epoch': epoch,
                        'epoch_query_index': index,
                        'epoch_queries': len(epoch_examples),
                        'global_query_step': global_query_step,
                        'rolling': rolling,
                    }
                    metrics_handle.write(json.dumps(log_row, ensure_ascii=False, sort_keys=True) + '\n')
                    metrics_handle.flush()
                    write_json(progress_path, log_row)
                    print(json.dumps(log_row, ensure_ascii=False, sort_keys=True), flush=True)

            if global_query_step % max(1, args.grad_accum_steps) != 0:
                if args.max_grad_norm > 0:
                    torch_module.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_summary = {
                'epoch': epoch,
                'queries': len(epoch_examples),
                'metrics': aggregate_metric_rows(epoch_metrics),
            }
            all_epoch_summaries.append(epoch_summary)
            metrics_handle.write(
                json.dumps({'event': 'epoch_summary', **epoch_summary}, ensure_ascii=False, sort_keys=True) + '\n'
            )
            metrics_handle.flush()
            print(json.dumps({'event': 'epoch_summary', **epoch_summary}, ensure_ascii=False, sort_keys=True), flush=True)

    checkpoint_dir = None
    if not args.skip_checkpoint_save:
        checkpoint_dir = output_dir / 'checkpoint-final'
        checkpoint_dir.mkdir(parents=False, exist_ok=False)
        raw_model.save_pretrained(str(checkpoint_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(checkpoint_dir))
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'output_dir': str(output_dir),
        'checkpoint_dir': str(checkpoint_dir) if checkpoint_dir is not None else None,
        'checkpoint_save_skipped': bool(args.skip_checkpoint_save),
        'metrics_path': str(metrics_path),
        'progress_path': str(progress_path),
        'selected_examples_path': str(selected_examples_path),
        'epochs': all_epoch_summaries,
        'examples': len(examples),
        'model': model_info,
        'config_path': str(output_dir / 'config.json'),
    }
    write_json(output_dir / 'summary.json', summary)
    print(json.dumps({'event': 'done', **summary}, ensure_ascii=False, sort_keys=True), flush=True)
    return summary


def main() -> int:
    args = parse_args()
    train(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
