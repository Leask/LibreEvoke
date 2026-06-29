#!/usr/bin/env python3
"""M505 model-side PPLX compression probe.

M504 proved that row-wise int8 output/index compression is dense-equivalent.
M505 moves one layer earlier: can a compressed or lower-precision PPLX model
reproduce the materialized dense teacher well enough to keep that row-int8
surface?

This is a read-only gate. It does not train, save, or rewrite model weights.
Unavailable quantization backends are recorded as failed modes instead of
blocking the run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    write_json,
)
from research_sae_m500_retrieval_aware_pplx_trim import (
    centered_pearson,
    l2_normalize,
    parse_csv,
    row_cosine,
    sample_indices,
    topk_overlap,
)
from research_sae_m501_final_surface_compression import quantize_symmetric


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m505-model-side-compression-probe')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class TaskSample:
    doc_indices: np.ndarray
    doc_matrix: np.ndarray
    doc_texts: list[str]
    query_indices: np.ndarray
    query_matrix: np.ndarray
    query_texts: list[str]
    task: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M505 model-side PPLX compression probe.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        '--modes',
        default='bf16,fp32,fp16,dynamic_int8_cpu,bnb_int8,bnb_int4',
    )
    parser.add_argument('--pools', default='mean')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--sample-docs', type=int, default=256)
    parser.add_argument('--sample-queries', type=int, default=64)
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--query-prefix', default='')
    parser.add_argument('--seed', type=int, default=505)
    parser.add_argument('--json-name', default='m505_model_side_compression_probe.json')
    parser.add_argument('--report-name', default='m505_model_side_compression_probe.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m505] {message}', flush=True)


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def resolve_task_roots(raw_tasks: str, *, shared_root: Path) -> list[Path]:
    roots = []
    for task in parse_csv(raw_tasks):
        root = shared_root / task
        if not root.exists():
            raise FileNotFoundError(f'missing task root: {root}')
        roots.append(root)
    return roots


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(',') if item.strip()]


def load_task_sample(
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> TaskSample:
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_root.name))
    doc_indices = sample_indices(len(documents.ids), args.sample_docs, rng)
    query_indices = sample_indices(len(queries.ids), args.sample_queries, rng)
    return TaskSample(
        doc_indices=doc_indices,
        doc_matrix=l2_normalize(documents.matrix[doc_indices]),
        doc_texts=[documents.texts[int(index)] for index in doc_indices.tolist()],
        query_indices=query_indices,
        query_matrix=l2_normalize(queries.matrix[query_indices]),
        query_texts=[queries.texts[int(index)] for index in query_indices.tolist()],
        task=task_root.name,
    )


def mode_dtype(mode: str) -> torch.dtype | None:
    if mode == 'bf16':
        return torch.bfloat16
    if mode == 'fp16':
        return torch.float16
    if mode == 'fp32':
        return torch.float32
    return None


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def load_model_for_mode(
    mode: str,
    *,
    args: argparse.Namespace,
) -> tuple[Any, Any, torch.device]:
    target_device = resolve_device(args.device)

    if mode == 'st_int8':
        if not has_module('sentence_transformers'):
            raise RuntimeError('sentence_transformers is not installed')
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            args.model_name,
            device=str(target_device),
            trust_remote_code=True,
        )
        return None, model, target_device

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    attention = 'eager'
    kwargs: dict[str, Any] = {
        'attn_implementation': attention,
        'trust_remote_code': True,
    }

    if mode in {'bf16', 'fp16', 'fp32'}:
        dtype = mode_dtype(mode)
        if dtype is not None:
            kwargs['torch_dtype'] = dtype
        model = AutoModel.from_pretrained(args.model_name, **kwargs)
        model.to(target_device)
        model.eval()
        return tokenizer, model, target_device

    if mode == 'dynamic_int8_cpu':
        model = AutoModel.from_pretrained(args.model_name, torch_dtype=torch.float32, **kwargs)
        model.cpu()
        model.eval()
        quantize_dynamic = torch.ao.quantization.quantize_dynamic
        model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.eval()
        return tokenizer, model, torch.device('cpu')

    if mode in {'bnb_int8', 'bnb_int4'}:
        if not has_module('bitsandbytes'):
            raise RuntimeError('bitsandbytes is not installed')
        if not has_module('accelerate'):
            raise RuntimeError('accelerate is required for bitsandbytes loading')
        from transformers import BitsAndBytesConfig

        if mode == 'bnb_int8':
            quant_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quant_config = BitsAndBytesConfig(
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type='nf4',
                load_in_4bit=True,
            )
        model = AutoModel.from_pretrained(
            args.model_name,
            device_map='auto',
            quantization_config=quant_config,
            **kwargs,
        )
        model.eval()
        return tokenizer, model, target_device

    raise ValueError(f'unknown mode: {mode}')


def pool_output(
    output: Any,
    attention_mask: torch.Tensor,
    *,
    pool: str,
) -> np.ndarray:
    if getattr(output, 'hidden_states', None):
        hidden = output.hidden_states[-1]
    else:
        hidden = output.last_hidden_state
    if pool == 'mean':
        mask = attention_mask.to(hidden.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        values = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
    elif pool == 'last':
        lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
        rows = torch.arange(hidden.shape[0], dtype=torch.long, device=hidden.device)
        values = hidden[rows, lengths.long()]
    elif pool == 'cls':
        values = hidden[:, 0, :]
    else:
        raise ValueError(f'unknown pool: {pool}')
    return values.detach().cpu().float().numpy().astype(np.float32)


def model_device(model: Any, fallback: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def encode_texts(
    texts: Sequence[str],
    *,
    args: argparse.Namespace,
    model: Any,
    pool: str,
    query: bool,
    tokenizer: Any,
    fallback_device: torch.device,
) -> np.ndarray:
    if tokenizer is None and hasattr(model, 'encode'):
        values = [text[:args.max_chars] for text in texts]
        if query and args.query_prefix:
            values = [f'{args.query_prefix}{text}' for text in values]
        encoded = model.encode(
            values,
            batch_size=args.batch_size,
            show_progress_bar=False,
        )
        return l2_normalize(np.asarray(encoded, dtype=np.float32))

    chunks = []
    for start in range(0, len(texts), args.batch_size):
        clipped = [text[:args.max_chars] for text in texts[start:start + args.batch_size]]
        if query and args.query_prefix:
            values = [f'{args.query_prefix}{text}' for text in clipped]
        else:
            values = clipped
        encoded = tokenizer(
            values,
            truncation=True,
            padding=True,
            max_length=args.max_seq_length,
            return_tensors='pt',
        )
        device = model_device(model, fallback_device)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded, output_hidden_states=True)
        chunks.append(pool_output(output, encoded['attention_mask'], pool=pool))
        del encoded, output
    return l2_normalize(np.concatenate(chunks, axis=0))


def evaluate_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    pool: str,
    sample: TaskSample,
) -> dict[str, Any]:
    started = time.perf_counter()
    row_name = f'{mode}_{pool}'
    tokenizer, model, device = load_model_for_mode(mode, args=args)
    doc_matrix = encode_texts(
        sample.doc_texts,
        args=args,
        model=model,
        pool=pool,
        query=False,
        tokenizer=tokenizer,
        fallback_device=device,
    )
    query_matrix = encode_texts(
        sample.query_texts,
        args=args,
        model=model,
        pool=pool,
        query=True,
        tokenizer=tokenizer,
        fallback_device=device,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not np.isfinite(doc_matrix).all() or not np.isfinite(query_matrix).all():
        return {
            'doc_nonfinite': int(np.size(doc_matrix) - np.isfinite(doc_matrix).sum()),
            'elapsed_seconds': round(time.perf_counter() - started, 3),
            'error': 'non-finite encoded vectors',
            'mode': row_name,
            'pool': pool,
            'base_mode': mode,
            'query_nonfinite': int(
                np.size(query_matrix) - np.isfinite(query_matrix).sum(),
            ),
            'status': 'failed',
        }

    if doc_matrix.shape[1] != sample.doc_matrix.shape[1]:
        return {
            'elapsed_seconds': round(time.perf_counter() - started, 3),
            'mode': row_name,
            'pool': pool,
            'base_mode': mode,
            'status': 'failed',
            'error': (
                f'dimension mismatch: model={doc_matrix.shape[1]} '
                f'teacher={sample.doc_matrix.shape[1]}'
            ),
        }

    teacher_scores = sample.query_matrix @ sample.doc_matrix.T
    candidate_scores = query_matrix @ doc_matrix.T
    teacher_row_int8_docs = quantize_symmetric(sample.doc_matrix, qmax=127)
    teacher_row_int8_queries = quantize_symmetric(sample.query_matrix, qmax=127)
    candidate_row_int8_docs = quantize_symmetric(doc_matrix, qmax=127)
    candidate_row_int8_queries = quantize_symmetric(query_matrix, qmax=127)
    teacher_row_int8_scores = teacher_row_int8_queries @ teacher_row_int8_docs.T
    candidate_row_int8_scores = candidate_row_int8_queries @ candidate_row_int8_docs.T

    metrics: dict[str, Any] = {
        'doc_cosine_vs_teacher': row_cosine(doc_matrix, sample.doc_matrix),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'mode': row_name,
        'pool': pool,
        'base_mode': mode,
        'query_cosine_vs_teacher': row_cosine(query_matrix, sample.query_matrix),
        'score_pearson_vs_teacher': centered_pearson(candidate_scores, teacher_scores),
        'status': 'ok',
    }
    for top_k in parse_int_csv(args.top_k_values):
        metrics[f'top{top_k}_overlap_vs_teacher'] = topk_overlap(
            teacher_scores,
            candidate_scores,
            top_k=top_k,
        )
        metrics[f'row_int8_top{top_k}_overlap_vs_teacher_row_int8'] = topk_overlap(
            teacher_row_int8_scores,
            candidate_row_int8_scores,
            top_k=top_k,
        )
    return metrics


def safe_evaluate_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    pool: str,
    sample: TaskSample,
) -> dict[str, Any]:
    row_name = f'{mode}_{pool}'
    try:
        log(f'{sample.task}: evaluate {row_name}')
        return evaluate_mode(args=args, mode=mode, pool=pool, sample=sample)
    except Exception as exc:  # noqa: BLE001 - failures are experiment evidence.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            'elapsed_seconds': 0.0,
            'error': repr(exc),
            'mode': row_name,
            'pool': pool,
            'base_mode': mode,
            'status': 'failed',
            'traceback': traceback.format_exc(limit=8),
        }


def average(values: Sequence[float]) -> float:
    return round(float(sum(values) / len(values)), 5) if values else 0.0


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_root.name}: load sample')
    sample = load_task_sample(task_root, args=args)
    rows = []
    for mode in parse_csv(args.modes):
        for pool in parse_csv(args.pools):
            rows.append(
                safe_evaluate_mode(
                    args=args,
                    mode=mode,
                    pool=pool,
                    sample=sample,
                ),
            )
    return {
        'doc_count': int(len(sample.doc_texts)),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'mode_rows': rows,
        'query_count': int(len(sample.query_texts)),
        'task': task_root.name,
    }


def metric(row: dict[str, Any], name: str) -> float:
    value = row.get(name)
    return float(value) if isinstance(value, (int, float)) else 0.0


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M505 Model-Side PPLX Compression Probe',
        '',
        'M505 checks whether lower-precision or quantized PPLX model loading can',
        'reproduce the materialized dense teacher before any posting adapter is',
        'trained.',
        '',
        '## Config',
        '',
        f"- Model: `{payload['config']['model_name']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Modes: `{', '.join(payload['config']['modes'])}`",
        f"- Pools: `{', '.join(payload['config']['pools'])}`",
        f"- Sample docs/query: `{payload['config']['sample_docs']}` / "
        f"`{payload['config']['sample_queries']}`",
        '',
        '## Macro',
        '',
        '| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for unit in payload['units']:
        for row in unit['mode_rows']:
            by_mode.setdefault(str(row['mode']), []).append(row)
    for mode, rows in by_mode.items():
        ok_rows = [row for row in rows if row.get('status') == 'ok']
        status = 'ok' if len(ok_rows) == len(rows) else 'failed'
        lines.append(
            f"| `{mode}` | `{status}` | "
            f"{average([metric(row, 'doc_cosine_vs_teacher') for row in ok_rows]):.5f} | "
            f"{average([metric(row, 'query_cosine_vs_teacher') for row in ok_rows]):.5f} | "
            f"{average([metric(row, 'score_pearson_vs_teacher') for row in ok_rows]):.5f} | "
            f"{average([metric(row, 'top100_overlap_vs_teacher') for row in ok_rows]):.5f} | "
            f"{average([metric(row, 'row_int8_top100_overlap_vs_teacher_row_int8') for row in ok_rows]):.5f} |",
        )

    failed = [
        row
        for unit in payload['units']
        for row in unit['mode_rows']
        if row.get('status') != 'ok'
    ]
    if failed:
        lines.extend(['', '## Failed Modes', ''])
        for row in failed:
            lines.append(f"- `{row['mode']}`: {row.get('error', 'unknown error')}")

    lines.extend(['', '## Per Task', ''])
    for unit in payload['units']:
        lines.extend(
            [
                f"### {unit['task']}",
                '',
                '| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |',
                '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
            ],
        )
        for row in unit['mode_rows']:
            lines.append(
                f"| `{row['mode']}` | `{row.get('status', 'unknown')}` | "
                f"{metric(row, 'doc_cosine_vs_teacher'):.5f} | "
                f"{metric(row, 'query_cosine_vs_teacher'):.5f} | "
                f"{metric(row, 'score_pearson_vs_teacher'):.5f} | "
                f"{metric(row, 'top100_overlap_vs_teacher'):.5f} | "
                f"{metric(row, 'row_int8_top100_overlap_vs_teacher_row_int8'):.5f} |",
            )
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_summary(units: Sequence[dict[str, Any]], elapsed_seconds: float) -> dict[str, Any]:
    modes = [
        row
        for unit in units
        for row in unit['mode_rows']
    ]
    ok = [row for row in modes if row.get('status') == 'ok']
    failed = [row for row in modes if row.get('status') != 'ok']
    return {
        'elapsed_seconds': round(elapsed_seconds, 3),
        'failed_modes': len(failed),
        'ok_modes': len(ok),
        'tasks': len(units),
        'total_modes': len(modes),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    task_roots = resolve_task_roots(args.tasks, shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for task_root in task_roots]
    elapsed_seconds = time.perf_counter() - started
    payload = {
        'config': {
            'batch_size': args.batch_size,
            'device': args.device,
            'max_seq_length': args.max_seq_length,
            'modes': parse_csv(args.modes),
            'model_name': args.model_name,
            'pools': parse_csv(args.pools),
            'sample_docs': args.sample_docs,
            'sample_queries': args.sample_queries,
            'shared_root': str(args.shared_root),
            'tasks': [root.name for root in task_roots],
            'top_k_values': parse_int_csv(args.top_k_values),
        },
        'elapsed_seconds': round(elapsed_seconds, 3),
        'summary': build_summary(units, elapsed_seconds),
        'units': units,
    }
    json_path = args.output_root / args.json_name
    report_path = args.output_root / args.report_name
    write_json(json_path, payload)
    render_markdown(report_path, payload)
    log(f'wrote {json_path}')
    log(f'wrote {report_path}')
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
