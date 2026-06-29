#!/usr/bin/env python3
"""M500 retrieval-aware PPLX trim probe.

M500 tests whether the PPLX embedding model has intermediate representations
that preserve dense retrieval geometry and deterministic posting structure.

This is a read-only diagnostic. It does not train or prune the model yet.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    summarize,
    write_json,
)
from research_sae_m401_structural_dense_tail_distillation import build_targets


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m500-retrieval-aware-pplx-trim')
DEFAULT_TASKS = 'FiQA2018'
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
TASK_ALIASES = {
    'arguana': 'ArguAna',
    'cqadupstack_gaming': 'CQADupstackGamingRetrieval',
    'cqadupstack-gaming': 'CQADupstackGamingRetrieval',
    'cqadupstackgamingretrieval': 'CQADupstackGamingRetrieval',
    'cqadupstack_unix': 'CQADupstackUnixRetrieval',
    'cqadupstack-unix': 'CQADupstackUnixRetrieval',
    'cqadupstackunixretrieval': 'CQADupstackUnixRetrieval',
    'fiqa': 'FiQA2018',
    'fiqa2018': 'FiQA2018',
    'scidocs': 'SCIDOCS',
    'touche': 'Touche2020Retrieval.v3',
    'touche2020': 'Touche2020Retrieval.v3',
    'trec-covid': 'TRECCOVID',
    'treccovid': 'TRECCOVID',
    'webis-touche2020': 'Touche2020Retrieval.v3',
}


@dataclass(frozen=True)
class EncodedCandidate:
    matrix: np.ndarray
    name: str


@dataclass(frozen=True)
class HiddenBatch:
    attention_mask: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class PostingTensors:
    doc_coord: np.ndarray
    doc_sketch: np.ndarray
    query_coord: np.ndarray
    query_sketch: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M500 retrieval-aware PPLX trim probe.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--torch-dtype', default='auto')
    parser.add_argument('--query-prefix', default='')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--sample-docs', type=int, default=512)
    parser.add_argument('--sample-queries', type=int, default=96)
    parser.add_argument('--layers', default='auto')
    parser.add_argument('--pools', default='mean,last')
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=500)
    parser.add_argument('--report-name', default='m500_pplx_trim_probe.md')
    parser.add_argument('--json-name', default='m500_pplx_trim_probe.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m500] {message}', flush=True)


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0e-12)
    return (values / norms).astype(np.float32)


def sample_indices(
    count: int,
    limit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if limit <= 0 or count <= limit:
        return np.arange(count, dtype=np.int64)
    values = rng.choice(count, size=limit, replace=False)
    return np.asarray(sorted(values.tolist()), dtype=np.int64)


def mse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.square(left.astype(np.float32) - right.astype(np.float32))))


def row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_norm * right_norm, 1.0e-12)
    values = np.sum(left * right, axis=1) / denom
    return float(np.mean(values))


def active_jaccard(
    left: np.ndarray,
    right: np.ndarray,
    active_dims: int,
) -> float:
    left_indices = np.argpartition(np.abs(left), -active_dims, axis=1)[:, -active_dims:]
    right_indices = np.argpartition(np.abs(right), -active_dims, axis=1)[:, -active_dims:]
    scores = []
    for left_row, right_row in zip(left_indices, right_indices, strict=True):
        left_set = set(left_row.tolist())
        right_set = set(right_row.tolist())
        union = left_set | right_set
        if not union:
            scores.append(1.0)
        else:
            scores.append(len(left_set & right_set) / len(union))
    return float(np.mean(scores)) if scores else 0.0


def parse_int_csv(raw: str) -> list[int]:
    values = []
    for item in raw.split(','):
        item = item.strip()
        if item:
            values.append(int(item))
    return values


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def normalize_task_name(raw: str) -> str:
    key = raw.strip()
    return TASK_ALIASES.get(key.lower(), key)


def resolve_task_roots(
    task_names: Sequence[str],
    *,
    shared_root: Path,
) -> list[tuple[str, Path]]:
    roots = []
    for raw in task_names:
        task = normalize_task_name(raw)
        task_root = shared_root / task
        if not task_root.exists():
            raise FileNotFoundError(f'missing task root: {task_root}')
        roots.append((task, task_root))
    return roots


def resolve_dtype(raw: str) -> torch.dtype | None:
    value = raw.strip().lower()
    if value in {'', 'auto'}:
        return None
    if value in {'fp32', 'float32'}:
        return torch.float32
    if value in {'fp16', 'float16'}:
        return torch.float16
    if value in {'bf16', 'bfloat16'}:
        return torch.bfloat16
    raise ValueError(f'unsupported torch dtype: {raw}')


def resolve_device(raw: str) -> torch.device:
    if raw == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(raw)


def load_hidden_model(args: argparse.Namespace) -> tuple[Any, Any, torch.device]:
    from transformers import AutoModel, AutoTokenizer

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.torch_dtype)
    attention = os.environ.get('SAE_ATTENTION_IMPLEMENTATION', 'eager')
    kwargs: dict[str, Any] = {
        'attn_implementation': attention,
        'trust_remote_code': True,
    }
    if dtype is not None:
        kwargs['torch_dtype'] = dtype
    try:
        model = AutoModel.from_pretrained(args.model_name, **kwargs)
    except Exception:
        kwargs['attn_implementation'] = 'eager'
        model = AutoModel.from_pretrained(args.model_name, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def collect_hidden_batches(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
    query: bool,
) -> list[HiddenBatch]:
    batches = []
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
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(**encoded, output_hidden_states=True)
        hidden = tuple(item.detach().cpu().float() for item in output.hidden_states)
        batches.append(
            HiddenBatch(
                attention_mask=encoded['attention_mask'].detach().cpu(),
                hidden_states=hidden,
            ),
        )
    return batches


def auto_layers(layer_count: int) -> list[int]:
    candidates = {
        0,
        max(0, layer_count // 4),
        max(0, layer_count // 2),
        max(0, (layer_count * 3) // 4),
        max(0, layer_count - 1),
    }
    return sorted(candidates)


def resolve_layers(raw: str, layer_count: int) -> list[int]:
    if raw.strip().lower() == 'auto':
        return auto_layers(layer_count)
    layers = []
    for item in parse_int_csv(raw):
        if item < 0:
            item = layer_count + item
        if item < 0 or item >= layer_count:
            raise ValueError(f'layer out of range: {item} / {layer_count}')
        layers.append(item)
    return sorted(set(layers))


def pool_hidden(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    pool: str,
) -> np.ndarray:
    mask = attention_mask.to(hidden.dtype)
    if pool == 'mean':
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        values = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
    elif pool == 'cls':
        values = hidden[:, 0, :]
    elif pool == 'last':
        lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
        rows = torch.arange(hidden.shape[0], dtype=torch.long)
        values = hidden[rows, lengths.long(), :]
    else:
        raise ValueError(f'unknown pool: {pool}')
    return values.detach().cpu().numpy().astype(np.float32)


def materialize_hidden_candidate(
    batches: Sequence[HiddenBatch],
    *,
    layer: int,
    pool: str,
) -> np.ndarray:
    chunks = []
    for batch in batches:
        chunks.append(
            pool_hidden(
                batch.hidden_states[layer],
                batch.attention_mask,
                pool,
            ),
        )
    return l2_normalize(np.concatenate(chunks, axis=0))


def centered_pearson(left: np.ndarray, right: np.ndarray) -> float:
    x = left.reshape(-1).astype(np.float64)
    y = right.reshape(-1).astype(np.float64)
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1.0e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def topk_overlap(
    teacher_scores: np.ndarray,
    candidate_scores: np.ndarray,
    *,
    top_k: int,
) -> float:
    k = min(top_k, teacher_scores.shape[1])
    if k <= 0:
        return 0.0
    teacher_top = np.argpartition(teacher_scores, -k, axis=1)[:, -k:]
    candidate_top = np.argpartition(candidate_scores, -k, axis=1)[:, -k:]
    overlaps = []
    for left, right in zip(teacher_top, candidate_top, strict=True):
        overlaps.append(len(set(left.tolist()) & set(right.tolist())) / k)
    return float(np.mean(overlaps)) if overlaps else 0.0


def evaluate_candidate(
    *,
    name: str,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    teacher_doc_matrix: np.ndarray,
    teacher_query_matrix: np.ndarray,
    materialized_doc_matrix: np.ndarray,
    materialized_query_matrix: np.ndarray,
    targets: Any,
    doc_indices: np.ndarray,
    query_indices: np.ndarray,
    top_k_values: Sequence[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    tensors = postprocess_encoded(
        doc_matrix=doc_matrix,
        query_matrix=query_matrix,
        targets=targets,
        args=args,
    )
    teacher_scores = materialized_query_matrix @ materialized_doc_matrix.T
    candidate_scores = query_matrix @ doc_matrix.T
    full_scores = teacher_query_matrix @ teacher_doc_matrix.T
    doc_target_coord = targets.doc_rot[doc_indices]
    query_target_coord = targets.query_rot[query_indices]
    doc_target_active = hard_topk_np(doc_target_coord, args.active_dims)
    metrics: dict[str, Any] = {
        'doc_cosine_vs_full': row_cosine(doc_matrix, teacher_doc_matrix),
        'doc_cosine_vs_materialized': row_cosine(
            doc_matrix,
            materialized_doc_matrix,
        ),
        'doc_coord_cosine': row_cosine(tensors.doc_coord, doc_target_coord),
        'doc_coord_mse': mse(tensors.doc_coord, doc_target_coord),
        'doc_dense_mse_vs_materialized': mse(
            doc_matrix,
            materialized_doc_matrix,
        ),
        'doc_posting_active_jaccard': active_jaccard(
            tensors.doc_coord,
            doc_target_coord,
            args.active_dims,
        ),
        'doc_sketch_cosine': row_cosine(
            tensors.doc_sketch,
            (doc_target_coord - doc_target_active) @ targets.projection,
        ),
        'name': name,
        'query_cosine_vs_full': row_cosine(query_matrix, teacher_query_matrix),
        'query_cosine_vs_materialized': row_cosine(
            query_matrix,
            materialized_query_matrix,
        ),
        'query_coord_cosine': row_cosine(
            tensors.query_coord,
            query_target_coord,
        ),
        'query_coord_mse': mse(tensors.query_coord, query_target_coord),
        'query_dense_mse_vs_materialized': mse(
            query_matrix,
            materialized_query_matrix,
        ),
        'query_posting_active_jaccard': active_jaccard(
            tensors.query_coord,
            query_target_coord,
            args.active_dims,
        ),
        'query_sketch_cosine': row_cosine(
            tensors.query_sketch,
            query_target_coord @ targets.projection,
        ),
        'score_pearson_vs_full': centered_pearson(
            candidate_scores,
            full_scores,
        ),
        'score_pearson_vs_materialized': centered_pearson(
            candidate_scores,
            teacher_scores,
        ),
    }
    for top_k in top_k_values:
        metrics[f'top{top_k}_overlap_vs_full'] = topk_overlap(
            full_scores,
            candidate_scores,
            top_k=top_k,
        )
        metrics[f'top{top_k}_overlap_vs_materialized'] = topk_overlap(
            teacher_scores,
            candidate_scores,
            top_k=top_k,
        )
    return metrics


def hard_topk_np(matrix: np.ndarray, active_dims: int) -> np.ndarray:
    if active_dims <= 0 or active_dims >= matrix.shape[1]:
        return matrix.astype(np.float32, copy=True)
    output = np.zeros_like(matrix, dtype=np.float32)
    indices = np.argpartition(np.abs(matrix), -active_dims, axis=1)[:, -active_dims:]
    rows = np.arange(matrix.shape[0])[:, None]
    output[rows, indices] = matrix[rows, indices]
    return output


def postprocess_encoded(
    *,
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    targets: Any,
    args: argparse.Namespace,
) -> PostingTensors:
    doc_coord = (doc_matrix @ targets.rotation).astype(np.float32)
    query_coord = (query_matrix @ targets.rotation).astype(np.float32)
    doc_active = hard_topk_np(doc_coord, args.active_dims)
    doc_sketch = ((doc_coord - doc_active) @ targets.projection).astype(np.float32)
    query_sketch = (query_coord @ targets.projection).astype(np.float32)
    return PostingTensors(
        doc_coord=doc_coord,
        doc_sketch=doc_sketch,
        query_coord=query_coord,
        query_sketch=query_sketch,
    )


def run_task(
    task_name: str,
    task_root: Path,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    log(f'{task_name}: load materialized rows')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    train_queries = np.arange(len(queries.ids), dtype=np.int64)
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task_name,
    )
    rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name))
    doc_indices = sample_indices(len(documents.ids), args.sample_docs, rng)
    query_indices = sample_indices(len(queries.ids), args.sample_queries, rng)
    doc_texts = [documents.texts[int(index)] for index in doc_indices.tolist()]
    query_texts = [queries.texts[int(index)] for index in query_indices.tolist()]
    materialized_docs = l2_normalize(documents.matrix[doc_indices])
    materialized_queries = l2_normalize(queries.matrix[query_indices])

    # The materialized task matrices are the official PPLX dense teacher.
    # Avoid requiring sentence-transformers inside the probe container.
    full_docs = materialized_docs
    full_queries = materialized_queries

    log(f'{task_name}: load hidden-state model')
    tokenizer, hidden_model, device = load_hidden_model(args)
    log(f'{task_name}: collect document hidden states')
    doc_batches = collect_hidden_batches(
        doc_texts,
        tokenizer=tokenizer,
        model=hidden_model,
        device=device,
        args=args,
        query=False,
    )
    log(f'{task_name}: collect query hidden states')
    query_batches = collect_hidden_batches(
        query_texts,
        tokenizer=tokenizer,
        model=hidden_model,
        device=device,
        args=args,
        query=True,
    )
    del hidden_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    layer_count = len(doc_batches[0].hidden_states)
    layers = resolve_layers(args.layers, layer_count)
    pools = parse_csv(args.pools)
    top_k_values = parse_int_csv(args.top_k_values)
    primary_top_key = f'top{max(top_k_values)}_overlap_vs_materialized'
    candidates = []
    query_candidates: dict[str, np.ndarray] = {}
    for layer in layers:
        for pool in pools:
            name = f'layer{layer:02d}_{pool}'
            log(f'{task_name}: evaluate {name}')
            candidates.append(
                EncodedCandidate(
                    name=name,
                    matrix=materialize_hidden_candidate(
                        doc_batches,
                        layer=layer,
                        pool=pool,
                    ),
                ),
            )
            query_candidates[name] = materialize_hidden_candidate(
                query_batches,
                layer=layer,
                pool=pool,
            )

    rows = []
    for candidate in candidates:
        rows.append(
            evaluate_candidate(
                name=candidate.name,
                doc_matrix=candidate.matrix,
                query_matrix=query_candidates[candidate.name],
                teacher_doc_matrix=full_docs,
                teacher_query_matrix=full_queries,
                materialized_doc_matrix=materialized_docs,
                materialized_query_matrix=materialized_queries,
                targets=targets,
                doc_indices=doc_indices,
                query_indices=query_indices,
                top_k_values=top_k_values,
                args=args,
            ),
        )
    best = max(
        rows,
        key=lambda row: (
            float(row.get(primary_top_key, 0.0)),
            float(row['query_cosine_vs_materialized']),
            float(row['doc_cosine_vs_materialized']),
        ),
    )
    return {
        'best_candidate': best['name'],
        'candidate_rows': rows,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'layer_count': layer_count,
        'layers': layers,
        'pools': pools,
        'primary_top_key': primary_top_key,
        'sample_docs': int(len(doc_indices)),
        'sample_queries': int(len(query_indices)),
        'split': 'sample_probe',
        'subset': 'default',
        'task': task_name,
        'task_root': str(task_root),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M500 Retrieval-Aware PPLX Trim Probe',
        '',
        'M500 tests whether intermediate PPLX representations preserve dense',
        'retrieval geometry and deterministic posting structure.',
        '',
        '## Config',
        '',
        f"- Model: `{payload['config']['model_name']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Device: `{payload['config']['device']}`",
        f"- Samples: docs `{payload['config']['sample_docs']}`, "
        f"queries `{payload['config']['sample_queries']}`",
        f"- Layers: `{payload['config']['layers']}`",
        f"- Pools: `{payload['config']['pools']}`",
        '',
        '## Best Candidate Per Task',
        '',
        '| Task | Best | Layers | Pools | Seconds |',
        '| --- | --- | ---: | --- | ---: |',
    ]
    for unit in payload['units']:
        lines.append(
            f"| `{unit['task']}` | `{unit['best_candidate']}` | "
            f"{int(unit['layer_count'])} | `{','.join(unit['pools'])}` | "
            f"{float(unit['elapsed_seconds']):.1f} |",
        )
    top_label = 'TopK Overlap'
    if payload['units']:
        top_key = str(
            payload['units'][0].get(
                'primary_top_key',
                'top100_overlap_vs_materialized',
            ),
        )
        top_label = top_key.replace('_overlap_vs_materialized', ' Overlap')
    lines.extend([
        '',
        '## Candidate Matrix',
        '',
        (
            f'| Task | Candidate | Doc Cos | Query Cos | {top_label} | '
            'Doc Active J | Query Active J | Score Pearson |'
        ),
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        top_key = str(unit.get('primary_top_key', 'top100_overlap_vs_materialized'))
        rows = sorted(
            unit['candidate_rows'],
            key=lambda row: (
                -float(row.get(top_key, 0.0)),
                -float(row['query_cosine_vs_materialized']),
                row['name'],
            ),
        )
        for row in rows:
            lines.append(
                f"| `{unit['task']}` | `{row['name']}` | "
                f"{float(row['doc_cosine_vs_materialized']):.5f} | "
                f"{float(row['query_cosine_vs_materialized']):.5f} | "
                f"{float(row.get(top_key, 0.0)):.5f} | "
                f"{float(row['doc_posting_active_jaccard']):.5f} | "
                f"{float(row['query_posting_active_jaccard']):.5f} | "
                f"{float(row['score_pearson_vs_materialized']):.5f} |",
            )
    lines.extend([
        '',
        '## Reading',
        '',
        'This probe does not prove that the model can be physically truncated.',
        'It identifies whether intermediate representations are worth turning',
        'into a real layer-trim or structured-prune experiment.',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    tasks = parse_csv(args.tasks)
    task_roots = resolve_task_roots(tasks, shared_root=args.shared_root)
    units = [
        run_task(task_name, task_root, args=args)
        for task_name, task_root in task_roots
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'batch_size': args.batch_size,
            'device': args.device,
            'layers': args.layers,
            'max_seq_length': args.max_seq_length,
            'model_name': args.model_name,
            'pools': args.pools,
            'query_prefix': args.query_prefix,
            'sample_docs': args.sample_docs,
            'sample_queries': args.sample_queries,
            'seed': args.seed,
            'shared_root': str(args.shared_root),
            'tasks': tasks,
            'torch_dtype': args.torch_dtype,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize([]),
        'units': units,
    }
    output_root = args.output_root
    write_json(output_root / args.json_name, payload)
    render_markdown(output_root / args.report_name, payload)
    log(f'wrote {output_root / args.json_name}')
    log(f'wrote {output_root / args.report_name}')


if __name__ == '__main__':
    main()
