#!/usr/bin/env python3
"""M531 corpus denseout cache builder.

M530 showed that repeated PPLX encoding dominates iteration cost.  M531
materializes the first-stage corpus product once:

    document text -> raw PPLX denseout
    materialized dense row -> teacher dense/posting surface

The cache is document-only by default.  Queries, qrels, BM25, and ranking
losses are not used.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m526_corpus_posting_teacher_fit as m526
import research_sae_m527_dense_surface_alignment as m527
import research_sae_m530_corpus_denseout_product_distill as m530
from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    load_matrix_rows,
    write_json,
)
from research_sae_m506_pplx_posting_adapter import (
    parse_csv,
    safe_normalize,
    teacher_surface,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m531-corpus-denseout-cache')
DEFAULT_MODEL_NAME = 'perplexity-ai/pplx-embed-v1-0.6B'
DEFAULT_TASKS = 'fiqa,arguana,scidocs,trec-covid'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M531 corpus denseout/product cache.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--model-name', default=DEFAULT_MODEL_NAME)
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--fix-mistral-regex', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-surface', default='row_int8')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=8192)
    parser.add_argument('--eval-doc-rows', type=int, default=2048)
    parser.add_argument('--encode-batch-size', type=int, default=16)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=5310)
    parser.add_argument('--json-name', default='m531_corpus_denseout_cache.json')
    parser.add_argument('--report-name', default='m531_corpus_denseout_cache.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m531] {message}', flush=True)


def split_for_task(
    count: int,
    *,
    args: argparse.Namespace,
    task: str,
    task_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    return m526.split_doc_indices(
        count,
        eval_limit=args.eval_doc_rows,
        seed=args.seed + task_index + sum(ord(ch) for ch in task),
        train_limit=args.max_doc_rows_per_task,
    )


def encode_indices(
    indices: np.ndarray,
    texts: Sequence[str],
    *,
    args: argparse.Namespace,
    model: Any,
    tokenizer: Any,
) -> np.ndarray:
    selected = [texts[int(index)] for index in indices.tolist()]
    return m527.encode_texts(
        selected,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )


def task_cache_path(output_root: Path, task: str) -> Path:
    safe = task.replace('/', '_').replace(':', '_')
    return output_root / f'{safe}_denseout_cache.npz'


def build_task_cache(
    task: str,
    root: Path,
    task_index: int,
    *,
    args: argparse.Namespace,
    model: Any,
    tokenizer: Any,
) -> dict[str, Any]:
    rows = load_matrix_rows(root / 'documents.jsonl')
    teacher = teacher_surface(args.teacher_surface, safe_normalize(rows.matrix))
    train_indices, eval_indices = split_for_task(
        len(rows.ids),
        args=args,
        task=task,
        task_index=task_index,
    )
    log(
        f'{task}: encode train_docs={len(train_indices)} '
        f'eval_docs={len(eval_indices)}',
    )
    raw_train = encode_indices(
        train_indices,
        rows.texts,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    raw_eval = encode_indices(
        eval_indices,
        rows.texts,
        args=args,
        model=model,
        tokenizer=tokenizer,
    )
    teacher_train = teacher[train_indices].astype(np.float32, copy=False)
    teacher_eval = teacher[eval_indices].astype(np.float32, copy=False)
    path = task_cache_path(args.output_root, task)
    np.savez_compressed(
        path,
        doc_eval_indices=eval_indices.astype(np.int64),
        doc_raw_eval=raw_eval.astype(np.float32),
        doc_raw_train=raw_train.astype(np.float32),
        doc_teacher_eval=teacher_eval,
        doc_teacher_train=teacher_train,
        doc_train_indices=train_indices.astype(np.int64),
    )
    raw_metrics = m530.metrics_for(raw_eval, teacher_eval, args.active_dims)
    return {
        'cache_path': str(path),
        'eval_docs': int(len(eval_indices)),
        'raw_eval': raw_metrics,
        'task': task,
        'train_docs': int(len(train_indices)),
    }


def macro_metrics(units: Sequence[dict[str, Any]]) -> dict[str, float]:
    rows = [unit['raw_eval'] for unit in units]
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in sorted(rows[0])
    } if rows else {}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['raw_macro']
    lines = [
        '# M531 Corpus Denseout Cache',
        '',
        'M531 materializes document-only raw PPLX denseout and teacher dense',
        'surfaces for first-stage product distillation. Queries, qrels, BM25,',
        'and ranking losses are not used.',
        '',
        '## Macro Raw Baseline',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(macro.items()):
        lines.append(f'| `{key}` | {float(value):.6f} |')
    lines.extend([
        '',
        '## Task Caches',
        '',
        '| Task | Train Docs | Eval Docs | Active Recall | Cosine | Cache |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for unit in payload['units']:
        raw = unit['raw_eval']
        lines.append(
            f"| `{unit['task']}` | {unit['train_docs']} | "
            f"{unit['eval_docs']} | {raw['active_recall']:.5f} | "
            f"{raw['cosine']:.5f} | `{unit['cache_path']}` |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    tokenizer, model = m527.build_raw_model(args)
    task_roots = m530.resolve_task_roots(
        parse_csv(args.tasks),
        shared_root=args.shared_root,
    )
    units = [
        build_task_cache(
            task,
            root,
            index,
            args=args,
            model=model,
            tokenizer=tokenizer,
        )
        for index, (task, root) in enumerate(task_roots)
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'eval_doc_rows': args.eval_doc_rows,
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'model_name': args.model_name,
            'model_revision': args.model_revision,
            'shared_root': str(args.shared_root),
            'tasks': [task for task, _root in task_roots],
            'teacher_surface': args.teacher_surface,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {'raw_macro': macro_metrics(units)},
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
