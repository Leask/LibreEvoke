#!/usr/bin/env python3
"""M537 cached overcomplete-output calibration diagnostic.

M536 trains the text encoder on a query-independent overcomplete product
surface.  M537 is a cheaper diagnostic using M531 cached raw/teacher denseout
pairs.  It asks whether a simple output-space calibration can improve
overcomplete teacher support retention before spending more GPU on text-model
fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m537-cached-overcomplete-calibration')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M537 cached overcomplete calibration diagnostic.',
    )
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--local-cache-dir', type=Path, default=None)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--teacher-active-dims', type=int, default=128)
    parser.add_argument('--prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--ridge-lambda', type=float, default=1.0e-2)
    parser.add_argument('--json-name', default='m537_cached_calibration.json')
    parser.add_argument('--report-name', default='m537_cached_calibration.md')
    return parser.parse_args()


def parse_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(',') if item.strip()]


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def resolve_cache_path(unit: dict[str, Any], args: argparse.Namespace) -> Path:
    path = Path(unit['cache_path'])
    if path.exists():
        return path
    if args.local_cache_dir is not None:
        candidate = args.local_cache_dir / path.name
        if candidate.exists():
            return candidate
    peer = args.cache_manifest.parent / path.name
    if peer.exists():
        return peer
    raise FileNotFoundError(f'missing cache for {unit["task"]}: {path}')


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def top_indices(values: np.ndarray, count: int) -> np.ndarray:
    count = int(min(count, values.shape[1]))
    return np.argpartition(np.abs(values), -count, axis=1)[:, -count:]


def prefix_recall(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prefix: int,
    teacher_count: int,
) -> float:
    predicted_rows = top_indices(predicted, prefix)
    target_rows = top_indices(target, teacher_count)
    scores = []
    for left, right in zip(predicted_rows, target_rows, strict=True):
        scores.append(len(set(left.tolist()) & set(right.tolist())))
    return float(np.mean(scores) / max(1, teacher_count)) if scores else 0.0


def row_cosine(predicted: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.sum(normalize(predicted) * normalize(target), axis=1)))


def fit_diagonal(raw: np.ndarray, target: np.ndarray) -> np.ndarray:
    denom = np.sum(raw * raw, axis=0) + 1.0e-8
    return (np.sum(raw * target, axis=0) / denom).astype(np.float32)


def fit_ridge(raw: np.ndarray, target: np.ndarray, ridge_lambda: float) -> np.ndarray:
    xtx = raw.T @ raw
    xty = raw.T @ target
    penalty = ridge_lambda * np.eye(xtx.shape[0], dtype=np.float32)
    return np.linalg.solve(xtx + penalty, xty).astype(np.float32)


def metrics_for(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prefixes: Sequence[int],
    teacher_count: int,
) -> dict[str, float]:
    rows = {'cosine': row_cosine(predicted, target)}
    for prefix in prefixes:
        rows[f'top{prefix}_recall_teacher_top{teacher_count}'] = prefix_recall(
            predicted,
            target,
            prefix=prefix,
            teacher_count=teacher_count,
        )
    return rows


def run_task(
    unit: dict[str, Any],
    *,
    args: argparse.Namespace,
    prefixes: Sequence[int],
) -> dict[str, Any]:
    with np.load(resolve_cache_path(unit, args)) as cache:
        raw_train = normalize(cache['doc_raw_train'].astype(np.float32))
        teacher_train = normalize(cache['doc_teacher_train'].astype(np.float32))
        raw_eval = normalize(cache['doc_raw_eval'].astype(np.float32))
        teacher_eval = normalize(cache['doc_teacher_eval'].astype(np.float32))
    diagonal = normalize(raw_eval * fit_diagonal(raw_train, teacher_train))
    ridge = normalize(raw_eval @ fit_ridge(
        raw_train,
        teacher_train,
        args.ridge_lambda,
    ))
    return {
        'eval_docs': int(raw_eval.shape[0]),
        'methods': {
            'diagonal': metrics_for(
                diagonal,
                teacher_eval,
                prefixes=prefixes,
                teacher_count=args.teacher_active_dims,
            ),
            'raw': metrics_for(
                raw_eval,
                teacher_eval,
                prefixes=prefixes,
                teacher_count=args.teacher_active_dims,
            ),
            'ridge': metrics_for(
                ridge,
                teacher_eval,
                prefixes=prefixes,
                teacher_count=args.teacher_active_dims,
            ),
        },
        'task': str(unit['task']),
        'train_docs': int(raw_train.shape[0]),
    }


def average_dicts(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted(units[0]['methods']) if units else []
    return {
        method: average_dicts([
            unit['methods'][method]
            for unit in units
        ])
        for method in methods
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    selection = payload['selection_metric']
    lines = [
        '# M537 Cached Overcomplete Calibration Diagnostic',
        '',
        'M537 uses M531 cached raw/teacher denseout pairs. It does not train',
        'a text encoder and uses no queries, qrels, BM25, route positives, or',
        'ranking losses.',
        '',
        '## Macro',
        '',
        '| Method | Selection | Top128 | Top512 | Cosine |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for method in sorted(summary):
        row = summary[method]
        top128 = f"top128_recall_teacher_top{payload['teacher_active_dims']}"
        top512 = f"top512_recall_teacher_top{payload['teacher_active_dims']}"
        lines.append(
            f"| `{method}` | {row[selection]:.6f} | "
            f"{row[top128]:.6f} | {row[top512]:.6f} | "
            f"{row['cosine']:.6f} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Raw Selection | Diagonal Selection | Ridge Selection | '
        'Raw Cos | Ridge Cos |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        methods = unit['methods']
        lines.append(
            f"| `{unit['task']}` | {methods['raw'][selection]:.6f} | "
            f"{methods['diagonal'][selection]:.6f} | "
            f"{methods['ridge'][selection]:.6f} | "
            f"{methods['raw']['cosine']:.6f} | "
            f"{methods['ridge']['cosine']:.6f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    manifest = load_manifest(args.cache_manifest)
    prefixes = parse_ints(args.prefixes)
    units = [
        run_task(unit, args=args, prefixes=prefixes)
        for unit in manifest['units']
    ]
    selection = f'top256_recall_teacher_top{args.teacher_active_dims}'
    return {
        'cache_manifest': str(args.cache_manifest),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'ridge_lambda': args.ridge_lambda,
        'selection_metric': selection,
        'summary': summarize(units),
        'teacher_active_dims': args.teacher_active_dims,
        'units': units,
    }


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
