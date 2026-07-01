#!/usr/bin/env python3
"""M532 cached denseout calibration gate.

M532 reads M531 document-only raw denseout caches and tests whether simple
closed-form calibration can beat the frozen raw denseout floor:

    raw denseout -> calibrated dense/product surface

No queries, qrels, BM25, route positives, or ranking losses are used.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m530_corpus_denseout_product_distill as m530
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m532-cached-denseout-calibration')
CALIBRATORS = ('identity', 'diagonal', 'procrustes', 'ridge')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M532 cached denseout calibration gate.',
    )
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--calibrators', default='identity,diagonal,procrustes,ridge')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--ridge-alpha', type=float, default=1.0e-2)
    parser.add_argument('--json-name', default='m532_cached_denseout_calibration.json')
    parser.add_argument('--report-name', default='m532_cached_denseout_calibration.md')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m532] {message}', flush=True)


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1.0e-12)).astype(np.float32)


def fit_diagonal(raw: np.ndarray, target: np.ndarray) -> np.ndarray:
    numerator = np.sum(raw * target, axis=0)
    denominator = np.sum(raw * raw, axis=0) + 1.0e-8
    return (numerator / denominator).astype(np.float32)


def fit_procrustes(raw: np.ndarray, target: np.ndarray) -> np.ndarray:
    covariance = raw.T @ target
    left, _values, right_t = np.linalg.svd(covariance, full_matrices=False)
    return (left @ right_t).astype(np.float32)


def fit_ridge(raw: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    dims = int(raw.shape[1])
    xtx = raw.T @ raw
    xty = raw.T @ target
    xtx = xtx + float(alpha) * np.eye(dims, dtype=np.float32)
    return np.linalg.solve(xtx, xty).astype(np.float32)


def apply_calibrator(
    raw: np.ndarray,
    *,
    calibrator: str,
    state: np.ndarray | None,
) -> np.ndarray:
    if calibrator == 'identity':
        return normalize(raw)
    if calibrator == 'diagonal':
        if state is None:
            raise ValueError('diagonal state missing')
        return normalize(raw * state[None, :])
    if calibrator in {'procrustes', 'ridge'}:
        if state is None:
            raise ValueError(f'{calibrator} state missing')
        return normalize(raw @ state)
    raise ValueError(f'unknown calibrator: {calibrator}')


def fit_state(
    raw: np.ndarray,
    target: np.ndarray,
    *,
    calibrator: str,
    ridge_alpha: float,
) -> np.ndarray | None:
    if calibrator == 'identity':
        return None
    if calibrator == 'diagonal':
        return fit_diagonal(raw, target)
    if calibrator == 'procrustes':
        return fit_procrustes(raw, target)
    if calibrator == 'ridge':
        return fit_ridge(raw, target, ridge_alpha)
    raise ValueError(f'unknown calibrator: {calibrator}')


def metric_row(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    active_dims: int,
) -> dict[str, float]:
    return m530.metrics_for(predicted, target, active_dims)


def average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in sorted(rows[0])
    } if rows else {}


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M532 Cached Denseout Calibration',
        '',
        'M532 tests closed-form document-only calibration on M531 caches. It',
        'does not use queries, qrels, BM25, route positives, or ranking losses.',
        '',
        '## Macro',
        '',
        '| Calibrator | Active Recall | Cosine | Active Jaccard | MSE |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in sorted(
        payload['summary']['calibrator_macro'].items(),
        key=lambda item: -float(item[1]['active_recall']),
    ):
        lines.append(
            f"| `{name}` | {row['active_recall']:.5f} | "
            f"{row['cosine']:.5f} | {row['active_jaccard']:.5f} | "
            f"{row['mse']:.8f} |",
        )
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Calibrator | Active Recall | Cosine | Active Jaccard |',
        '| --- | --- | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        for name, row in sorted(unit['calibrators'].items()):
            lines.append(
                f"| `{unit['task']}` | `{name}` | "
                f"{row['active_recall']:.5f} | {row['cosine']:.5f} | "
                f"{row['active_jaccard']:.5f} |",
            )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_task(
    unit: dict[str, Any],
    *,
    args: argparse.Namespace,
    calibrators: Sequence[str],
) -> dict[str, Any]:
    cache = load_cache(Path(unit['cache_path']))
    raw_train = normalize(cache['doc_raw_train'].astype(np.float32))
    target_train = normalize(cache['doc_teacher_train'].astype(np.float32))
    raw_eval = normalize(cache['doc_raw_eval'].astype(np.float32))
    target_eval = normalize(cache['doc_teacher_eval'].astype(np.float32))
    rows = {}
    for calibrator in calibrators:
        log(f"{unit['task']}: fit {calibrator}")
        state = fit_state(
            raw_train,
            target_train,
            calibrator=calibrator,
            ridge_alpha=args.ridge_alpha,
        )
        predicted = apply_calibrator(
            raw_eval,
            calibrator=calibrator,
            state=state,
        )
        rows[calibrator] = metric_row(
            predicted,
            target_eval,
            active_dims=args.active_dims,
        )
    return {
        'calibrators': rows,
        'eval_docs': int(unit['eval_docs']),
        'task': str(unit['task']),
        'train_docs': int(unit['train_docs']),
    }


def summarize(units: Sequence[dict[str, Any]], calibrators: Sequence[str]) -> dict[str, Any]:
    macro = {}
    for calibrator in calibrators:
        macro[calibrator] = average_metrics([
            unit['calibrators'][calibrator]
            for unit in units
        ])
    best = max(
        macro.items(),
        key=lambda item: float(item[1]['active_recall']),
    )[0] if macro else None
    return {'best_calibrator': best, 'calibrator_macro': macro}


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    calibrators = parse_csv(args.calibrators)
    unknown = [name for name in calibrators if name not in CALIBRATORS]
    if unknown:
        raise ValueError(f'unknown calibrators: {unknown}')
    import json

    manifest = json.loads(args.cache_manifest.read_text())
    units = [
        run_task(unit, args=args, calibrators=calibrators)
        for unit in manifest['units']
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'cache_manifest': str(args.cache_manifest),
            'calibrators': list(calibrators),
            'ridge_alpha': args.ridge_alpha,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units, calibrators),
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
