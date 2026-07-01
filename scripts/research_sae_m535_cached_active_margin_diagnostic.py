#!/usr/bin/env python3
"""M535 cached active-margin diagnostic.

M534 showed that small text-to-dense distillation can lower continuous loss
while hurting the active posting set.  M535 does not train.  It inspects M531
document-only caches to determine whether exact top-128 coordinates are a
stable target or whether the route should use overcomplete/soft support first.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import research_sae_m530_corpus_denseout_product_distill as m530
import research_sae_m532_cached_denseout_calibration as m532
from research_sae_m393_mteb_tail_bm25_eval import write_json


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m535-cached-active-margin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M535 cached active-margin diagnostic.',
    )
    parser.add_argument('--cache-manifest', type=Path, required=True)
    parser.add_argument('--local-cache-dir', type=Path, default=None)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--prefixes', default='128,160,192,224,256,384,512')
    parser.add_argument('--json-name', default='m535_active_margin.json')
    parser.add_argument('--report-name', default='m535_active_margin.md')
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
    manifest_peer = args.cache_manifest.parent / path.name
    if manifest_peer.exists():
        return manifest_peer
    raise FileNotFoundError(f'missing cache for {unit["task"]}: {path}')


def top_indices(values: np.ndarray, count: int) -> np.ndarray:
    count = int(min(count, values.shape[1]))
    return np.argpartition(np.abs(values), -count, axis=1)[:, -count:]


def top_sets(values: np.ndarray, count: int) -> list[set[int]]:
    return [set(row.tolist()) for row in top_indices(values, count)]


def target_boundary_gaps(target: np.ndarray, active_dims: int) -> np.ndarray:
    values = np.sort(np.abs(target), axis=1)[:, ::-1]
    if active_dims >= values.shape[1]:
        return np.zeros(values.shape[0], dtype=np.float32)
    return (values[:, active_dims - 1] - values[:, active_dims]).astype(np.float32)


def quantiles(values: np.ndarray) -> dict[str, float]:
    probs = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    names = ['min', 'p01', 'p05', 'p10', 'p25', 'p50',
             'p75', 'p90', 'p95', 'p99', 'max']
    if len(values) == 0:
        return {name: 0.0 for name in names}
    qs = np.quantile(values.astype(np.float64), probs)
    return {name: float(value) for name, value in zip(names, qs, strict=True)}


def prefix_recall(
    raw: np.ndarray,
    target: np.ndarray,
    *,
    active_dims: int,
    prefixes: Sequence[int],
) -> dict[str, float]:
    target_rows = top_sets(target, active_dims)
    rows = {}
    for prefix in prefixes:
        raw_rows = top_sets(raw, prefix)
        scores = [
            len(raw_set & target_set) / max(1, len(target_set))
            for raw_set, target_set in zip(raw_rows, target_rows, strict=True)
        ]
        rows[f'raw_top{prefix}_recall_teacher_top{active_dims}'] = float(
            np.mean(scores),
        )
    return rows


def missed_target_margins(
    raw: np.ndarray,
    target: np.ndarray,
    *,
    active_dims: int,
) -> np.ndarray:
    raw_rows = top_sets(raw, active_dims)
    target_indices = top_indices(target, active_dims)
    target_abs = np.abs(target)
    values = []
    for row, dims in enumerate(target_indices):
        missed = [int(dim) for dim in dims.tolist() if int(dim) not in raw_rows[row]]
        if missed:
            values.extend(target_abs[row, missed].tolist())
    return np.asarray(values, dtype=np.float32)


def run_task(
    unit: dict[str, Any],
    *,
    args: argparse.Namespace,
    prefixes: Sequence[int],
) -> dict[str, Any]:
    cache = m532.load_cache(resolve_cache_path(unit, args))
    raw_eval = m532.normalize(cache['doc_raw_eval'].astype(np.float32))
    target_eval = m532.normalize(cache['doc_teacher_eval'].astype(np.float32))
    gaps = target_boundary_gaps(target_eval, args.active_dims)
    missed = missed_target_margins(
        raw_eval,
        target_eval,
        active_dims=args.active_dims,
    )
    return {
        'boundary_gap_quantiles': quantiles(gaps),
        'eval_docs': int(len(raw_eval)),
        'missed_target_abs_quantiles': quantiles(missed),
        'prefix_recall': prefix_recall(
            raw_eval,
            target_eval,
            active_dims=args.active_dims,
            prefixes=prefixes,
        ),
        'raw_metrics': m530.metrics_for(raw_eval, target_eval, args.active_dims),
        'task': str(unit['task']),
    }


def average_dicts(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(rows[0])
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def summarize(units: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        'boundary_gap_macro': average_dicts([
            unit['boundary_gap_quantiles']
            for unit in units
        ]),
        'missed_target_abs_macro': average_dicts([
            unit['missed_target_abs_quantiles']
            for unit in units
        ]),
        'prefix_recall_macro': average_dicts([
            unit['prefix_recall']
            for unit in units
        ]),
        'raw_macro': average_dicts([unit['raw_metrics'] for unit in units]),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M535 Cached Active-Margin Diagnostic',
        '',
        'M535 inspects document-only M531 caches. It uses no queries, qrels,',
        'BM25 features, route positives, or ranking loss.',
        '',
        '## Raw Active Recall by Wider Prefix',
        '',
        '| Prefix Metric | Macro Recall |',
        '| --- | ---: |',
    ]
    for key, value in sorted(summary['prefix_recall_macro'].items()):
        lines.append(f'| `{key}` | {value:.6f} |')
    lines.extend([
        '',
        '## Teacher Boundary Gap Quantiles',
        '',
        '| Quantile | Gap |',
        '| --- | ---: |',
    ])
    for key, value in summary['boundary_gap_macro'].items():
        lines.append(f'| `{key}` | {value:.8f} |')
    lines.extend([
        '',
        '## Per Task',
        '',
        '| Task | Raw Active | Raw Cosine | Top256 Recall | Top512 Recall | '
        'Gap p50 | Gap p10 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        prefix = unit['prefix_recall']
        gap = unit['boundary_gap_quantiles']
        raw = unit['raw_metrics']
        lines.append(
            f"| `{unit['task']}` | {raw['active_recall']:.5f} | "
            f"{raw['cosine']:.5f} | "
            f"{prefix.get('raw_top256_recall_teacher_top128', 0.0):.5f} | "
            f"{prefix.get('raw_top512_recall_teacher_top128', 0.0):.5f} | "
            f"{gap['p50']:.8f} | {gap['p10']:.8f} |",
        )
    lines.extend(['', '## Config', '', f"`{payload['config']}`"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.cache_manifest)
    prefixes = parse_ints(args.prefixes)
    units = [
        run_task(unit, args=args, prefixes=prefixes)
        for unit in manifest['units']
    ]
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'cache_manifest': str(args.cache_manifest),
            'local_cache_dir': (
                str(args.local_cache_dir) if args.local_cache_dir else None
            ),
            'prefixes': prefixes,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': summarize(units),
        'units': units,
    }
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
