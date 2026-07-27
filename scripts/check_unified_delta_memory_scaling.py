#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = Path(
    '/Volumes/Betty/Tmp/ii42-p2-model-checkouts/'
    'ii42_p2_p22_nfcorpus_v2_smoke'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Verify that warm unified-delta query memory does not scale '
            'with the number of base documents.'
        ),
    )
    parser.add_argument(
        '--pg-bin',
        type=Path,
        default=Path('/opt/homebrew/opt/postgresql@18/bin'),
    )
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--base-docs', default='256,1024,4096')
    parser.add_argument('--delta-docs', type=int, default=32)
    parser.add_argument('--warm-runs', type=int, default=7)
    parser.add_argument('--port-base', type=int, default=55500)
    parser.add_argument(
        '--max-retained-growth-bytes',
        type=int,
        default=1024 * 1024,
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def parse_base_docs(value: str) -> tuple[int, ...]:
    sizes = tuple(sorted({int(item) for item in value.split(',')}))
    if len(sizes) < 2 or any(size <= 0 for size in sizes):
        raise ValueError(
            'base-docs must contain at least two positive sizes'
        )
    return sizes


def run_probe(
    args: argparse.Namespace,
    base_docs: int,
    port: int,
    output: Path,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(REPO_ROOT / 'scripts' / 'benchmark_unified_delta_cache.py'),
        '--pg-bin',
        str(args.pg_bin),
        '--model-path',
        str(args.model_path),
        '--port',
        str(port),
        '--base-docs',
        str(base_docs),
        '--levels',
        f'0,{args.delta_docs}',
        '--warm-runs',
        str(args.warm_runs),
        '--concurrency',
        '0',
        '--skip-restart-probe',
        '--expect-delta-cache',
        '--output',
        str(output),
    ]
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip()
        if output.is_file():
            report = json.loads(output.read_text(encoding='utf-8'))
            detail = json.dumps(report.get('failures', []))
        raise RuntimeError(
            f'base-docs={base_docs} probe failed: {detail}'
        )
    return json.loads(output.read_text(encoding='utf-8'))


def summarize_probe(
    report: dict[str, Any],
    delta_docs: int,
) -> dict[str, Any]:
    rows = {
        int(row['delta_documents']): row
        for row in report['results']
    }
    row = rows[delta_docs]
    benchmark = row['benchmark']
    trace = benchmark['trace']
    exact = row['compacted']['exact_comparison']
    return {
        'base_documents': int(report['base_documents']),
        'delta_documents': delta_docs,
        'warm_p50_ms': benchmark['warm_p50_ms'],
        'warm_p95_ms': benchmark['warm_p95_ms'],
        'backend_memory_before': benchmark['backend_memory_before'],
        'backend_memory_after': benchmark['backend_memory_after'],
        'backend_memory_growth': benchmark['backend_memory_growth'],
        'candidate_postings': trace['candidate_postings'],
        'candidate_documents': trace['candidate_docs'],
        'scored_documents': trace['scored_docs'],
        'base_documents_scanned': trace['overlay_base_docs_scanned'],
        'full_scan_calls': trace['overlay_full_scan_calls'],
        'exact_comparison': exact,
    }


def main() -> int:
    args = parse_args()
    sizes = parse_base_docs(args.base_docs)
    if args.delta_docs <= 0 or args.warm_runs <= 0:
        raise ValueError('delta-docs and warm-runs must be positive')
    if args.max_retained_growth_bytes < 0:
        raise ValueError('max-retained-growth-bytes cannot be negative')

    failures: list[str] = []
    probes: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix='ii42_delta_memory_scaling_'
    ) as temporary:
        root = Path(temporary)
        for offset, base_docs in enumerate(sizes):
            raw_output = root / f'base-{base_docs}.json'
            report = run_probe(
                args,
                base_docs,
                args.port_base + offset,
                raw_output,
            )
            probe = summarize_probe(report, args.delta_docs)
            probes.append(probe)
            if not probe['exact_comparison']['passed']:
                failures.append(
                    f'base={base_docs} differs from compacted oracle'
                )
            if probe['base_documents_scanned'] != 0:
                failures.append(
                    f'base={base_docs} scanned base documents'
                )
            if probe['full_scan_calls'] != 0:
                failures.append(
                    f'base={base_docs} used the full-overlay path'
                )
            if (
                probe['backend_memory_growth']
                > args.max_retained_growth_bytes
            ):
                failures.append(
                    f"base={base_docs} retained "
                    f"{probe['backend_memory_growth']} bytes after warmup"
                )

    positive_growth = [
        max(int(probe['backend_memory_growth']), 0)
        for probe in probes
    ]
    report = {
        'route': 'unified delta warm-memory scaling',
        'base_document_sizes': list(sizes),
        'delta_documents': args.delta_docs,
        'warm_runs': args.warm_runs,
        'max_retained_growth_bytes': args.max_retained_growth_bytes,
        'maximum_observed_positive_growth_bytes': max(positive_growth),
        'probes': probes,
        'failures': failures,
        'passed': not failures,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
