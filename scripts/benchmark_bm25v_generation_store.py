#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle
import bm25v_generation_store as store


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-generation-store-current.json'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Exercise BM25v generation publish/recovery scenarios.'
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=128,
        help='Synthetic document count per generated segment.',
    )
    parser.add_argument(
        '--dimensions',
        type=int,
        default=16,
        help='Synthetic vector dimensions.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    return parser.parse_args()


def git_text(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ['git', *args],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def make_generation(
    generation_id: int,
    docs: int,
    dimensions: int,
) -> oracle.QuantizedVectorGeneration:
    documents = []
    for doc_id in range(1, docs + 1):
        vector = tuple(
            ((doc_id * 17 + dim * 31 + generation_id * 13) % 997) / 997.0
            for dim in range(dimensions)
        )
        documents.append(
            oracle.Document(doc_id, (), (), vector, 2024, 'generation-store')
        )
    return oracle.build_quantized_vector_generation(
        documents,
        [],
        levels=256,
        generation_id=generation_id,
    )


def segment_files(root: Path) -> list[str]:
    return sorted(path.name for path in root.glob(f'*{store.SEGMENT_SUFFIX}'))


def temp_files(root: Path) -> list[str]:
    return sorted(path.name for path in root.glob(f'*{store.TEMP_SUFFIX}'))


def scenario_replace(args: argparse.Namespace) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        first = store.publish_generation(
            root,
            make_generation(1, args.docs, args.dimensions),
        )
        second = store.publish_generation(
            root,
            make_generation(2, args.docs, args.dimensions),
        )
        recovered = store.recover_store(root)
        return {
            'active_generation_id': (
                recovered.generation_id if recovered else None
            ),
            'expected_generation_id': second.generation_id,
            'initial_generation_id': first.generation_id,
            'ok': (
                recovered is not None and
                recovered.generation_id == second.generation_id and
                segment_files(root) == [second.segment_file]
            ),
            'scenario': 'replace',
            'segment_files': segment_files(root),
            'temp_files': temp_files(root),
        }


def scenario_crash(args: argparse.Namespace, crash_at: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        first = store.publish_generation(
            root,
            make_generation(1, args.docs, args.dimensions),
        )
        error = None
        try:
            store.publish_generation(
                root,
                make_generation(2, args.docs, args.dimensions),
                crash_at=crash_at,
            )
        except RuntimeError as exc:
            error = str(exc)
        recovered = store.recover_store(root)
        return {
            'active_generation_id': (
                recovered.generation_id if recovered else None
            ),
            'crash_at': crash_at,
            'error': error,
            'expected_generation_id': first.generation_id,
            'ok': (
                recovered is not None and
                recovered.generation_id == first.generation_id and
                segment_files(root) == [first.segment_file] and
                not temp_files(root)
            ),
            'scenario': 'crash',
            'segment_files': segment_files(root),
            'temp_files': temp_files(root),
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    scenarios = [scenario_replace(args)]
    for crash_at in sorted(store.VALID_CRASH_STAGES):
        scenarios.append(scenario_crash(args, crash_at))

    payload: dict[str, Any] = {
        'run_id': str(uuid.uuid4()),
        'created_at_unix': time.time(),
        'git_commit': git_text(['rev-parse', 'HEAD']),
        'git_branch': git_text(['branch', '--show-current']),
        'parameters': {
            'dimensions': args.dimensions,
            'docs': args.docs,
        },
        'platform': {
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
            'release': platform.release(),
            'system': platform.system(),
        },
        'scenarios': scenarios,
        'success': all(bool(scenario['ok']) for scenario in scenarios),
    }
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
