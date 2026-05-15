#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_block_max_phase25_benchmark import (
    parse_reader_output,
    run_command,
)
from research_sae_common import read_json, write_json


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark the packed SAE micro-block C reader.',
    )
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/phase34/current'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=2)
    parser.add_argument('--layout', default='sae_tree')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    return parser.parse_args()


def dataset_paths(
    *,
    data_root: Path,
    dataset: str,
    run_name: str,
) -> dict[str, Path]:
    dataset_dir = data_root / dataset
    run_dir = dataset_dir / run_name
    paths = {
        'documents': dataset_dir / 'documents.jsonl',
        'queries': dataset_dir / 'queries.jsonl',
        'doc_latents': run_dir / 'doc_latents.jsonl',
        'query_latents': run_dir / 'query_latents.jsonl',
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f'missing prepared artifact files for {dataset}: {missing}'
        )
    return paths


def compile_reader(*, repo_root: Path, output_path: Path) -> float:
    _stdout, elapsed = run_command(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Wpedantic',
            str(repo_root / 'tests' / 'research_sae_packed_microblock_reader.c'),
            '-o',
            str(output_path),
        ],
        cwd=repo_root,
    )
    return elapsed


def export_payload(
    *,
    repo_root: Path,
    dataset: str,
    paths: dict[str, Path],
    payload_path: Path,
    summary_path: Path,
    top_k: int,
    layout: str,
    micro_block_size: int,
    score_mode: str,
    include_doc_vectors: bool = False,
    impact_head_size: int = 0,
) -> tuple[dict[str, Any], float]:
    command = [
        sys.executable,
        str(
            repo_root
            / 'scripts'
            / 'research_sae_block_max_export_packed_microblock.py'
        ),
        '--run-id',
        dataset,
        '--documents',
        str(paths['documents']),
        '--queries',
        str(paths['queries']),
        '--doc-latents',
        str(paths['doc_latents']),
        '--query-latents',
        str(paths['query_latents']),
        '--payload',
        str(payload_path),
        '--summary',
        str(summary_path),
        '--score-mode',
        score_mode,
        '--top-k',
        str(top_k),
        '--layout',
        layout,
        '--micro-block-size',
        str(micro_block_size),
    ]
    if include_doc_vectors:
        command.append('--include-doc-vectors')
    if impact_head_size > 0:
        command.extend(['--impact-head-size', str(impact_head_size)])
    _stdout, elapsed = run_command(
        command,
        cwd=repo_root,
    )
    return read_json(summary_path), elapsed


def run_reader(
    *,
    repo_root: Path,
    reader_path: Path,
    payload_path: Path,
) -> tuple[dict[str, Any], float]:
    stdout, elapsed = run_command([str(reader_path), str(payload_path)], cwd=repo_root)
    return parse_reader_output(stdout), elapsed


def memory_summary(
    *,
    c_reader: dict[str, Any],
    payload_summary: dict[str, Any],
) -> dict[str, float | int | None]:
    payload_bytes = c_reader.get('payload_bytes')
    memory_bytes = c_reader.get('memory_bytes')
    postings = c_reader.get('postings')
    generation_bytes = payload_summary['packed']['generation_bytes']
    if not isinstance(postings, int) or postings <= 0:
        return {
            'generation_bytes': generation_bytes,
            'payload_bytes': payload_bytes if isinstance(payload_bytes, int) else None,
            'memory_bytes': memory_bytes if isinstance(memory_bytes, int) else None,
            'generation_bytes_per_posting': None,
            'payload_bytes_per_posting': None,
            'memory_bytes_per_posting': None,
        }
    return {
        'generation_bytes': generation_bytes,
        'payload_bytes': payload_bytes if isinstance(payload_bytes, int) else None,
        'memory_bytes': memory_bytes if isinstance(memory_bytes, int) else None,
        'generation_bytes_per_posting': generation_bytes / postings,
        'payload_bytes_per_posting': (
            payload_bytes / postings
            if isinstance(payload_bytes, int)
            else None
        ),
        'memory_bytes_per_posting': (
            memory_bytes / postings
            if isinstance(memory_bytes, int)
            else None
        ),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Block-Max Phase 3.4 Packed Micro-Block Reader',
        '',
        'This benchmark validates the exact packed micro-block reader on the '
        'prepared SAE benchmark artifacts. The payload keeps the test query '
        'section for parity checks, but the reported generation bytes exclude '
        'that harness data.',
        '',
        '## Results',
        '',
        '| Dataset | Docs | Queries | Exact | Generation bytes/posting | '
        'Payload bytes/posting | C seconds | Opened docs | Scored docs |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['datasets'].items():
        index = result['payload']['index']
        reader = result['c_reader']
        memory = result['memory']
        lines.append(
            f"| `{dataset}` | {index['documents']} | {index['queries']} | "
            f"{reader['exact_matches']}/{reader['queries']} | "
            f"{memory['generation_bytes_per_posting']:.3f} | "
            f"{memory['payload_bytes_per_posting']:.3f} | "
            f"{result['timings_seconds']['c_reader']:.6f} | "
            f"{reader['mean_opened_docs']} | "
            f"{reader['mean_scored_docs']} |"
        )
    lines.extend([
        '',
        '## Lookup Complexity',
        '',
        '| Dataset | Mean block-entry visits | Mean binary steps | '
        'Mean posting slice hits | Mean decoded postings |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['datasets'].items():
        reader = result['c_reader']
        lines.append(
            f"| `{dataset}` | {reader['mean_block_entry_visits']} | "
            f"{reader['mean_block_entry_binary_steps']} | "
            f"{reader['mean_posting_slice_hits']} | "
            f"{reader['mean_decoded_postings']} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'The packed reader preserves exact top-k parity while moving the '
        'generation shape from full posting rows toward the intended '
        'micro-block format: doc table + dimension directory + 4-byte '
        'micro-block entries + float32 impacts. It also reuses entry '
        'references collected during block-bound construction, so scoring '
        'opened blocks does not repeat dimension/block binary lookup.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir
    reader_path = output_dir / 'research_sae_packed_microblock_reader'
    output_dir.mkdir(parents=True, exist_ok=True)
    compile_elapsed = compile_reader(repo_root=repo_root, output_path=reader_path)
    results: dict[str, Any] = {}

    for dataset in args.datasets:
        started = time.perf_counter()
        paths = dataset_paths(
            data_root=args.data_root,
            dataset=dataset,
            run_name=args.run_name,
        )
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        payload_summary, payload_elapsed = export_payload(
            repo_root=repo_root,
            dataset=dataset,
            paths=paths,
            payload_path=dataset_dir / 'packed_payload.bin',
            summary_path=dataset_dir / 'packed_payload_summary.json',
            top_k=args.top_k,
            layout=args.layout,
            micro_block_size=args.micro_block_size,
            score_mode=args.score_mode,
        )
        c_reader, reader_elapsed = run_reader(
            repo_root=repo_root,
            reader_path=reader_path,
            payload_path=dataset_dir / 'packed_payload.bin',
        )
        if c_reader.get('exact_matches') != payload_summary['queries']:
            raise SystemExit(f'C parity failed for {dataset}: {c_reader}')
        results[dataset] = {
            'paths': {key: str(value) for key, value in paths.items()},
            'payload': payload_summary,
            'c_reader': c_reader,
            'memory': memory_summary(
                c_reader=c_reader,
                payload_summary=payload_summary,
            ),
            'timings_seconds': {
                'compile_reader_shared': compile_elapsed,
                'payload_export': payload_elapsed,
                'c_reader': reader_elapsed,
                'dataset_total': time.perf_counter() - started,
            },
        }

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'micro_block_size': args.micro_block_size,
            'layout': args.layout,
            'score_mode': args.score_mode,
        },
        'datasets': results,
    }
    write_json(output_dir / 'packed_microblock_metrics.json', payload)
    render_markdown(payload, output_dir / 'summary.md')
    print(f'wrote packed micro-block benchmark -> {output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
