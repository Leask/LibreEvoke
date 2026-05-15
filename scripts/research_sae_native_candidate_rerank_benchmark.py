#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_block_max_phase25_benchmark import (
    parse_reader_output,
)
from research_sae_common import read_json, write_json
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    compile_reader,
    dataset_paths,
    export_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Benchmark the native SAE approximate candidate generator plus '
            'full-query exact rerank prototype.'
        ),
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
        default=Path('results/sae/phase410/impact-head-candidate-rerank'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument(
        '--configs',
        default='16:32,12:32,16:24',
        help='Comma-separated active_dims:postings_per_dim configs.',
    )
    parser.add_argument(
        '--impact-head-size',
        type=int,
        default=0,
        help=(
            'Physical v4 impact-head size to export. Defaults to the largest '
            'configured postings_per_dim value.'
        ),
    )
    parser.add_argument(
        '--allow-exact-mismatch',
        action='store_true',
        help=(
            'Continue when the exact reader reports non-identical top-k order. '
            'Use only for diagnostic counter runs where known float/tie order '
            'differences do not affect the approximate counter measurement.'
        ),
    )
    return parser.parse_args()


def parse_configs(value: str) -> list[tuple[int, int]]:
    configs: list[tuple[int, int]] = []
    for part in value.split(','):
        raw = part.strip()
        if not raw:
            continue
        pieces = raw.split(':')
        if len(pieces) != 2:
            raise ValueError(f'invalid config: {raw}')
        active_dims = int(pieces[0])
        postings_per_dim = int(pieces[1])
        if active_dims <= 0 or postings_per_dim < 0:
            raise ValueError(f'invalid config: {raw}')
        configs.append((active_dims, postings_per_dim))
    if not configs:
        raise ValueError('at least one config is required')
    return configs


def run_reader(
    *,
    repo_root: Path,
    reader_path: Path,
    payload_path: Path,
    repeat: int,
    active_dims: int | None = None,
    postings_per_dim: int | None = None,
    allow_failure: bool = False,
) -> tuple[dict[str, Any], float, list[float]]:
    command = [str(reader_path), str(payload_path)]
    if active_dims is not None and postings_per_dim is not None:
        command.extend([
            '--approx-active-dims',
            str(active_dims),
            '--approx-postings-per-dim',
            str(postings_per_dim),
        ])
    timings: list[float] = []
    metrics: dict[str, Any] | None = None
    for _ in range(repeat):
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
        timings.append(time.perf_counter() - started)
        if result.returncode != 0 and not allow_failure:
            raise subprocess.CalledProcessError(
                result.returncode,
                command,
                output=result.stdout,
                stderr=result.stderr,
            )
        if result.stderr:
            print(result.stderr, end='', file=sys.stderr)
        metrics = parse_reader_output(result.stdout)
        if result.returncode != 0:
            metrics['nonzero_exit_status'] = result.returncode
    if metrics is None:
        raise RuntimeError('reader did not run')
    return metrics, statistics.fmean(timings), timings


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Block-Max Phase 4.10 Impact-Head Candidate Rerank',
        '',
        'This benchmark runs the standalone C packed micro-block reader in two '
        'modes: the existing exact doc-bound path and the new approximate '
        'candidate-generator plus full-query exact rerank path.',
        '',
        'The approximate mode uses v4 payload impact-head directories for '
        'candidate generation and row-wise compact document vectors for '
        'exact candidate rerank.',
        '',
        '## Exact Baseline',
        '',
        '| Dataset | Exact | C seconds | Block-entry visits | Decoded postings |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['datasets'].items():
        exact = result['exact_reader']
        lines.append(
            f"| `{dataset}` | {exact['exact_matches']}/{exact['queries']} | "
            f"{result['timings_seconds']['exact_reader']:.6f} | "
            f"{exact['mean_block_entry_visits']:.2f} | "
            f"{exact['mean_decoded_postings']:.2f} |"
        )

    lines.extend([
        '',
        '## Approximate Candidate Rerank',
        '',
        '| Dataset | Config | C seconds | Candidates | Exact overlap | '
        'Generator visits | Candidate postings | Rerank binary steps | '
        'Rerank doc terms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['datasets'].items():
        for config_name, row in result['approx_readers'].items():
            reader = row['reader']
            lines.append(
                f"| `{dataset}` | `{config_name}` | "
                f"{row['elapsed_seconds']:.6f} | "
                f"{reader['mean_candidate_docs']:.2f} | "
                f"{reader['mean_exact_overlap']:.4f} | "
                f"{reader['mean_generator_entry_visits']:.2f} | "
                f"{reader['mean_candidate_postings']:.2f} | "
                f"{reader['mean_rerank_binary_steps']:.2f} | "
                f"{reader.get('mean_rerank_doc_terms', 0.0):.2f} |"
            )

    lines.extend([
        '',
        '## Interpretation',
        '',
        'The C path now avoids both major Phase 4.8/4.9 costs: candidate '
        'generation reads dimension impact heads directly, and rerank scans '
        'row-wise document vectors. The remaining work is to compare this '
        'physical path against qrels quality budgets and decide whether the '
        'impact-head storage overhead is acceptable.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.repeat <= 0:
        raise ValueError('--repeat must be positive')
    if args.impact_head_size < 0:
        raise ValueError('--impact-head-size must be non-negative')
    configs = parse_configs(args.configs)
    config_head_size = max(
        [postings for _active, postings in configs if postings > 0] or [0]
    )
    impact_head_size = args.impact_head_size or config_head_size
    if impact_head_size < config_head_size:
        raise ValueError(
            '--impact-head-size cannot be smaller than the largest '
            'configured postings_per_dim value'
        )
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
            include_doc_vectors=True,
            impact_head_size=impact_head_size,
        )
        exact_reader, exact_elapsed, exact_timings = run_reader(
            repo_root=repo_root,
            reader_path=reader_path,
            payload_path=dataset_dir / 'packed_payload.bin',
            repeat=args.repeat,
            allow_failure=args.allow_exact_mismatch,
        )
        if (
            exact_reader.get('exact_matches') != payload_summary['queries']
            and not args.allow_exact_mismatch
        ):
            raise SystemExit(f'C exact parity failed for {dataset}: {exact_reader}')

        approx_readers: dict[str, Any] = {}
        for active_dims, postings_per_dim in configs:
            config_name = f'd{active_dims}_pdim{postings_per_dim}'
            reader, elapsed, timings = run_reader(
                repo_root=repo_root,
                reader_path=reader_path,
                payload_path=dataset_dir / 'packed_payload.bin',
                repeat=args.repeat,
                active_dims=active_dims,
                postings_per_dim=postings_per_dim,
            )
            if reader.get('approx_mode') != 1:
                raise SystemExit(f'approx mode was not enabled: {reader}')
            approx_readers[config_name] = {
                'active_dims': active_dims,
                'postings_per_dim': postings_per_dim,
                'reader': reader,
                'elapsed_seconds': elapsed,
                'elapsed_seconds_runs': timings,
            }

        results[dataset] = {
            'paths': {key: str(value) for key, value in paths.items()},
            'payload': payload_summary,
            'exact_reader': exact_reader,
            'approx_readers': approx_readers,
            'timings_seconds': {
                'compile_reader_shared': compile_elapsed,
                'payload_export': payload_elapsed,
                'exact_reader': exact_elapsed,
                'exact_reader_runs': exact_timings,
                'dataset_total': time.perf_counter() - started,
            },
        }
        print(f'[{dataset}] native candidate rerank benchmark', flush=True)

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'micro_block_size': args.micro_block_size,
            'layout': args.layout,
            'score_mode': args.score_mode,
            'repeat': args.repeat,
            'impact_head_size': impact_head_size,
            'configs': [
                {'active_dims': active, 'postings_per_dim': postings}
                for active, postings in configs
            ],
        },
        'datasets': results,
    }
    write_json(output_dir / 'native_candidate_rerank_metrics.json', payload)
    render_markdown(payload, output_dir / 'summary.md')
    print(f'wrote native candidate rerank benchmark -> {output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
