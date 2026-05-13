#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from research_sae_bm25_sae_matrix_report import DEFAULT_DATASETS
from research_sae_common import write_json
from research_sae_milestone2_followup_experiments import format_float


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'milestone8' / 'pg-exploration'


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows or any(row < 1 for row in rows):
        raise ValueError(f'invalid positive integer list: {value}')
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run Milestone 8 PostgreSQL evidence-atom exploration.',
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--doc-expansion-factors', default='1,5')
    parser.add_argument('--max-queries', type=int, default=30)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--head-size', type=int, default=16)
    parser.add_argument('--head-sizes')
    parser.add_argument('--library', type=Path)
    return parser.parse_args()


def timing_by_label(summary: dict[str, Any], label: str) -> dict[str, Any]:
    for row in summary['timings']:
        if row['label'] == label:
            return row
    raise KeyError(label)


def run_scenario(
    *,
    repo_root: Path,
    output_dir: Path,
    dataset: str,
    expansion_factor: int,
    max_queries: int,
    head_size: int,
    library: Path | None,
) -> dict[str, Any]:
    scenario_dir = output_dir / f'{dataset}-x{expansion_factor}-h{head_size}'
    cmd = [
        sys.executable,
        str(repo_root / 'scripts' / 'research_sae_milestone7_pg_cache_benchmark.py'),
        '--dataset',
        dataset,
        '--doc-expansion-factor',
        str(expansion_factor),
        '--max-queries',
        str(max_queries),
        '--head-size',
        str(head_size),
        '--output-dir',
        str(scenario_dir),
    ]
    if library is not None:
        cmd.extend(['--library', str(library)])
    subprocess.run(cmd, cwd=repo_root, check=True)
    with (scenario_dir / 'milestone7_pg_generation_cache.json').open(
        encoding='utf-8',
    ) as handle:
        summary = json.load(handle)
    direct = timing_by_label(summary, 'direct_bytea')
    cold = timing_by_label(summary, 'by_id_cold_clear_each')
    cached = timing_by_label(summary, 'by_id_cached')
    docs = int(summary['config']['docs'])
    trace = summary.get('trace_means', {})
    return {
        'dataset': dataset,
        'doc_expansion_factor': expansion_factor,
        'head_size': head_size,
        'docs': docs,
        'queries': int(summary['config']['queries']),
        'payload_bytes': int(summary['config']['payload_bytes']),
        'direct_mean_ms': float(direct['mean_ms']),
        'cold_mean_ms': float(cold['mean_ms']),
        'cached_mean_ms': float(cached['mean_ms']),
        'cold_to_cached_speedup': (
            float(cold['mean_ms']) / max(1.0e-9, float(cached['mean_ms']))
        ),
        'direct_to_cached_speedup': (
            float(direct['mean_ms']) / max(1.0e-9, float(cached['mean_ms']))
        ),
        'mean_candidate_docs': float(trace.get('candidate_docs', 0.0)),
        'mean_candidate_postings': float(trace.get('candidate_postings', 0.0)),
        'mean_rerank_score_terms': float(trace.get('rerank_score_terms', 0.0)),
        'mean_rerank_doc_terms': float(trace.get('rerank_doc_terms', 0.0)),
        'direct_vs_cached_exact': bool(summary['direct_vs_cached_exact']),
        'cold_vs_cached_exact': bool(summary['cold_vs_cached_exact']),
    }


def render_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        '# SAE Milestone 8 PostgreSQL Exploration Results',
        '',
        'This benchmark keeps the read-only EATMH001 SQL surface and varies ',
        'document count with synthetic doc-row expansion. Expansion is not a ',
        'quality benchmark; it isolates resident query working-set cost before ',
        'productizing a mutable index.',
        '',
        '| Dataset | Expansion | Docs | Queries | Payload MB | Cached ms | '
        'Head | Candidates | Rerank doc terms | Cold->cached | '
        'Direct->cached | Exact |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | --- |',
    ]
    for row in rows:
        exact = (
            row['direct_vs_cached_exact']
            and row['cold_vs_cached_exact']
        )
        lines.append(
            f"| `{row['dataset']}` | "
            f"{row['doc_expansion_factor']} | "
            f"{row['docs']} | "
            f"{row['queries']} | "
            f"{format_float(row['payload_bytes'] / 1_000_000.0)} | "
            f"{format_float(row['cached_mean_ms'])} | "
            f"{row['head_size']} | "
            f"{format_float(row['mean_candidate_docs'])} | "
            f"{format_float(row['mean_rerank_doc_terms'])} | "
            f"{format_float(row['cold_to_cached_speedup'])}x | "
            f"{format_float(row['direct_to_cached_speedup'])}x | "
            f"`{exact}` |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- Expansion factor 1 stays close to the quality-matrix payload shape.',
        '- Larger expansion factors force the adaptive workspace path and test ',
        '  whether doc-count-scaled zeroing is a real bottleneck.',
        '- Exact parity must remain true before any performance result is useful.',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    factors = parse_int_csv(args.doc_expansion_factors)
    head_sizes = (
        parse_int_csv(args.head_sizes)
        if args.head_sizes is not None
        else [args.head_size]
    )
    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for factor in factors:
            for head_size in head_sizes:
                rows.append(
                    run_scenario(
                        repo_root=repo_root,
                        output_dir=args.output_dir,
                        dataset=dataset,
                        expansion_factor=factor,
                        max_queries=args.max_queries,
                        head_size=head_size,
                        library=args.library,
                    )
                )
    summary = {
        'config': {
            'datasets': args.datasets,
            'doc_expansion_factors': factors,
            'max_queries': args.max_queries,
            'head_sizes': head_sizes,
        },
        'rows': rows,
    }
    write_json(args.output_dir / 'milestone8_pg_exploration.json', summary)
    render_markdown(rows, args.output_dir / 'summary.md')
    print(f'wrote Milestone 8 PG exploration -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
