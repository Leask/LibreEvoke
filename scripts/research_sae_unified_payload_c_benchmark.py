#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from research_sae_common import write_json
from research_sae_packed_microblock_benchmark import dataset_paths


DEFAULT_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run unified BM25+SAE read-only payload C parity checks.',
    )
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--sae-active-dims', type=int, default=8)
    parser.add_argument('--sae-postings-per-dim', type=int, default=128)
    parser.add_argument('--bm25-active-terms', type=int, default=0)
    parser.add_argument('--bm25-postings-per-term', type=int, default=64)
    parser.add_argument('--bm25-candidate-k', type=int, default=200)
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def run_command(argv: list[str]) -> str:
    completed = subprocess.run(
        argv,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    return completed.stdout


def run_reader_command(argv: list[str]) -> str:
    completed = subprocess.run(
        argv,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    if completed.returncode != 0 and not completed.stdout.strip():
        completed.check_returncode()
    return completed.stdout


def compile_reader(*, repo_root: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Werror',
            '-o',
            str(output_path),
            str(repo_root / 'tests/research_sae_unified_payload_reader.c'),
        ]
    )


def parse_reader_output(stdout: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        if line.startswith('queries='):
            parts = line.split()
            for part in parts:
                key, value = part.split('=', 1)
                values[key] = int(value)
            continue
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        try:
            if '.' in value:
                values[key] = float(value)
            else:
                values[key] = int(value)
        except ValueError:
            values[key] = value
    return values


def metric(row: dict[str, Any], key: str) -> float:
    quality = row.get('quality_metrics') or {}
    return float(quality.get(key) or 0.0)


def counter(row: dict[str, Any], key: str) -> float:
    reader = row.get('reader') or {}
    return float(reader.get(key) or 0.0)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    return {
        'datasets': len(rows),
        'exact_match_rate': mean(
            [
                counter(row, 'exact_matches') / max(1.0, counter(row, 'queries'))
                for row in rows
            ]
        ),
        'recall@100': mean([metric(row, 'recall@100') for row in rows]),
        'ndcg@10': mean([metric(row, 'ndcg@10') for row in rows]),
        'map@100': mean([metric(row, 'map@100') for row in rows]),
        'candidate_docs': mean(
            [counter(row, 'mean_candidate_docs') for row in rows]
        ),
        'sae_postings': mean(
            [counter(row, 'mean_sae_postings') for row in rows]
        ),
        'bm25_postings': mean(
            [counter(row, 'mean_bm25_postings') for row in rows]
        ),
        'payload_bytes': mean([counter(row, 'payload_bytes') for row in rows]),
        'memory_bytes': mean([counter(row, 'memory_bytes') for row in rows]),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    summary = payload['summary']
    lines = [
        '# Unified BM25+SAE Payload C Benchmark',
        '',
        '## Macro',
        '',
        '| Exact Match Rate | Recall@100 | NDCG@10 | MAP@100 | '
        'Candidates | SAE Posts | BM25 Posts | Payload MB | Memory MB |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| {summary['exact_match_rate']:.4f} | "
            f"{summary['recall@100']:.4f} | {summary['ndcg@10']:.4f} | "
            f"{summary['map@100']:.4f} | {summary['candidate_docs']:.1f} | "
            f"{summary['sae_postings']:.1f} | "
            f"{summary['bm25_postings']:.1f} | "
            f"{summary['payload_bytes'] / 1_000_000.0:.2f} | "
            f"{summary['memory_bytes'] / 1_000_000.0:.2f} |"
        ),
        '',
        '## Dataset Rows',
        '',
        '| Dataset | Queries | Exact | Recall@100 | Candidates | '
        'SAE Posts | BM25 Posts | Payload MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        reader = row['reader']
        quality = row.get('quality_metrics') or {}
        lines.append(
            f"| `{row['dataset']}` | {reader['queries']} | "
            f"{reader['exact_matches']} | "
            f"{float(quality.get('recall@100') or 0.0):.4f} | "
            f"{float(reader.get('mean_candidate_docs') or 0.0):.1f} | "
            f"{float(reader.get('mean_sae_postings') or 0.0):.1f} | "
            f"{float(reader.get('mean_bm25_postings') or 0.0):.1f} | "
            f"{float(reader.get('payload_bytes') or 0.0) / 1_000_000.0:.2f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    reader_path = args.output_dir / 'research_sae_unified_payload_reader'
    compile_reader(repo_root=repo_root, output_path=reader_path)

    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        paths = dataset_paths(
            data_root=args.data_root,
            dataset=dataset,
            run_name=args.run_name,
        )
        dataset_dir = args.output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        payload_path = dataset_dir / 'payload.ubmx'
        summary_path = dataset_dir / 'summary.json'
        quality_qrels = args.data_root / dataset / 'quality_qrels.json'
        export_cmd = [
            sys.executable,
            str(repo_root / 'scripts/research_sae_unified_payload_export.py'),
            '--documents',
            str(paths['documents']),
            '--queries',
            str(paths['queries']),
            '--doc-latents',
            str(paths['doc_latents']),
            '--query-latents',
            str(paths['query_latents']),
            '--quality-qrels',
            str(quality_qrels),
            '--payload',
            str(payload_path),
            '--summary',
            str(summary_path),
            '--top-k',
            str(args.top_k),
            '--score-mode',
            args.score_mode,
            '--sae-active-dims',
            str(args.sae_active_dims),
            '--sae-postings-per-dim',
            str(args.sae_postings_per_dim),
            '--bm25-postings-per-term',
            str(args.bm25_postings_per_term),
            '--bm25-active-terms',
            str(args.bm25_active_terms),
            '--bm25-candidate-k',
            str(args.bm25_candidate_k),
        ]
        if args.max_queries > 0:
            export_cmd.extend(['--max-queries', str(args.max_queries)])
        run_command(export_cmd)
        reader_stdout = run_reader_command(
            [str(reader_path), str(payload_path)]
        )
        reader = parse_reader_output(reader_stdout)
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        rows.append(
            {
                'dataset': dataset,
                'reader': reader,
                'quality_metrics': summary.get('quality_metrics') or {},
                'summary': summary,
            }
        )
        print(
            f'{dataset}: exact {reader["exact_matches"]}/'
            f'{reader["queries"]}',
            flush=True,
        )

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'score_mode': args.score_mode,
            'sae_active_dims': args.sae_active_dims,
            'sae_postings_per_dim': args.sae_postings_per_dim,
            'bm25_active_terms': args.bm25_active_terms,
            'bm25_postings_per_term': args.bm25_postings_per_term,
            'bm25_candidate_k': args.bm25_candidate_k,
            'max_queries': args.max_queries,
        },
        'datasets': rows,
    }
    payload['summary'] = summarize(rows)
    write_json(args.output_dir / 'unified_payload_c_benchmark.json', payload)
    render_markdown(payload, args.output_dir / 'unified_payload_c_benchmark.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
