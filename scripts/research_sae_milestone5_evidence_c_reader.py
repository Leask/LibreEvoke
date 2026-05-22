#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_common import write_json
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    COMPACT_MAGIC,
    EvidencePayload,
    MAGIC,
    build_payload,
    build_rows_for_dataset,
    payload_summary,
    prune_doc_rows,
    run_payload_queries,
    write_query_file,
)
from research_sae_milestone2_deep_fusion import evaluate_run


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'milestone5' / 'evidence-c-reader'
KEY_VALUE_RE = re.compile(r'([a-zA-Z_]+)=([^ ]+)')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark EATMH001/EATMH002 standalone C readers.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--head-sizes', default='8,16,32')
    parser.add_argument(
        '--doc-row-budgets',
        default='',
        help='Optional EATMH002 compact doc-row budgets to benchmark.',
    )
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--strategies', default='scan,merge,seek')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def parse_optional_int_csv(value: str) -> list[int]:
    if not value.strip():
        return []
    return parse_int_csv(value)


def parse_str_csv(value: str) -> list[str]:
    rows = [part.strip() for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one strategy')
    return rows


def compile_reader(*, repo_root: Path, output_path: Path) -> None:
    source = repo_root / 'tests' / 'research_sae_evidence_payload_reader.c'
    subprocess.run(
        [
            'cc',
            '-std=c11',
            '-D_POSIX_C_SOURCE=200809L',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Wpedantic',
            str(source),
            '-o',
            str(output_path),
        ],
        check=True,
    )


def parse_reader_output(text: str) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, value in KEY_VALUE_RE.findall(text.strip()):
        if key == 'strategy':
            row[key] = value
            continue
        if '.' in value:
            row[key] = float(value)
        else:
            row[key] = int(value)
    return row


def limit_query_count(total: int, max_queries: int) -> int:
    if max_queries <= 0:
        return total
    return min(total, max_queries)


def run_reader(
    *,
    reader: Path,
    payload_path: Path,
    query_path: Path,
    strategy: str,
) -> dict[str, Any]:
    result = subprocess.run(
        [str(reader), str(payload_path), str(query_path), strategy],
        check=True,
        text=True,
        capture_output=True,
    )
    return parse_reader_output(result.stdout)


def run_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    reader: Path,
) -> dict[str, Any]:
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    bundle, rows, config = build_rows_for_dataset(dataset, args)
    if args.max_queries > 0:
        from research_sae_milestone4_evidence_payload import limit_bundle_queries

        query_bundle = limit_bundle_queries(bundle, args.max_queries)
    else:
        query_bundle = bundle

    payloads: dict[str, Any] = {}
    runs: dict[str, Any] = {}
    quality: dict[str, Any] = {}
    for head_size in parse_int_csv(args.head_sizes):
        configs: list[tuple[str, Any, int, bytes]] = [
            (f'head{head_size}', rows, 0, MAGIC),
        ]
        for budget in parse_optional_int_csv(args.doc_row_budgets):
            configs.append((
                f'head{head_size}_doc{budget}',
                prune_doc_rows(rows, budget),
                budget,
                COMPACT_MAGIC,
            ))
        for payload_name, score_rows, doc_budget, magic in configs:
            payload = build_payload(
                rows=score_rows,
                candidate_rows=rows,
                doc_ids=bundle.doc_ids,
                head_size=head_size,
                doc_row_budget=doc_budget,
                magic=magic,
            )
            payload_path = dataset_dir / f'evidence_{payload_name}.bin'
            query_path = dataset_dir / f'evidence_{payload_name}_queries.bin'
            payload.write(payload_path)
            decoded = EvidencePayload.read(payload_path)
            decoded = replace(decoded, doc_row_budget=doc_budget)
            write_query_file(
                path=query_path,
                payload=decoded,
                bundle=query_bundle,
                top_k=args.top_k,
            )
            rankings, performance, profile = run_payload_queries(
                bundle=query_bundle,
                payload=decoded,
                top_k=args.top_k,
            )
            evaluated = evaluate_run(
                bundle=query_bundle,
                rankings=rankings,
                performance=performance,
                top_k=args.top_k,
            )
            quality[payload_name] = {
                'metrics': evaluated.metrics,
                'performance': evaluated.performance,
                'profile': profile,
            }
            payloads[payload_name] = payload_summary(decoded, payload_path)
            for strategy in parse_str_csv(args.strategies):
                run_name = f'{payload_name}_{strategy}'
                runs[run_name] = run_reader(
                    reader=reader,
                    payload_path=payload_path,
                    query_path=query_path,
                    strategy=strategy,
                )
    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(query_bundle.queries),
            **config,
        },
        'payloads': payloads,
        'quality': quality,
        'runs': runs,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        run_name
        for result in results.values()
        for run_name in result['runs']
    })
    summary: dict[str, Any] = {}
    for name in names:
        values: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['runs'].get(name)
            if row is None:
                continue
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    values[key].append(float(value))
        summary[name] = {
            key: mean(rows)
            for key, rows in sorted(values.items())
        }
    return summary


def summarize_quality(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        run_name
        for result in results.values()
        for run_name in result['quality']
    })
    output: dict[str, Any] = {}
    for name in names:
        metric_values: dict[str, list[float]] = defaultdict(list)
        perf_values: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['quality'].get(name)
            if row is None:
                continue
            for key, value in row['metrics'].items():
                metric_values[key].append(float(value))
            for key, value in row['performance'].items():
                perf_values[key].append(float(value))
        output[name] = {
            'metrics': {
                key: mean(rows)
                for key, rows in sorted(metric_values.items())
            },
            'performance': {
                key: mean(rows)
                for key, rows in sorted(perf_values.items())
            },
        }
    return output


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Milestone 5 Evidence C Reader Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `head_sizes`: `{payload['config']['head_sizes']}`",
        f"- `doc_row_budgets`: `{payload['config']['doc_row_budgets']}`",
        f"- `strategies`: `{payload['config']['strategies']}`",
        f"- `max_queries`: `{payload['config']['max_queries']}`",
        '',
        '## Quality Guardrail',
        '',
        '| Head | Recall@100 | MRR@20 | Python mean ms |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, row in payload['quality_summary'].items():
        metrics = row['metrics']
        perf = row['performance']
        lines.append(
            f'| `{name}` | '
            f"{format_float(metrics.get('recall_at_100', 0.0))} | "
            f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
            f"{format_float(perf.get('mean_ms', 0.0))} |"
        )

    lines.extend([
        '',
        '## C Reader Matrix',
        '',
        '| Run | Exact ratio | Mean ms | Touched postings | Candidates | Rerank terms | Max score delta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('exact_ratio', 0.0))} | "
            f"{format_float(row.get('mean_ms', 0.0))} | "
            f"{format_float(row.get('mean_postings_touched', 0.0))} | "
            f"{format_float(row.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(row.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(row.get('max_score_delta', 0.0))} |"
        )

    lines.extend(['', '## Dataset Details', ''])
    for dataset, result in payload['results'].items():
        lines.extend([
            f'### `{dataset}`',
            '',
            '| Run | Exact ratio | Mean ms | Rerank terms |',
            '| --- | ---: | ---: | ---: |',
        ])
        for name, row in sorted(result['runs'].items()):
            lines.append(
                f'| `{name}` | '
                f"{format_float(float(row.get('exact_ratio', 0.0)))} | "
                f"{format_float(float(row.get('mean_ms', 0.0)))} | "
                f"{format_float(float(row.get('mean_rerank_doc_terms', 0.0)))} |"
            )
        lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reader = args.output_dir / 'research_sae_evidence_payload_reader'
    compile_reader(repo_root=repo_root, output_path=reader)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] C evidence reader start', flush=True)
        results[dataset] = run_dataset(dataset=dataset, args=args, reader=reader)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'head_sizes': args.head_sizes,
            'doc_row_budgets': args.doc_row_budgets,
            'strategies': args.strategies,
            'max_queries': args.max_queries,
        },
        'results': results,
        'summary': summarize(results),
        'quality_summary': summarize_quality(results),
    }
    write_json(args.output_dir / 'milestone5_evidence_c_reader.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-5 C evidence reader -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
