#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from research_sae_candidate_budget_rerank import (
    RunConfig,
    evaluate_config,
    prepare_dataset,
)
from research_sae_common import evaluate_rankings, write_json
from research_sae_native_candidate_rerank_benchmark import run_reader
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    compile_reader,
    dataset_paths,
    export_payload,
)


@dataclass(frozen=True)
class CandidateConfig:
    active_dims: int
    postings_per_dim: int

    @property
    def name(self) -> str:
        return f'd{self.active_dims}_pdim{self.postings_per_dim}'


@dataclass(frozen=True)
class QualityArgs:
    data_root: Path
    run_name: str
    max_queries: int
    score_mode: str
    top_k: int
    sae_query_max_df_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Join v4 native SAE candidate-rerank cost counters with the qrels '
            'quality metrics from the Python candidate-budget evaluator.'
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
        default=Path('results/sae/phase411/v4-quality-cost-sweep'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument(
        '--head-sizes',
        default='16,24,32',
        help='Comma-separated v4 impact-head sizes to export.',
    )
    parser.add_argument(
        '--configs',
        default='8:16,8:24,8:32,12:16,12:24,12:32,16:16,16:24,16:32',
        help='Comma-separated active_dims:postings_per_dim configs.',
    )
    parser.add_argument(
        '--sae-query-max-df-ratio',
        type=float,
        default=1.0,
        help='Drop query dims appearing in more than this document ratio.',
    )
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def parse_int_csv(value: str, *, allow_zero: bool = False) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    minimum = 0 if allow_zero else 1
    if not rows or any(row < minimum for row in rows):
        raise ValueError(f'expected comma-separated integers >= {minimum}')
    return rows


def parse_configs(value: str) -> list[CandidateConfig]:
    configs: list[CandidateConfig] = []
    for part in value.split(','):
        raw = part.strip()
        if not raw:
            continue
        pieces = raw.split(':')
        if len(pieces) != 2:
            raise ValueError(f'invalid config: {raw}')
        active_dims = int(pieces[0])
        postings_per_dim = int(pieces[1])
        if active_dims <= 0 or postings_per_dim <= 0:
            raise ValueError(f'invalid config: {raw}')
        configs.append(
            CandidateConfig(
                active_dims=active_dims,
                postings_per_dim=postings_per_dim,
            )
        )
    if not configs:
        raise ValueError('at least one config is required')
    return configs


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    return statistics.fmean(rows) if rows else 0.0


def metric(row: dict[str, Any], key: str) -> float:
    value = row.get(key, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def payload_bytes(payload: dict[str, Any], key: str) -> float:
    packed = payload.get('packed') or {}
    value = packed.get(key, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def evaluate_quality(
    *,
    dataset: str,
    args: argparse.Namespace,
    configs: Sequence[CandidateConfig],
) -> dict[str, Any]:
    quality_args = QualityArgs(
        data_root=args.data_root,
        run_name=args.run_name,
        max_queries=args.max_queries,
        score_mode=args.score_mode,
        top_k=args.top_k,
        sae_query_max_df_ratio=args.sae_query_max_df_ratio,
    )
    prepared = prepare_dataset(dataset=dataset, args=quality_args)
    max_df = max(
        1,
        int(len(prepared.documents) * args.sae_query_max_df_ratio),
    )
    full_metrics = evaluate_rankings(
        prepared.full_rankings,
        prepared.qrels,
        ks=(20, args.top_k),
    )
    rows: dict[str, Any] = {}
    recall_key = f'recall_at_{args.top_k}'
    full_recall = metric(full_metrics, recall_key)
    full_mrr = metric(full_metrics, 'mrr_at_20')
    for config in configs:
        run_config = RunConfig(
            strategy='top_weight',
            active_dims=config.active_dims,
            postings_per_dim=config.postings_per_dim,
            incremental_penalty=0.0,
        )
        row = evaluate_config(
            prepared,
            config=run_config,
            max_df=max_df,
            top_k=args.top_k,
        )
        row['quality_deltas'] = {
            recall_key: metric(row['metrics'], recall_key) - full_recall,
            'mrr_at_20': metric(row['metrics'], 'mrr_at_20') - full_mrr,
        }
        rows[config.name] = row
    return {
        'stats': {
            'documents': len(prepared.documents),
            'queries': len(prepared.query_latents),
            'qrels': sum(len(values) for values in prepared.qrels.values()),
            'dimensions': len(prepared.postings_by_dim),
        },
        'full_exact_metrics': full_metrics,
        'runs': rows,
    }


def run_native_head(
    *,
    repo_root: Path,
    reader_path: Path,
    dataset: str,
    head_size: int,
    args: argparse.Namespace,
    configs: Sequence[CandidateConfig],
) -> dict[str, Any]:
    started = time.perf_counter()
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    dataset_dir = args.output_dir / dataset / f'head_{head_size}'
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
        impact_head_size=head_size,
    )
    exact_reader, exact_elapsed, exact_timings = run_reader(
        repo_root=repo_root,
        reader_path=reader_path,
        payload_path=dataset_dir / 'packed_payload.bin',
        repeat=args.repeat,
    )
    if exact_reader.get('exact_matches') != payload_summary['queries']:
        raise SystemExit(f'C exact parity failed for {dataset}: {exact_reader}')

    approx_readers: dict[str, Any] = {}
    for config in configs:
        if config.postings_per_dim > head_size:
            continue
        reader, elapsed, timings = run_reader(
            repo_root=repo_root,
            reader_path=reader_path,
            payload_path=dataset_dir / 'packed_payload.bin',
            repeat=args.repeat,
            active_dims=config.active_dims,
            postings_per_dim=config.postings_per_dim,
        )
        if reader.get('approx_mode') != 1:
            raise SystemExit(f'approx mode was not enabled: {reader}')
        approx_readers[config.name] = {
            'active_dims': config.active_dims,
            'postings_per_dim': config.postings_per_dim,
            'reader': reader,
            'elapsed_seconds': elapsed,
            'elapsed_seconds_runs': timings,
        }

    return {
        'payload': payload_summary,
        'exact_reader': exact_reader,
        'approx_readers': approx_readers,
        'timings_seconds': {
            'payload_export': payload_elapsed,
            'exact_reader': exact_elapsed,
            'exact_reader_runs': exact_timings,
            'head_total': time.perf_counter() - started,
        },
    }


def aggregate(payload: dict[str, Any], *, top_k: int) -> list[dict[str, Any]]:
    recall_key = f'recall_at_{top_k}'
    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for dataset, result in payload['datasets'].items():
        quality = result['quality']['runs']
        for head_raw, native_result in result['native_heads'].items():
            head_size = int(head_raw)
            for config_name, native_row in (
                native_result['approx_readers'].items()
            ):
                groups.setdefault((head_size, config_name), []).append(
                    {
                        'dataset': dataset,
                        'quality': quality[config_name],
                        'native': native_row,
                        'payload': native_result['payload'],
                    }
                )

    rows: list[dict[str, Any]] = []
    for (head_size, config_name), items in sorted(groups.items()):
        quality_rows = [item['quality'] for item in items]
        native_rows = [item['native'] for item in items]
        reader_rows = [item['native']['reader'] for item in items]
        payloads = [item['payload'] for item in items]
        rows.append(
            {
                'head_size': head_size,
                'config_name': config_name,
                'datasets': [item['dataset'] for item in items],
                'mean_recall_at_top_k': mean(
                    metric(row['metrics'], recall_key) for row in quality_rows
                ),
                'mean_mrr_at_20': mean(
                    metric(row['metrics'], 'mrr_at_20') for row in quality_rows
                ),
                'mean_recall_delta': mean(
                    metric(row['quality_deltas'], recall_key)
                    for row in quality_rows
                ),
                'mean_mrr_delta': mean(
                    metric(row['quality_deltas'], 'mrr_at_20')
                    for row in quality_rows
                ),
                'mean_native_seconds': mean(
                    metric(row, 'elapsed_seconds') for row in native_rows
                ),
                'mean_candidate_docs': mean(
                    metric(row, 'mean_candidate_docs') for row in reader_rows
                ),
                'mean_exact_overlap': mean(
                    metric(row, 'mean_exact_overlap') for row in reader_rows
                ),
                'mean_generator_visits': mean(
                    metric(row, 'mean_generator_entry_visits')
                    for row in reader_rows
                ),
                'mean_generator_decoded': mean(
                    metric(row, 'mean_generator_decoded_postings')
                    for row in reader_rows
                ),
                'mean_rerank_doc_terms': mean(
                    metric(row, 'mean_rerank_doc_terms')
                    for row in reader_rows
                ),
                'mean_generation_mb': mean(
                    payload_bytes(row, 'generation_bytes') / 1_000_000.0
                    for row in payloads
                ),
                'mean_payload_mb': mean(
                    payload_bytes(row, 'payload_bytes') / 1_000_000.0
                    for row in payloads
                ),
                'mean_impact_head_pairs': mean(
                    payload_bytes(row, 'impact_head_pairs') for row in payloads
                ),
                'mean_doc_vector_pairs': mean(
                    payload_bytes(row, 'doc_vector_pairs') for row in payloads
                ),
            }
        )
    return rows


def best_tradeoffs(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    conservative = max(
        rows,
        key=lambda row: (
            row['mean_recall_delta'],
            row['mean_mrr_delta'],
            -row['mean_native_seconds'],
        ),
    )
    near_lossless = [
        row for row in rows if row['mean_recall_delta'] >= -0.01
    ]
    efficient_pool = near_lossless or list(rows)
    efficient = min(
        efficient_pool,
        key=lambda row: (
            row['mean_native_seconds'],
            row['mean_candidate_docs'],
            -row['mean_recall_delta'],
        ),
    )
    compact = min(
        rows,
        key=lambda row: (
            row['mean_generation_mb'],
            -row['mean_recall_delta'],
            row['mean_native_seconds'],
        ),
    )
    return {
        'conservative_quality': conservative,
        'efficient_near_lossless': efficient,
        'compact_storage': compact,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    recall_key = f"recall_at_{payload['config']['top_k']}"
    rows = payload['aggregate_rows']
    lines = [
        '# SAE Block-Max Phase 4.11 V4 Quality/Cost Sweep',
        '',
        'This sweep joins two previously separate signals:',
        '',
        '- native v4 payload cost from the standalone C reader;',
        '- qrels quality from the Python candidate-budget exact rerank path.',
        '',
        'Only `top_weight` candidate selection is included because that is the '
        'strategy implemented by the current native v4 reader.',
        '',
        '## Full Exact Qrels Baseline',
        '',
        '| Dataset | Docs | Queries | R@100 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['datasets'].items():
        metrics = result['quality']['full_exact_metrics']
        stats = result['quality']['stats']
        lines.append(
            f"| `{dataset}` | {stats['documents']} | {stats['queries']} | "
            f"{metric(metrics, recall_key):.4f} | "
            f"{metric(metrics, 'mrr_at_20'):.4f} |"
        )

    lines.extend([
        '',
        '## Aggregate Native-Compatible Tradeoffs',
        '',
        '| Head | Config | dR@100 | dMRR@20 | C seconds | Candidates | '
        'Exact overlap | Gen visits | Gen decoded | Generation MB |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ])
    for row in sorted(
        rows,
        key=lambda item: (
            item['head_size'],
            item['mean_recall_delta'],
            -item['mean_native_seconds'],
        ),
        reverse=True,
    ):
        lines.append(
            f"| {row['head_size']} | `{row['config_name']}` | "
            f"{row['mean_recall_delta']:+.4f} | "
            f"{row['mean_mrr_delta']:+.4f} | "
            f"{row['mean_native_seconds']:.6f} | "
            f"{row['mean_candidate_docs']:.1f} | "
            f"{row['mean_exact_overlap']:.4f} | "
            f"{row['mean_generator_visits']:.1f} | "
            f"{row['mean_generator_decoded']:.1f} | "
            f"{row['mean_generation_mb']:.2f} |"
        )

    lines.extend([
        '',
        '## Selected Rows',
        '',
    ])
    for name, row in payload['best_tradeoffs'].items():
        lines.append(
            f"- `{name}`: head `{row['head_size']}`, "
            f"`{row['config_name']}`, dR@100 "
            f"`{row['mean_recall_delta']:+.4f}`, dMRR@20 "
            f"`{row['mean_mrr_delta']:+.4f}`, C seconds "
            f"`{row['mean_native_seconds']:.6f}`, candidates "
            f"`{row['mean_candidate_docs']:.1f}`."
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        'The v4 path is now evaluated as a retrieval policy rather than only '
        'as a physical microbenchmark. If a row keeps qrels recall close to '
        'the full exact SAE ranking, its C counters are meaningful for the '
        'native index design decision.',
        '',
        'The next step should use the selected row as the read-only PostgreSQL '
        'payload target, then decide whether row-wise document-vector '
        'duplication needs compression before mutable maintenance is added.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.repeat <= 0:
        raise ValueError('--repeat must be positive')
    if args.max_queries < 0:
        raise ValueError('--max-queries must be non-negative')
    if args.sae_query_max_df_ratio <= 0.0:
        raise ValueError('--sae-query-max-df-ratio must be positive')

    head_sizes = parse_int_csv(args.head_sizes)
    configs = parse_configs(args.configs)
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir
    reader_path = output_dir / 'research_sae_packed_microblock_reader'
    output_dir.mkdir(parents=True, exist_ok=True)
    compile_elapsed = compile_reader(repo_root=repo_root, output_path=reader_path)

    datasets: dict[str, Any] = {}
    for dataset in args.datasets:
        quality = evaluate_quality(dataset=dataset, args=args, configs=configs)
        native_heads: dict[str, Any] = {}
        for head_size in head_sizes:
            head_configs = [
                config
                for config in configs
                if config.postings_per_dim <= head_size
            ]
            if not head_configs:
                continue
            native_heads[str(head_size)] = run_native_head(
                repo_root=repo_root,
                reader_path=reader_path,
                dataset=dataset,
                head_size=head_size,
                args=args,
                configs=head_configs,
            )
        datasets[dataset] = {
            'quality': quality,
            'native_heads': native_heads,
        }
        print(f'[{dataset}] v4 quality/cost sweep complete', flush=True)

    payload: dict[str, Any] = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'micro_block_size': args.micro_block_size,
            'layout': args.layout,
            'score_mode': args.score_mode,
            'repeat': args.repeat,
            'head_sizes': head_sizes,
            'configs': [
                {
                    'active_dims': config.active_dims,
                    'postings_per_dim': config.postings_per_dim,
                    'name': config.name,
                }
                for config in configs
            ],
            'sae_query_max_df_ratio': args.sae_query_max_df_ratio,
            'max_queries': args.max_queries,
            'compile_reader_seconds': compile_elapsed,
        },
        'datasets': datasets,
    }
    rows = aggregate(payload, top_k=args.top_k)
    payload['aggregate_rows'] = rows
    payload['best_tradeoffs'] = best_tradeoffs(rows)
    write_json(output_dir / 'v4_quality_cost_sweep.json', payload)
    render_markdown(payload, output_dir / 'summary.md')
    print(f'wrote v4 quality/cost sweep -> {output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
