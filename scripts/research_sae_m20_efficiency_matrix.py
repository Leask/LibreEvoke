#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    load_quality_qrels,
)
from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    read_jsonl,
    write_json,
)
from research_sae_milestone2_deep_fusion import build_base_atom_rows
from research_sae_milestone2_followup_experiments import format_float
from research_sae_milestone4_evidence_payload import (
    COMPACT_MAGIC,
    EvidencePayload,
    MAGIC,
    build_payload,
    payload_summary,
    prune_doc_rows,
    run_payload_queries,
    write_query_file,
)
from research_sae_milestone5_evidence_c_reader import (
    compile_reader,
    run_reader,
)
from research_sae_phase5_gap_exploration import DatasetBundle
from research_sae_pre_sql_unified_exploration import (
    estimate_taus,
    postings_to_impacts,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
)


DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'm20' / 'efficiency-matrix'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run an efficiency-only matrix for read-only BM25+SAE '
            'evidence-atom payloads. This runner intentionally does not '
            'report Recall/MRR/NDCG/MAP.'
        ),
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
    parser.add_argument('--head-sizes', default='16')
    parser.add_argument('--doc-row-budgets', default='128')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--candidate-subset-queries',
        type=int,
        default=0,
        help=(
            'Restrict documents and queries to the first N candidate rows '
            'from candidate_rows.jsonl. This keeps large materialized M97 '
            'roots usable for read-only smoke checks while preserving the '
            'same candidate-doc surface for those queries.'
        ),
    )
    parser.add_argument('--strategies', default='scan')
    parser.add_argument('--skip-c-reader', action='store_true')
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


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def limit_bundle_queries(bundle: DatasetBundle, max_queries: int) -> DatasetBundle:
    if max_queries <= 0 or max_queries >= len(bundle.queries):
        return bundle
    queries = bundle.queries[:max_queries]
    query_ids = {query.record_id for query in queries}
    return replace(
        bundle,
        queries=queries,
        query_latents=[
            latent for latent in bundle.query_latents
            if latent.record_id in query_ids
        ],
        quality_qrels={
            query_id: qrels
            for query_id, qrels in bundle.quality_qrels.items()
            if query_id in query_ids
        },
        query_vectors={
            query_id: vector
            for query_id, vector in bundle.query_vectors.items()
            if query_id in query_ids
        },
        query_latents_by_id={
            query_id: latent
            for query_id, latent in bundle.query_latents_by_id.items()
            if query_id in query_ids
        },
    )


def candidate_subset_ids(
    dataset_dir: Path,
    *,
    max_queries: int,
) -> tuple[set[str], set[str]]:
    if max_queries <= 0:
        return set(), set()
    path = dataset_dir / 'candidate_rows.jsonl'
    if not path.exists():
        raise FileNotFoundError(
            f'candidate subset requested but {path} does not exist'
        )
    doc_ids: set[str] = set()
    query_ids: set[str] = set()
    for row in read_jsonl(path):
        query_id = row.get('query_id')
        if query_id is None:
            continue
        query_ids.add(str(query_id))
        doc_ids.update(str(value) for value in row.get('candidate_doc_ids') or [])
        if len(query_ids) >= max_queries:
            break
    if not query_ids or not doc_ids:
        raise ValueError(f'no candidate subset rows selected from {path}')
    return doc_ids, query_ids


def load_efficiency_bundle(dataset: str, args: argparse.Namespace) -> DatasetBundle:
    dataset_dir = args.data_root / dataset
    run_dir = dataset_dir / args.run_name
    documents_path = dataset_dir / 'documents.jsonl'
    queries_path = dataset_dir / 'queries.jsonl'
    doc_latents_path = run_dir / 'doc_latents.jsonl'
    query_latents_path = run_dir / 'query_latents.jsonl'
    for path in (
        documents_path,
        queries_path,
        doc_latents_path,
        query_latents_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f'missing M20 efficiency artifact for {dataset}: {path}'
            )

    subset_doc_ids, subset_query_ids = candidate_subset_ids(
        dataset_dir,
        max_queries=args.candidate_subset_queries,
    )
    documents = load_embedding_records(documents_path)
    queries = load_embedding_records(queries_path)
    doc_latents = load_latent_records(doc_latents_path)
    query_latents = load_latent_records(query_latents_path)
    if subset_doc_ids:
        documents = [
            record for record in documents
            if record.record_id in subset_doc_ids
        ]
        doc_latents = [
            latent for latent in doc_latents
            if latent.record_id in subset_doc_ids
        ]
    if subset_query_ids:
        queries = [
            record for record in queries
            if record.record_id in subset_query_ids
        ]
        query_latents = [
            latent for latent in query_latents
            if latent.record_id in subset_query_ids
        ]
    qrels_path = dataset_dir / 'quality_qrels.json'
    quality_qrels = load_quality_qrels(qrels_path) if qrels_path.exists() else {}
    if subset_query_ids:
        quality_qrels = {
            query_id: {
                doc_id: score
                for doc_id, score in qrels.items()
                if not subset_doc_ids or doc_id in subset_doc_ids
            }
            for query_id, qrels in quality_qrels.items()
            if query_id in subset_query_ids
        }
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    sae_postings, sae_stats = build_sae_postings(
        doc_latents,
        score_mode=args.score_mode,
    )
    return DatasetBundle(
        name=dataset,
        documents=documents,
        queries=queries,
        doc_latents=doc_latents,
        query_latents=query_latents,
        quality_qrels=quality_qrels,
        doc_ids=[record.record_id for record in documents],
        doc_matrix=np.empty((0, 0), dtype=np.float32),
        query_vectors={},
        query_latents_by_id={
            latent.record_id: latent
            for latent in query_latents
        },
        bm25_postings=bm25_postings,
        sae_postings=sae_postings,
        bm25_stats=bm25_stats,
        sae_stats=sae_stats,
    )


def build_atom_rows(
    *,
    bundle: DatasetBundle,
    args: argparse.Namespace,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    bm25_impacts = postings_to_impacts(
        bundle.bm25_postings,
        source='bm25',
        doc_count=len(bundle.documents),
    )
    sae_impacts = postings_to_impacts(
        bundle.sae_postings,
        source='sae',
        doc_count=len(bundle.documents),
    )
    taus = estimate_taus(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        top_k=args.top_k,
    )
    rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=args.bm25_weight / max(1.0e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1.0e-9, taus['sae']),
    )
    return rows, {'taus': taus}


def run_dataset(
    *,
    dataset: str,
    args: argparse.Namespace,
    reader: Path | None,
) -> dict[str, Any]:
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    build_started = time.perf_counter()
    bundle = load_efficiency_bundle(dataset, args)
    rows, config = build_atom_rows(bundle=bundle, args=args)
    build_seconds = time.perf_counter() - build_started
    query_bundle = limit_bundle_queries(bundle, args.max_queries)

    payloads: dict[str, Any] = {}
    python_runs: dict[str, Any] = {}
    c_runs: dict[str, Any] = {}
    for head_size in parse_int_csv(args.head_sizes):
        configs: list[tuple[str, list[dict[str, float]], int, bytes]] = [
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
            _rankings, performance, profile = run_payload_queries(
                bundle=query_bundle,
                payload=decoded,
                top_k=args.top_k,
            )
            python_runs[payload_name] = {
                'performance': performance,
                'profile': profile,
            }
            payloads[payload_name] = payload_summary(decoded, payload_path)
            if reader is None:
                continue
            write_query_file(
                path=query_path,
                payload=decoded,
                bundle=query_bundle,
                top_k=args.top_k,
            )
            for strategy in parse_str_csv(args.strategies):
                run_name = f'{payload_name}_{strategy}'
                c_runs[run_name] = run_reader(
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
            'qrels_present': bool(bundle.quality_qrels),
            'quality_claim_allowed': False,
            'build_seconds': build_seconds,
            **config,
        },
        'payloads': payloads,
        'python_runs': python_runs,
        'c_runs': c_runs,
    }


def summarize_python(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result['python_runs']
    })
    output: dict[str, Any] = {}
    for name in names:
        perf_values: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['python_runs'].get(name)
            if row is None:
                continue
            for key, value in row['performance'].items():
                perf_values[key].append(float(value))
        output[name] = {
            key: mean(values)
            for key, values in sorted(perf_values.items())
        }
    return output


def summarize_c(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result['c_runs']
    })
    output: dict[str, Any] = {}
    for name in names:
        values: dict[str, list[float]] = defaultdict(list)
        for result in results.values():
            row = result['c_runs'].get(name)
            if row is None:
                continue
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    values[key].append(float(value))
        output[name] = {
            key: mean(rows)
            for key, rows in sorted(values.items())
        }
    return output


def summarize_payloads(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        name
        for result in results.values()
        for name in result['payloads']
    })
    output: dict[str, Any] = {}
    for name in names:
        values: dict[str, list[float]] = defaultdict(list)
        strings: dict[str, set[str]] = defaultdict(set)
        for result in results.values():
            row = result['payloads'].get(name)
            if row is None:
                continue
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    values[key].append(float(value))
                elif isinstance(value, str):
                    strings[key].add(value)
        output[name] = {
            key: mean(rows)
            for key, rows in sorted(values.items())
        }
        for key, rows in sorted(strings.items()):
            if len(rows) == 1:
                output[name][key] = next(iter(rows))
            elif rows:
                output[name][key] = ','.join(sorted(rows))
    return output


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M20 Efficiency Matrix',
        '',
        'This report is efficiency-only. It intentionally does not report ',
        'Recall, MRR, NDCG, or MAP because real workload quality requires ',
        'qrels or defensible proxy-qrels.',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `head_sizes`: `{payload['config']['head_sizes']}`",
        f"- `doc_row_budgets`: `{payload['config']['doc_row_budgets']}`",
        f"- `strategies`: `{payload['config']['strategies']}`",
        f"- `max_queries`: `{payload['config']['max_queries']}`",
        '',
        '## Python Payload Efficiency',
        '',
        '| Run | Query hits | Touched postings | Candidates | Rerank terms | Mean ms | P95 ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['python_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('mean_query_atom_hits', 0.0))} | "
            f"{format_float(row.get('mean_postings_touched', 0.0))} | "
            f"{format_float(row.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(row.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(row.get('mean_ms', 0.0))} | "
            f"{format_float(row.get('p95_ms', 0.0))} |"
        )

    lines.extend([
        '',
        '## Standalone C Efficiency',
        '',
        '| Run | Exact ratio | Mean ms | Touched postings | Candidates | Rerank terms | Max score delta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    if payload['c_summary']:
        for name, row in payload['c_summary'].items():
            lines.append(
                f'| `{name}` | '
                f"{format_float(row.get('exact_ratio', 0.0))} | "
                f"{format_float(row.get('mean_ms', 0.0))} | "
                f"{format_float(row.get('mean_postings_touched', 0.0))} | "
                f"{format_float(row.get('mean_candidate_docs', 0.0))} | "
                f"{format_float(row.get('mean_rerank_doc_terms', 0.0))} | "
                f"{format_float(row.get('max_score_delta', 0.0))} |"
            )
    else:
        lines.append('| skipped | 0 | 0 | 0 | 0 | 0 | 0 |')

    lines.extend([
        '',
        '## Payload Shape',
        '',
        '| Payload | Magic | Bytes | Atoms | Doc budget | Doc pairs | Head pairs |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['payload_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"`{row.get('magic', '')}` | "
            f"{format_float(row.get('bytes', 0.0))} | "
            f"{format_float(row.get('atoms', 0.0))} | "
            f"{format_float(row.get('doc_row_budget', 0.0))} | "
            f"{format_float(row.get('doc_pairs', 0.0))} | "
            f"{format_float(row.get('head_pairs', 0.0))} |"
        )

    lines.extend([
        '',
        '## Dataset Readiness',
        '',
        '| Dataset | Documents | Queries | Qrels present | Quality claim allowed | Build seconds |',
        '| --- | ---: | ---: | --- | --- | ---: |',
    ])
    for dataset, result in payload['results'].items():
        config = result['config']
        lines.append(
            f'| `{dataset}` | '
            f"{config['documents']} | "
            f"{config['queries']} | "
            f"`{config['qrels_present']}` | "
            f"`{config['quality_claim_allowed']}` | "
            f"{format_float(config['build_seconds'])} |"
        )
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reader = None
    if not args.skip_c_reader:
        repo_root = Path(__file__).resolve().parents[1]
        reader = args.output_dir / 'research_sae_evidence_payload_reader'
        compile_reader(repo_root=repo_root, output_path=reader)

    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] M20 efficiency start', flush=True)
        results[dataset] = run_dataset(
            dataset=dataset,
            args=args,
            reader=reader,
        )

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
            'quality_metrics_reported': False,
        },
        'results': results,
        'python_summary': summarize_python(results),
        'c_summary': summarize_c(results),
        'payload_summary': summarize_payloads(results),
    }
    write_json(args.output_dir / 'm20_efficiency_matrix.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote M20 efficiency matrix -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
