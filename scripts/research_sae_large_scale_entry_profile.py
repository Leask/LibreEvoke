#!/usr/bin/env python3

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    load_embedding_records,
    load_latent_records,
    write_embedding_records,
    write_json,
    write_latent_records,
)
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
)
from research_sae_resident_generation_benchmark import (
    create_generation_table,
    export_payload,
    load_generation,
    query_resident,
)
from test_research_sae_block_max_pg_generation import register_function
from test_research_sae_block_max_pg_readonly import TempPostgres


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Profile SAE resident query entry visitation at scale.',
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
        default=Path('results/sae/phase44/entry-visitation'),
    )
    parser.add_argument('--scale-factors', default='1,2,4')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--doc-super-block-size', type=int, default=0)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--schema',
        default='sae_research_large_entry_profile',
    )
    parser.add_argument('--library', type=Path)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--temp-postgres', action='store_true')
    return parser.parse_args()


def parse_int_csv(value: str) -> list[int]:
    values = [int(part) for part in value.split(',') if part.strip()]
    if not values or any(value <= 0 for value in values):
        raise ValueError('scale factors must be positive integers')
    return values


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def clone_doc(record: EmbeddingRecord, *, suffix: str) -> EmbeddingRecord:
    metadata = dict(record.metadata or {})
    metadata['scale_suffix'] = suffix
    return EmbeddingRecord(
        record_id=f'{record.record_id}{suffix}',
        text=record.text,
        embedding=list(record.embedding),
        relevant_ids=None,
        metadata=metadata,
    )


def clone_latent(record: LatentRecord, *, suffix: str) -> LatentRecord:
    metadata = dict(record.metadata or {})
    metadata['scale_suffix'] = suffix
    return LatentRecord(
        record_id=f'{record.record_id}{suffix}',
        dimensions=list(record.dimensions),
        weights=list(record.weights),
        norm=record.norm,
        metadata=metadata,
    )


def prepare_scaled_inputs(
    *,
    source_paths: dict[str, Path],
    output_dir: Path,
    scale_factor: int,
) -> dict[str, Path]:
    documents = load_embedding_records(source_paths['documents'])
    queries = load_embedding_records(source_paths['queries'])
    doc_latents = load_latent_records(source_paths['doc_latents'])
    query_latents = load_latent_records(source_paths['query_latents'])
    if len(documents) != len(doc_latents):
        raise ValueError('document and latent counts differ')

    scaled_docs: list[EmbeddingRecord] = []
    scaled_doc_latents: list[LatentRecord] = []
    for tile in range(scale_factor):
        suffix = f'__scale{tile:03d}'
        scaled_docs.extend(
            clone_doc(record, suffix=suffix)
            for record in documents
        )
        scaled_doc_latents.extend(
            clone_latent(record, suffix=suffix)
            for record in doc_latents
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        'documents': output_dir / 'documents.jsonl',
        'queries': output_dir / 'queries.jsonl',
        'doc_latents': output_dir / 'doc_latents.jsonl',
        'query_latents': output_dir / 'query_latents.jsonl',
    }
    write_embedding_records(paths['documents'], scaled_docs)
    write_embedding_records(paths['queries'], queries)
    write_latent_records(paths['doc_latents'], scaled_doc_latents)
    write_latent_records(paths['query_latents'], query_latents)
    return paths


def selected_query_ids(summary: dict[str, Any], max_queries: int) -> list[str]:
    query_ids = list(summary['expected_doc_ords'])
    if max_queries > 0:
        return query_ids[:max_queries]
    return query_ids


def run_profile_config(
    conn: psycopg.Connection,
    args: argparse.Namespace,
    repo_root: Path,
    *,
    dataset: str,
    scale_factor: int,
) -> dict[str, Any]:
    base_paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    config_id = f'{dataset}-x{scale_factor}'
    config_dir = args.output_dir / dataset / f'x{scale_factor}'
    scaled_paths = prepare_scaled_inputs(
        source_paths=base_paths,
        output_dir=config_dir / 'scaled_inputs',
        scale_factor=scale_factor,
    )
    payload_path = config_dir / 'resident_generation.bin'
    summary_path = config_dir / 'resident_generation_summary.json'
    summary, export_elapsed = export_payload(
        repo_root=repo_root,
        dataset=config_id,
        paths=scaled_paths,
        payload_path=payload_path,
        summary_path=summary_path,
        top_k=args.top_k,
        layout=args.layout,
        micro_block_size=args.micro_block_size,
        doc_super_block_size=args.doc_super_block_size,
        score_mode=args.score_mode,
    )
    generation = payload_path.read_bytes()
    load_elapsed = load_generation(
        conn,
        args.schema,
        generation_id=config_id,
        generation=generation,
        metadata={
            'dataset': dataset,
            'scale_factor': scale_factor,
            'layout': args.layout,
            'micro_block_size': args.micro_block_size,
            'doc_super_block_size': args.doc_super_block_size,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'phase': '4.4',
        },
    )

    query_times: list[float] = []
    query_terms: list[float] = []
    traces: list[dict[str, Any]] = []
    exact_matches = 0
    query_ids = selected_query_ids(summary, args.max_queries)
    started = time.perf_counter()
    for query_id in query_ids:
        actual, diagnostics, elapsed = query_resident(
            conn,
            args.schema,
            generation_id=config_id,
            query_id=query_id,
            summary=summary,
        )
        expected = summary['expected_doc_ords'][query_id]
        if actual == expected:
            exact_matches += 1
        else:
            raise AssertionError(
                f'{config_id} mismatch for {query_id}: '
                f'expected={expected[:5]} actual={actual[:5]}'
            )
        query_times.append(elapsed)
        traces.append(diagnostics)
        query_terms.append(
            float(len(summary['query_dimensions'].get(query_id, [])))
        )
    query_elapsed = time.perf_counter() - started

    def mean_trace(key: str) -> float:
        return mean([float(trace[key]) for trace in traces])

    mean_query_terms = mean(query_terms)
    mean_visits = mean_trace('block_entry_visits')
    return {
        'dataset': dataset,
        'scale_factor': scale_factor,
        'documents': int(summary['index']['documents']),
        'queries': len(query_ids),
        'exact_matches': exact_matches,
        'payload_bytes': len(generation),
        'index': summary['index'],
        'timings_seconds': {
            'export': export_elapsed,
            'load': load_elapsed,
            'query_total': query_elapsed,
            'query_mean': mean(query_times),
        },
        'mean_trace': {
            'query_terms': mean_query_terms,
            'super_entry_visits': mean_trace('block_entry_binary_steps'),
            'block_entry_visits': mean_visits,
            'entry_visits_per_query_term': (
                mean_visits / mean_query_terms
                if mean_query_terms > 0.0
                else 0.0
            ),
            'opened_docs': mean_trace('opened_docs'),
            'scored_docs': mean_trace('scored_docs'),
            'decoded_postings': mean_trace('decoded_postings'),
            'posting_slice_hits': mean_trace('posting_slice_hits'),
            'memory_bytes': mean_trace('memory_bytes'),
        },
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Phase 4.4 Large-Scale Entry-Visitation Profile',
        '',
        'This profile scales prepared SAE document latents by deterministic '
        'tiling. Ranking exactness is still checked against the generated '
        'exact top-k for each scaled corpus. The goal is to stress bound '
        'construction and high-frequency latent dimensions, not retrieval '
        'quality.',
        '',
        '| Dataset | Scale | Docs | Exact | Query ms | Query terms | '
        'Super-entry visits | Block-entry visits | Visits/term | '
        'Opened docs | Payload MB | Memory MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: | ---: |',
    ]
    for row in payload['results']:
        timing = row['timings_seconds']
        trace = row['mean_trace']
        lines.append(
            f"| `{row['dataset']}` | {row['scale_factor']} | "
            f"{row['documents']} | {row['exact_matches']}/{row['queries']} | "
            f"{timing['query_mean'] * 1000.0:.3f} | "
            f"{trace['query_terms']:.2f} | "
            f"{trace['super_entry_visits']:.2f} | "
            f"{trace['block_entry_visits']:.2f} | "
            f"{trace['entry_visits_per_query_term']:.2f} | "
            f"{trace['opened_docs']:.2f} | "
            f"{row['payload_bytes'] / (1024.0 * 1024.0):.3f} | "
            f"{trace['memory_bytes'] / (1024.0 * 1024.0):.3f} |"
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
        '- `opened_docs` should stay near `top_k` with the doc-bound fast path.',
        '- `super_entry_visits` tracks the new directory-level work.',
        '- `block_entry_visits` should fall when the super-block directory can '
        'stop before expanding low-bound ranges.',
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_profile(args: argparse.Namespace, dsn: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scale_factors = parse_int_csv(args.scale_factors)
    results: list[dict[str, Any]] = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        register_function(conn, args.schema, library.resolve())
        create_generation_table(conn, args.schema)
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        for dataset in args.datasets:
            for scale_factor in scale_factors:
                print(
                    f'[{dataset}] scale_factor={scale_factor}',
                    flush=True,
                )
                row = run_profile_config(
                    conn,
                    args,
                    repo_root,
                    dataset=dataset,
                    scale_factor=scale_factor,
                )
                results.append(row)
                payload = {
                    'config': {
                        'data_root': str(args.data_root),
                        'datasets': args.datasets,
                        'run_name': args.run_name,
                        'scale_factors': scale_factors,
                        'top_k': args.top_k,
                        'micro_block_size': args.micro_block_size,
                        'doc_super_block_size': args.doc_super_block_size,
                        'layout': args.layout,
                        'score_mode': args.score_mode,
                        'max_queries': args.max_queries,
                    },
                    'results': results,
                }
                write_json(args.output_dir / 'entry_visitation_profile.json', payload)
                render_markdown(payload, args.output_dir / 'summary.md')


def main() -> int:
    args = parse_args()
    if args.temp_postgres:
        with tempfile.TemporaryDirectory(prefix='sae_entry_profile_pg_') as tmp:
            temp_pg = TempPostgres(Path(tmp))
            try:
                temp_pg.start()
                run_profile(args, temp_pg.dsn)
            finally:
                temp_pg.stop()
    else:
        run_profile(args, args.dsn)
    print(f'wrote SAE entry-visitation profile -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
