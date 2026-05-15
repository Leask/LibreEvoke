#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

from benchmark_pg18_matrix import DEFAULT_DATASETS_DIR, OFFICIAL_ORDER
from benchmark_sae_quality_matrix import (
    DEFAULT_SNOWFLAKE_MODEL,
    prepare_dataset,
)
from research_sae_common import (
    EmbeddingRecord,
    TrainConfig,
    encode_latents,
    ensure_dir,
    latent_density_report,
    load_embedding_records,
    load_sae_model,
    parse_vector,
    records_to_matrix,
    train_topk_sae,
    write_embedding_records,
    write_json,
    write_latent_records,
)
from research_sae_export_embeddings import embed_texts


DEFAULT_OUTPUT_ROOT = Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a shared SAE teacher over multiple BEIR datasets. '
            'This keeps latent atom ids globally meaningful for '
            'text-to-atoms student training.'
        ),
    )
    parser.add_argument('--datasets', nargs='+', default=OFFICIAL_ORDER)
    parser.add_argument('--datasets-dir', type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--embedding-batch-size', type=int, default=16)
    parser.add_argument('--max-docs', type=int, default=2000)
    parser.add_argument('--max-queries', type=int, default=100)
    parser.add_argument('--latent-dims', type=int, default=8192)
    parser.add_argument('--active-dims', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--rebuild-data', action='store_true')
    parser.add_argument('--rebuild-model', action='store_true')
    parser.add_argument('--rebuild-latents', action='store_true')
    parser.add_argument(
        '--extra-unlabeled-jsonl',
        type=Path,
        action='append',
        default=[],
        help=(
            'Optional unlabeled domain text rows. Rows may contain id/text '
            'and optional embedding. Missing embeddings are generated as '
            'document embeddings. These rows train the shared SAE only; '
            'they do not create quality claims.'
        ),
    )
    parser.add_argument('--max-extra-unlabeled-docs', type=int, default=0)
    return parser.parse_args()


def reservoir_sample_records(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if len(sample) < limit:
            sample.append(row)
            continue
        replacement = rng.randrange(index + 1)
        if replacement < limit:
            sample[replacement] = row
    return sample


def load_unlabeled_jsonl(
    paths: Sequence[Path],
    *,
    embedding_model: str,
    embedding_dim: int,
    embedding_batch_size: int,
    max_records: int,
    seed: int,
) -> list[EmbeddingRecord]:
    def parse_json_row(line: str) -> dict[str, Any]:
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            # PostgreSQL COPY text format escapes backslashes again.  The
            # unlabeled commons dumps are JSON values exported through COPY, so
            # JSON escapes such as \" can arrive as \\" and must be folded
            # once before normal NDJSON parsing.
            return json.loads(line.replace('\\\\', '\\'))

    raw_rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open('r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = parse_json_row(line)
                text = str(row.get('text') or '').strip()
                if not text:
                    continue
                row['_source_path'] = str(path)
                raw_rows.append(row)

    raw_rows = reservoir_sample_records(
        raw_rows,
        limit=max_records,
        seed=seed,
    )
    missing_embedding_texts: list[str] = []
    missing_embedding_rows: list[dict[str, Any]] = []
    records: list[EmbeddingRecord] = []

    for offset, row in enumerate(raw_rows):
        record_id = str(row.get('id') or row.get('record_id') or offset)
        record_id = f'unlabeled:{record_id}'
        text = str(row.get('text') or '')
        embedding = parse_vector(row.get('embedding'))
        if embedding:
            records.append(
                EmbeddingRecord(
                    record_id=record_id,
                    text=text,
                    embedding=embedding,
                    metadata={
                        'source': 'unlabeled',
                        'source_path': row.get('_source_path'),
                    },
                )
            )
            continue
        missing_embedding_rows.append(
            {
                'record_id': record_id,
                'text': text,
                'source_path': row.get('_source_path'),
            }
        )
        missing_embedding_texts.append(text)

    if missing_embedding_rows:
        vectors = embed_texts(
            missing_embedding_texts,
            model_name=embedding_model,
            batch_size=embedding_batch_size,
            query=False,
            output_dim=embedding_dim,
        )
        for row, vector in zip(missing_embedding_rows, vectors):
            records.append(
                EmbeddingRecord(
                    record_id=row['record_id'],
                    text=row['text'],
                    embedding=vector,
                    metadata={
                        'source': 'unlabeled',
                        'source_path': row['source_path'],
                    },
                )
            )

    return records


def prepare_beir_datasets(
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    manifests: dict[str, dict[str, Any]] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] prepare embeddings/qrels', flush=True)
        output_dir = args.output_root / dataset
        documents, queries, qrels = prepare_dataset(
            dataset=dataset,
            dataset_dir=args.datasets_dir / dataset,
            output_dir=output_dir,
            args=args,
        )
        manifests[dataset] = {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in qrels.values()),
            'paths': {
                'documents': str(output_dir / 'documents.jsonl'),
                'queries': str(output_dir / 'queries.jsonl'),
                'quality_qrels': str(output_dir / 'quality_qrels.json'),
            },
        }
    return manifests


def train_or_load_shared_model(
    *,
    records: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> dict[str, Any]:
    run_dir = args.output_root / args.teacher_run
    model_dir = run_dir / 'model'
    metrics_path = model_dir / 'training_metrics.json'
    if (
        not args.rebuild_model
        and (model_dir / 'sae.pt').exists()
        and metrics_path.exists()
    ):
        return json.loads(metrics_path.read_text(encoding='utf-8'))

    matrix = records_to_matrix(records)
    config = TrainConfig(
        input_dim=int(matrix.shape[1]),
        latent_dims=args.latent_dims,
        active_dims=args.active_dims,
        normalize='l2',
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(
        'training shared SAE '
        f'docs={len(records)} latent={args.latent_dims} '
        f'active={args.active_dims}',
        flush=True,
    )
    metrics = train_topk_sae(
        matrix,
        config,
        output_dir=model_dir,
        device=args.device,
    )
    return metrics


def encode_dataset_latents(
    *,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_dir = args.output_root / dataset
    run_dir = dataset_dir / args.teacher_run
    doc_latents_path = run_dir / 'doc_latents.jsonl'
    query_latents_path = run_dir / 'query_latents.jsonl'
    density_path = run_dir / 'density.json'
    if (
        not args.rebuild_latents
        and doc_latents_path.exists()
        and query_latents_path.exists()
        and density_path.exists()
    ):
        return json.loads(density_path.read_text(encoding='utf-8'))

    model = load_sae_model(
        args.output_root / args.teacher_run / 'model',
        device=args.device,
    )
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    doc_latents = encode_latents(
        documents,
        model,
        batch_size=args.batch_size,
        normalize='l2',
        device=args.device,
    )
    query_latents = encode_latents(
        queries,
        model,
        batch_size=args.batch_size,
        normalize='l2',
        device=args.device,
    )
    density = {
        'documents': latent_density_report(doc_latents),
        'queries': latent_density_report(query_latents),
    }
    ensure_dir(run_dir)
    write_latent_records(doc_latents_path, doc_latents)
    write_latent_records(query_latents_path, query_latents)
    write_json(density_path, density)
    return density


def encode_unlabeled_latents(
    *,
    records: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not records:
        return None

    run_dir = args.output_root / args.teacher_run
    latents_path = run_dir / 'unlabeled_latents.jsonl'
    density_path = run_dir / 'unlabeled_density.json'
    if (
        not args.rebuild_latents
        and latents_path.exists()
        and density_path.exists()
    ):
        return json.loads(density_path.read_text(encoding='utf-8'))

    model = load_sae_model(
        args.output_root / args.teacher_run / 'model',
        device=args.device,
    )
    latents = encode_latents(
        records,
        model,
        batch_size=args.batch_size,
        normalize='l2',
        device=args.device,
    )
    density = latent_density_report(latents)
    ensure_dir(run_dir)
    write_latent_records(latents_path, latents)
    write_json(density_path, density)
    return density


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# Shared SAE Teacher Artifact',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        f"- `datasets`: `{', '.join(payload['datasets'])}`",
        f"- `training_records`: `{payload['training_records']}`",
        f"- `unlabeled_records`: `{payload['unlabeled_records']}`",
        '',
        '## BEIR Data',
        '',
        '| Dataset | Docs | Queries | Qrels |',
        '| --- | ---: | ---: | ---: |',
    ]
    for dataset, row in payload['datasets_manifest'].items():
        lines.append(
            f'| `{dataset}` | {row["documents"]} | '
            f'{row["queries"]} | {row["qrels"]} |'
        )
    lines.extend(
        [
            '',
            '## Latent Density',
            '',
            '| Dataset | Doc Unique Dims | Query Unique Dims | '
            'Doc Active Mean | Query Active Mean |',
            '| --- | ---: | ---: | ---: | ---: |',
        ]
    )
    for dataset, row in payload['density'].items():
        docs = row['documents']
        queries = row['queries']
        lines.append(
            f'| `{dataset}` | {docs["unique_dimensions"]} | '
            f'{queries["unique_dimensions"]} | '
            f'{docs["mean_active_dims"]:.2f} | '
            f'{queries["mean_active_dims"]:.2f} |'
        )
    unlabeled_density = payload.get('unlabeled_density')
    if unlabeled_density:
        lines.extend(
            [
                '',
                '## Unlabeled Latent Density',
                '',
                f"- `unique_dimensions`: "
                f"`{unlabeled_density['unique_dimensions']}`",
                f"- `mean_active_dims`: "
                f"`{unlabeled_density['mean_active_dims']:.2f}`",
            ]
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_root)
    started = time.perf_counter()
    datasets_manifest = prepare_beir_datasets(args)

    training_records: list[EmbeddingRecord] = []
    for dataset in args.datasets:
        training_records.extend(
            load_embedding_records(args.output_root / dataset / 'documents.jsonl')
        )

    unlabeled_path = args.output_root / args.teacher_run / 'unlabeled_records.jsonl'
    if (
        args.extra_unlabeled_jsonl
        and not args.rebuild_data
        and unlabeled_path.exists()
    ):
        unlabeled_records = load_embedding_records(unlabeled_path)
    else:
        unlabeled_records = load_unlabeled_jsonl(
            args.extra_unlabeled_jsonl,
            embedding_model=args.embedding_model,
            embedding_dim=args.embedding_dim,
            embedding_batch_size=args.embedding_batch_size,
            max_records=args.max_extra_unlabeled_docs,
            seed=args.seed,
        )
    if unlabeled_records:
        write_embedding_records(unlabeled_path, unlabeled_records)
    training_records.extend(unlabeled_records)
    train_metrics = train_or_load_shared_model(
        records=training_records,
        args=args,
    )
    unlabeled_density = encode_unlabeled_latents(
        records=unlabeled_records,
        args=args,
    )

    density = {
        dataset: encode_dataset_latents(dataset=dataset, args=args)
        for dataset in args.datasets
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'output_root': str(args.output_root),
        'datasets_dir': str(args.datasets_dir),
        'datasets': args.datasets,
        'teacher_run': args.teacher_run,
        'config': {
            'embedding_model': args.embedding_model,
            'embedding_dim': args.embedding_dim,
            'max_docs': args.max_docs,
            'max_queries': args.max_queries,
            'latent_dims': args.latent_dims,
            'active_dims': args.active_dims,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'seed': args.seed,
            'device': args.device,
            'extra_unlabeled_jsonl': [
                str(path)
                for path in args.extra_unlabeled_jsonl
            ],
            'max_extra_unlabeled_docs': args.max_extra_unlabeled_docs,
        },
        'datasets_manifest': datasets_manifest,
        'training_records': len(training_records),
        'unlabeled_records': len(unlabeled_records),
        'training_metrics': train_metrics,
        'density': density,
        'unlabeled_density': unlabeled_density,
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_root / args.teacher_run / 'manifest.json', payload)
    render_summary(payload, args.output_root / args.teacher_run / 'summary.md')
    print(f'wrote shared teacher -> {args.output_root / args.teacher_run}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
