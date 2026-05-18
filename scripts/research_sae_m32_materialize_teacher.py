#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_common import (
    EmbeddingRecord,
    encode_latents,
    ensure_dir,
    latent_density_report,
    load_embedding_records,
    load_sae_model,
    write_embedding_records,
    write_json,
    write_latent_records,
)
from research_sae_export_embeddings import (
    DEFAULT_SNOWFLAKE_MODEL,
    load_sentence_transformer,
)
from research_sae_m29_query_ranking_train import DEFAULT_DATASETS
from research_sae_text_atom_train import DEFAULT_DATA_ROOT


DEFAULT_SPLIT_ROOT = Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_m32_splits'
DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_m32_teacher'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Materialize M32 split artifacts with embeddings/latents.',
    )
    parser.add_argument('--split-root', type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--artifacts', nargs='+', default=['m32-train-20k-q300'])
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--shared-model-dir',
        type=Path,
        default=DEFAULT_DATA_ROOT / 'shared_sae_8192_64' / 'model',
    )
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--embedding-model', default=DEFAULT_SNOWFLAKE_MODEL)
    parser.add_argument('--embedding-dim', type=int, default=768)
    parser.add_argument('--embedding-batch-size', type=int, default=16)
    parser.add_argument('--latent-batch-size', type=int, default=256)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--rebuild-embeddings', action='store_true')
    parser.add_argument('--rebuild-latents', action='store_true')
    return parser.parse_args()


def load_text_records(path: Path) -> list[EmbeddingRecord]:
    records = load_embedding_records(path)
    return [
        EmbeddingRecord(
            record_id=record.record_id,
            text=record.text,
            embedding=[],
            relevant_ids=record.relevant_ids,
            metadata=record.metadata,
        )
        for record in records
    ]


def has_embeddings(path: Path, expected_dim: int) -> bool:
    if not path.exists():
        return False
    records = load_embedding_records(path)
    return bool(records) and all(len(row.embedding) == expected_dim for row in records)


def embed_records(
    *,
    model: Any,
    records: Sequence[EmbeddingRecord],
    query: bool,
    output_dim: int,
    batch_size: int,
) -> list[EmbeddingRecord]:
    if hasattr(model, 'max_seq_length'):
        current = int(getattr(model, 'max_seq_length') or 512)
        model.max_seq_length = min(current, 512)
    texts = [record.text[:12000] for record in records]
    values = [f'query: {text}' for text in texts] if query else texts
    embeddings = model.encode(
        values,
        batch_size=batch_size,
        normalize_embeddings=False,
        show_progress_bar=True,
    )
    vectors = np.asarray(embeddings, dtype=np.float32)
    if output_dim <= 0 or output_dim > vectors.shape[1]:
        raise ValueError(
            f'output_dim must be between 1 and {vectors.shape[1]}: '
            f'{output_dim}'
        )
    vectors = vectors[:, :output_dim]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    vectors = vectors / norms
    return [
        EmbeddingRecord(
            record_id=record.record_id,
            text=record.text,
            embedding=[float(value) for value in vector],
            relevant_ids=record.relevant_ids,
            metadata=record.metadata,
        )
        for record, vector in zip(records, vectors)
    ]


def materialize_embeddings(
    *,
    model: Any,
    source_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[EmbeddingRecord], list[EmbeddingRecord]]:
    docs_out = output_dir / 'documents.jsonl'
    queries_out = output_dir / 'queries.jsonl'
    if (
        not args.rebuild_embeddings
        and has_embeddings(docs_out, args.embedding_dim)
        and has_embeddings(queries_out, args.embedding_dim)
    ):
        return load_embedding_records(docs_out), load_embedding_records(queries_out)

    docs = load_text_records(source_dir / 'documents.jsonl')
    queries = load_text_records(source_dir / 'queries.jsonl')
    print(
        f'embed docs={len(docs)} queries={len(queries)} -> {output_dir}',
        flush=True,
    )
    doc_records = embed_records(
        model=model,
        records=docs,
        query=False,
        output_dim=args.embedding_dim,
        batch_size=args.embedding_batch_size,
    )
    query_records = embed_records(
        model=model,
        records=queries,
        query=True,
        output_dim=args.embedding_dim,
        batch_size=args.embedding_batch_size,
    )
    ensure_dir(output_dir)
    write_embedding_records(docs_out, doc_records)
    write_embedding_records(queries_out, query_records)
    for filename in ('quality_qrels.json', 'qrels.jsonl', 'manifest.json'):
        source = source_dir / filename
        if source.exists():
            shutil.copy2(source, output_dir / filename)
    return doc_records, query_records


def materialize_latents(
    *,
    sae_model: Any,
    output_dir: Path,
    docs: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    args: argparse.Namespace,
) -> dict[str, Any]:
    run_dir = output_dir / args.teacher_run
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
    print(f'encode latents -> {run_dir}', flush=True)
    doc_latents = encode_latents(
        docs,
        sae_model,
        batch_size=args.latent_batch_size,
        normalize='l2',
        device=args.device,
    )
    query_latents = encode_latents(
        queries,
        sae_model,
        batch_size=args.latent_batch_size,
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


def materialize_dataset(
    *,
    artifact: str,
    dataset: str,
    embedding_model: Any,
    sae_model: Any,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    source_dir = args.split_root / artifact / dataset
    if not (source_dir / 'documents.jsonl').exists():
        return None
    output_dir = args.output_root / artifact / dataset
    started = time.perf_counter()
    docs, queries = materialize_embeddings(
        model=embedding_model,
        source_dir=source_dir,
        output_dir=output_dir,
        args=args,
    )
    density = materialize_latents(
        sae_model=sae_model,
        output_dir=output_dir,
        docs=docs,
        queries=queries,
        args=args,
    )
    manifest = {
        'artifact': artifact,
        'dataset': dataset,
        'source_dir': str(source_dir),
        'output_dir': str(output_dir),
        'teacher_run': args.teacher_run,
        'documents': len(docs),
        'queries': len(queries),
        'density': density,
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(output_dir / 'm32_teacher_manifest.json', manifest)
    return manifest


def render_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# M32 Teacher Materialization',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `split_root`: `{payload['split_root']}`",
        f"- `output_root`: `{payload['output_root']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        '',
        '| Artifact | Dataset | Docs | Queries | Seconds |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    for artifact, datasets in payload['results'].items():
        for dataset, row in datasets.items():
            if row is None:
                continue
            lines.append(
                f'| `{artifact}` | `{dataset}` | {row["documents"]} | '
                f'{row["queries"]} | {row["elapsed_seconds"]:.2f} |'
            )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_root)
    started = time.perf_counter()
    embedding_model = load_sentence_transformer(args.embedding_model)
    sae_model = load_sae_model(args.shared_model_dir, device=args.device)
    results = {
        artifact: {
            dataset: materialize_dataset(
                artifact=artifact,
                dataset=dataset,
                embedding_model=embedding_model,
                sae_model=sae_model,
                args=args,
            )
            for dataset in args.datasets
        }
        for artifact in args.artifacts
    }
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'split_root': str(args.split_root),
        'output_root': str(args.output_root),
        'artifacts': args.artifacts,
        'datasets': args.datasets,
        'teacher_run': args.teacher_run,
        'shared_model_dir': str(args.shared_model_dir),
        'embedding_model': args.embedding_model,
        'embedding_dim': args.embedding_dim,
        'results': results,
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_root / 'm32_teacher_materialization_manifest.json', payload)
    render_summary(payload, args.output_root / 'summary.md')
    print(f'wrote M32 teacher materialization -> {args.output_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
