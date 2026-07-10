#!/usr/bin/env python3
"""Adapt local official BEIR data to the SSR evaluation layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    return parser.parse_args()


def parse_datasets(values: list[str]) -> dict[str, Path]:
    datasets: dict[str, Path] = {}
    for value in values:
        slug, separator, path = value.partition('=')
        if not separator or not slug or not path:
            raise ValueError(f'dataset must be slug=path: {value!r}')
        datasets[slug] = Path(path)
    return datasets


def load_qrels(path: Path) -> list[tuple[str, str, int]]:
    result: list[tuple[str, str, int]] = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            parts = line.rstrip('\n').split('\t')
            if not parts or parts[0] in {'query-id', 'qid'}:
                continue
            if len(parts) == 3:
                query_id, document_id, relevance = parts
            elif len(parts) == 4:
                query_id, _, document_id, relevance = parts
            else:
                raise ValueError(f'invalid qrels row: {line!r}')
            score = int(relevance)
            if score > 0:
                result.append((query_id, document_id, score))
    return result


def load_queries(path: Path, selected_ids: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            query_id = str(row['_id'])
            if query_id in selected_ids:
                result[query_id] = str(row['text']).replace('\t', ' ')
    return result


def corpus_text(row: dict) -> str:
    title = str(row.get('title') or '').strip()
    body = str(row.get('text') or '').strip()
    return ' '.join(part for part in (title, body) if part).replace(
        '\n',
        ' ',
    )


def prepare_corpus(source: Path, output: Path) -> dict[str, int | str]:
    temporary = output.with_suffix(output.suffix + '.tmp')
    digest = hashlib.sha256()
    documents = 0
    with source.open(encoding='utf-8') as input_stream:
        with temporary.open('w', encoding='utf-8') as output_stream:
            for line in input_stream:
                row = json.loads(line)
                encoded = (
                    json.dumps(
                        {
                            '_id': str(row['_id']),
                            'text': corpus_text(row),
                        },
                        sort_keys=True,
                    )
                    + '\n'
                ).encode()
                output_stream.write(encoded.decode())
                digest.update(encoded)
                documents += 1
    os.replace(temporary, output)
    return {
        'documents': documents,
        'prepared_size': output.stat().st_size,
        'prepared_sha256': digest.hexdigest(),
    }


def prepare_dataset(slug: str, source: Path, output_root: Path) -> dict:
    corpus = source / 'corpus.jsonl'
    queries_path = source / 'queries.jsonl'
    qrels_path = source / 'qrels' / 'test.tsv'
    for path in (corpus, queries_path, qrels_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    qrels = load_qrels(qrels_path)
    query_ids = {query_id for query_id, _, _ in qrels}
    queries = load_queries(queries_path, query_ids)
    missing = query_ids - set(queries)
    if missing:
        raise RuntimeError(f'{slug}: missing {len(missing)} qrel queries')

    output = output_root / slug
    output.mkdir(parents=True, exist_ok=True)
    corpus_output = output / 'corpus.jsonl'
    if corpus_output.is_symlink():
        corpus_output.unlink()
    corpus_manifest = prepare_corpus(corpus, corpus_output)

    query_output = output / 'queries' / 'test.tsv'
    query_output.parent.mkdir(parents=True, exist_ok=True)
    with query_output.open('w', encoding='utf-8') as stream:
        for query_id in sorted(queries):
            stream.write(f'{query_id}\t{queries[query_id]}\n')

    qrels_output = output / 'qrels' / 'test.tsv'
    qrels_output.parent.mkdir(parents=True, exist_ok=True)
    with qrels_output.open('w', encoding='utf-8') as stream:
        for query_id, document_id, relevance in sorted(qrels):
            stream.write(
                f'{query_id}\t0\t{document_id}\t{relevance}\n'
            )

    return {
        'slug': slug,
        'source': str(source.resolve()),
        'corpus_path': str(corpus.resolve()),
        'corpus_size': corpus.stat().st_size,
        **corpus_manifest,
        'queries': len(queries),
        'qrel_pairs': len(qrels),
    }


def main() -> None:
    args = parse_args()
    datasets = parse_datasets(args.dataset)
    rows = [
        prepare_dataset(slug, source, args.output_root)
        for slug, source in datasets.items()
    ]
    manifest = {
        'schema_version': 1,
        'experiment': 'M1513-S2-official-eval',
        'datasets': rows,
    }
    manifest_path = args.output_root / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
