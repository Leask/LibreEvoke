#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


BASE_URL = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip'

OFFICIAL_ORDER = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Download and audit local official BEIR dataset cache.',
    )
    parser.add_argument(
        '--root',
        type=Path,
        default=Path('/home/huoju/leask/data/beir_official'),
    )
    parser.add_argument('--datasets', nargs='+', default=OFFICIAL_ORDER)
    parser.add_argument('--force-download', action='store_true')
    parser.add_argument('--keep-zip', action='store_true')
    parser.add_argument('--manifest-name', default='beir_official_download_manifest.json')
    return parser.parse_args()


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding='utf-8') as handle:
        return sum(1 for _ in handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def download_with_stdlib(url: str, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + '.part')
    if tmp.exists():
        tmp.unlink()
    with urllib.request.urlopen(url) as response:
        with tmp.open('wb') as handle:
            shutil.copyfileobj(response, handle)
    tmp.rename(path)


def download_zip(dataset: str, zip_path: Path, *, force: bool) -> None:
    if zip_path.exists() and not force:
        return
    url = BASE_URL.format(dataset)
    aria2c = shutil.which('aria2c')
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if aria2c:
        subprocess.run(
            [
                aria2c,
                '--allow-overwrite=true' if force else '--allow-overwrite=false',
                '--auto-file-renaming=false',
                '--continue=true',
                '--file-allocation=none',
                '--max-connection-per-server=16',
                '--min-split-size=16M',
                '--split=16',
                '--summary-interval=10',
                '--dir',
                str(zip_path.parent),
                '--out',
                zip_path.name,
                url,
            ],
            check=True,
        )
        return
    download_with_stdlib(url, zip_path)


def unzip_dataset(zip_path: Path, root: Path) -> None:
    with zipfile.ZipFile(zip_path, 'r') as archive:
        archive.extractall(root)


def clean_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    tags = value.get('tags')
    if tags is None:
        return {}
    return {'tags': tags}


def merge_cqadupstack(data_path: Path) -> None:
    corpus_path = data_path / 'corpus.jsonl'
    queries_path = data_path / 'queries.jsonl'
    qrels_path = data_path / 'qrels' / 'test.tsv'
    corpus_files = sorted(data_path.glob('*/corpus.jsonl'))
    query_files = sorted(data_path.glob('*/queries.jsonl'))
    qrel_files = sorted(data_path.glob('*/qrels/test.tsv'))
    if (
        not corpus_files
        and not query_files
        and not qrel_files
        and corpus_path.exists()
        and queries_path.exists()
        and qrels_path.exists()
    ):
        return
    if not corpus_files or not query_files or not qrel_files:
        return

    with corpus_path.open('w', encoding='utf-8') as handle:
        for file in corpus_files:
            corpus_name = file.parent.name
            with file.open(encoding='utf-8') as src:
                for line in src:
                    row = json.loads(line)
                    output = {
                        '_id': f'{corpus_name}_{row["_id"]}',
                        'metadata': clean_metadata(row.get('metadata')),
                        'text': row.get('text', ''),
                        'title': row.get('title', ''),
                    }
                    handle.write(json.dumps(output, ensure_ascii=True, sort_keys=True) + '\n')

    with queries_path.open('w', encoding='utf-8') as handle:
        for file in query_files:
            corpus_name = file.parent.name
            with file.open(encoding='utf-8') as src:
                for line in src:
                    row = json.loads(line)
                    output = {
                        '_id': f'{corpus_name}_{row["_id"]}',
                        'metadata': clean_metadata(row.get('metadata')),
                        'text': row.get('text', ''),
                    }
                    handle.write(json.dumps(output, ensure_ascii=True, sort_keys=True) + '\n')

    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    with qrels_path.open('w', encoding='utf-8') as handle:
        handle.write('query-id\tcorpus-id\tscore\n')
        for file in qrel_files:
            corpus_name = file.parent.parent.name
            with file.open(encoding='utf-8') as src:
                next(src, None)
                for line in src:
                    qid, cid, score = line.rstrip('\n').split('\t')
                    handle.write(f'{corpus_name}_{qid}\t{corpus_name}_{cid}\t{score}\n')


def audit_dataset(root: Path, dataset: str) -> dict[str, Any]:
    data_path = root / dataset
    qrel_dir = data_path / 'qrels'
    qrel_files = sorted(qrel_dir.glob('*.tsv')) if qrel_dir.is_dir() else []
    return {
        'corpus_exists': (data_path / 'corpus.jsonl').is_file(),
        'corpus_rows': count_lines(data_path / 'corpus.jsonl'),
        'dataset': dataset,
        'path': str(data_path),
        'queries_exists': (data_path / 'queries.jsonl').is_file(),
        'queries_rows': count_lines(data_path / 'queries.jsonl'),
        'qrels': {
            path.name: max(0, count_lines(path) - 1)
            for path in qrel_files
        },
        'ready': (
            (data_path / 'corpus.jsonl').is_file()
            and (data_path / 'queries.jsonl').is_file()
            and bool(qrel_files)
        ),
    }


def write_do_not_delete(root: Path, manifest_path: Path, datasets: list[str]) -> None:
    lines = [
        '# BEIR Official Source Data: Do Not Delete',
        '',
        'This directory contains official BEIR source corpora, queries, and qrels',
        'used by II-42 QA/Q1/Q2/Qa retrieval experiments.',
        '',
        f'Root: {root}',
        f'Manifest: {manifest_path}',
        f'Generated/updated: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}',
        '',
        'Datasets:',
        *[f'- {dataset}' for dataset in datasets],
        '',
        'Do not delete this directory unless all dependent candidate roots,',
        'embedding roots, training checkpoints, and experiment reports are',
        'intentionally retired or known to be reproducible from this manifest.',
        '',
    ]
    (root / 'SOURCE_DATA_DO_NOT_DELETE.md').write_text('\n'.join(lines), encoding='utf-8')
    (root / '.SOURCE_DATA_DO_NOT_DELETE').write_text(
        time.strftime('%Y-%m-%dT%H:%M:%SZ\n', time.gmtime()),
        encoding='utf-8',
    )
    for dataset in datasets:
        dataset_root = root / dataset
        if not dataset_root.exists():
            continue
        dataset_lines = [
            f'# BEIR Official Source Data: {dataset}',
            '',
            'This directory contains official BEIR source data used by II-42',
            'training/evaluation data generation.',
            '',
            f'Dataset: {dataset}',
            f'Root: {dataset_root}',
            f'Parent manifest: {manifest_path}',
            f'Generated/updated: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}',
            '',
            'Do not delete this dataset directory unless all dependent embedded',
            'roots, candidate roots, checkpoints, reports, and manifests are',
            'intentionally retired or known to be reproducible.',
            '',
        ]
        (dataset_root / 'SOURCE_DATA_DO_NOT_DELETE.md').write_text(
            '\n'.join(dataset_lines),
            encoding='utf-8',
        )
        (dataset_root / '.SOURCE_DATA_DO_NOT_DELETE').write_text(
            time.strftime('%Y-%m-%dT%H:%M:%SZ\n', time.gmtime()),
            encoding='utf-8',
        )


def main() -> int:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    datasets = [str(item) for item in args.datasets]
    results: dict[str, Any] = {}
    for dataset in datasets:
        if dataset not in OFFICIAL_ORDER:
            raise ValueError(f'unknown BEIR dataset: {dataset}')
        data_path = args.root / dataset
        zip_path = args.root / f'{dataset}.zip'
        before = audit_dataset(args.root, dataset)
        if not before['ready'] or args.force_download:
            print(f'[beir_download] downloading {dataset}', flush=True)
            download_zip(dataset, zip_path, force=args.force_download)
            print(f'[beir_download] extracting {dataset}', flush=True)
            unzip_dataset(zip_path, args.root)
        if dataset == 'cqadupstack':
            print('[beir_download] merging cqadupstack', flush=True)
            merge_cqadupstack(data_path)
        after = audit_dataset(args.root, dataset)
        results[dataset] = {
            'after': after,
            'before': before,
            'zip_exists': zip_path.exists(),
            'zip_path': str(zip_path),
        }
        if zip_path.exists() and not args.keep_zip:
            zip_path.unlink()
        if not after['ready']:
            raise RuntimeError(f'dataset not ready after download: {dataset}: {after}')
        print(
            json.dumps(
                {
                    'dataset': dataset,
                    'corpus_rows': after['corpus_rows'],
                    'queries_rows': after['queries_rows'],
                    'qrels': after['qrels'],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    manifest = {
        'base_url': BASE_URL,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': results,
        'root': str(args.root),
    }
    manifest_path = args.root / args.manifest_name
    write_json(manifest_path, manifest)
    write_do_not_delete(args.root, manifest_path, datasets)
    print(json.dumps({'manifest': str(manifest_path), 'datasets': datasets}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
