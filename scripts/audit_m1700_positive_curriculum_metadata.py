#!/usr/bin/env python3
"""Audit pinned Hugging Face metadata for the M1700 curriculum."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from urllib.request import Request, urlopen


SCHEMA = 'm1700_positive_curriculum_metadata_v1'
USER_AGENT = 'ii42-m1700-metadata-audit/1.0'


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    repo: str
    revision: str
    expected_rows: int
    expected_download_size: int
    expected_parquet_files: int
    required_card_fields: tuple[str, ...]


SPECS = (
    DatasetSpec(
        name='broad_weak_pairs',
        repo='utahnlp/nomic-embed-pretrain-lite',
        revision='dfea387946f33796beee9b71caef61e091cfa2bf',
        expected_rows=9_259_451,
        expected_download_size=13_478_134_157,
        expected_parquet_files=46,
        required_card_fields=(
            'query_id',
            'query',
            'positive_passages',
            'negative_passages',
        ),
    ),
    DatasetSpec(
        name='curated_hard_negatives',
        repo='rlhn/rlhn-680K',
        revision='d5323fad7aea636e633be28722ad15aafa6cbd54',
        expected_rows=648_766,
        expected_download_size=6_447_294_919,
        expected_parquet_files=11,
        required_card_fields=(
            'query_id',
            'query',
            'positive_passages',
            'negative_passages',
            'subset',
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=float, default=30.0)
    return parser.parse_args()


def fetch(url: str, timeout: float) -> bytes:
    request = Request(url, headers={'User-Agent': USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_json(url: str, timeout: float) -> Any:
    return json.loads(fetch(url, timeout).decode('utf-8'))


def fetch_text(url: str, timeout: float) -> str:
    return fetch(url, timeout).decode('utf-8')


def card_integer(card: str, field: str) -> int:
    match = re.search(rf'^\s*{re.escape(field)}:\s*(\d+)\s*$', card, re.M)
    if match is None:
        raise ValueError(f'missing card integer: {field}')
    return int(match.group(1))


def audit_dataset(
    spec: DatasetSpec,
    metadata: Mapping[str, Any],
    tree: Sequence[Mapping[str, Any]],
    card: str,
) -> dict[str, Any]:
    parquet = [
        item for item in tree
        if str(item.get('path', '')).endswith('.parquet')
    ]
    parquet_size = sum(int(item.get('size') or 0) for item in parquet)
    lfs_complete = all(
        isinstance(item.get('lfs'), Mapping)
        and int(item['lfs'].get('size') or 0) == int(item.get('size') or 0)
        and bool(item['lfs'].get('oid'))
        for item in parquet
    )
    card_rows = card_integer(card, 'num_examples')
    card_download_size = card_integer(card, 'download_size')
    checks = {
        'repository_identity': metadata.get('id') == spec.repo,
        'revision_identity': metadata.get('sha') == spec.revision,
        'row_count': card_rows == spec.expected_rows,
        'card_download_size': (
            card_download_size == spec.expected_download_size
        ),
        'tree_download_size': (
            parquet_size == spec.expected_download_size
        ),
        'parquet_file_count': (
            len(parquet) == spec.expected_parquet_files
        ),
        'lfs_metadata_complete': lfs_complete,
        'required_card_fields': all(
            re.search(rf'^\s*- name:\s*{re.escape(field)}\s*$', card, re.M)
            for field in spec.required_card_fields
        ),
    }
    return {
        'spec': asdict(spec),
        'observed': {
            'repository': metadata.get('id'),
            'revision': metadata.get('sha'),
            'last_modified': metadata.get('lastModified'),
            'rows': card_rows,
            'card_download_size': card_download_size,
            'tree_download_size': parquet_size,
            'parquet_file_count': len(parquet),
            'parquet_files': [
                {
                    'path': item.get('path'),
                    'size': item.get('size'),
                    'lfs_oid': (
                        item.get('lfs', {}).get('oid')
                        if isinstance(item.get('lfs'), Mapping)
                        else None
                    ),
                }
                for item in parquet
            ],
        },
        'checks': checks,
        'pass': all(checks.values()),
    }


def dataset_urls(spec: DatasetSpec) -> dict[str, str]:
    prefix = f'https://huggingface.co/api/datasets/{spec.repo}'
    return {
        'metadata': f'{prefix}/revision/{spec.revision}',
        'tree': (
            f'{prefix}/tree/{spec.revision}'
            '?recursive=true&expand=true&limit=100'
        ),
        'card': (
            f'https://huggingface.co/datasets/{spec.repo}/raw/'
            f'{spec.revision}/README.md'
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Positive Curriculum Metadata Audit',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Dataset | Revision | Rows | Download bytes | Shards | Pass |',
        '| --- | --- | ---: | ---: | ---: | --- |',
    ]
    for result in payload['datasets']:
        observed = result['observed']
        lines.append(
            f"| {result['spec']['name']} | `{observed['revision']}` | "
            f"{observed['rows']} | {observed['tree_download_size']} | "
            f"{observed['parquet_file_count']} | "
            f"{'yes' if result['pass'] else 'no'} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    results = []
    for spec in SPECS:
        urls = dataset_urls(spec)
        results.append(
            audit_dataset(
                spec,
                fetch_json(urls['metadata'], args.timeout_seconds),
                fetch_json(urls['tree'], args.timeout_seconds),
                fetch_text(urls['card'], args.timeout_seconds),
            )
        )
    passed = all(result['pass'] for result in results)
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_s0_data_materialization'
            if passed else 'stop_before_data_materialization'
        ),
        'datasets': results,
        'gate': {
            'metadata_complete': passed,
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
