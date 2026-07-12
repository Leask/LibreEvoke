#!/usr/bin/env python3
"""Verify downloaded M1700 dataset files against pinned Hub LFS objects."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from audit_m1700_positive_curriculum_metadata import (
    DatasetSpec,
    SPECS,
    dataset_urls,
    fetch_json,
    fetch_text,
)


SCHEMA = 'm1700_dataset_download_verification_v1'
DIRECTORIES = {
    'broad_weak_pairs': 'nomic-embed-pretrain-lite-dfea3879',
    'curated_hard_negatives': 'rlhn-680K-d5323fad',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=float, default=30.0)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_dataset(
    spec: DatasetSpec,
    directory: Path,
    tree: Sequence[Mapping[str, Any]],
    expected_card: str,
) -> dict[str, Any]:
    parquet = [
        item for item in tree
        if str(item.get('path', '')).endswith('.parquet')
    ]
    files = []
    for item in parquet:
        relative = Path(str(item['path']))
        path = directory / relative
        expected_size = int(item.get('size') or 0)
        lfs = item.get('lfs')
        expected_sha256 = (
            str(lfs.get('oid'))
            if isinstance(lfs, Mapping) and lfs.get('oid')
            else None
        )
        exists = path.is_file()
        observed_size = path.stat().st_size if exists else None
        observed_sha256 = sha256_file(path) if exists else None
        files.append(
            {
                'path': str(relative),
                'expected_size': expected_size,
                'observed_size': observed_size,
                'expected_sha256': expected_sha256,
                'observed_sha256': observed_sha256,
                'pass': (
                    exists
                    and observed_size == expected_size
                    and observed_sha256 == expected_sha256
                ),
            }
        )
    card_path = directory / 'README.md'
    card_identity = (
        card_path.is_file()
        and card_path.read_text(encoding='utf-8') == expected_card
    )
    checks = {
        'directory_exists': directory.is_dir(),
        'parquet_file_count': len(files) == spec.expected_parquet_files,
        'all_parquet_files_verified': all(item['pass'] for item in files),
        'readme_identity': card_identity,
    }
    return {
        'dataset': spec.name,
        'directory': str(directory.resolve()),
        'checks': checks,
        'files': files,
        'verified_bytes': sum(
            int(item['observed_size'] or 0) for item in files
        ),
        'pass': all(checks.values()),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1700 Dataset Download Verification',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Dataset | Files | Verified bytes | Pass |',
        '| --- | ---: | ---: | --- |',
    ]
    for result in payload['datasets']:
        lines.append(
            f"| {result['dataset']} | {len(result['files'])} | "
            f"{result['verified_bytes']} | "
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
            verify_dataset(
                spec,
                args.data_root / DIRECTORIES[spec.name],
                fetch_json(urls['tree'], args.timeout_seconds),
                fetch_text(urls['card'], args.timeout_seconds),
            )
        )
    passed = all(result['pass'] for result in results)
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_s0_manifest_and_leakage_audit'
            if passed else 'stop_on_download_verification'
        ),
        'datasets': results,
        'gate': {
            'downloads_verified': passed,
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
