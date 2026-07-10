#!/usr/bin/env python3
"""Verify frozen M1520 baseline artifacts against their manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = 'm1520_ursi_baseline_manifest_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest: Path, root: Path) -> dict[str, Any]:
    payload = json.loads(manifest.read_text(encoding='utf-8'))
    if payload.get('schema') != SCHEMA:
        raise ValueError(f'{manifest}: unexpected schema')
    artifacts = payload.get('frozen_artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f'{manifest}: frozen_artifacts must not be empty')
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for artifact in artifacts:
        relative = str(artifact['path'])
        if relative in seen:
            raise ValueError(f'{manifest}: duplicate artifact {relative}')
        seen.add(relative)
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_size = path.stat().st_size
        actual_hash = sha256(path)
        expected_size = int(artifact['size'])
        expected_hash = str(artifact['sha256'])
        if actual_size != expected_size:
            raise ValueError(
                f'{path}: size {actual_size} != {expected_size}'
            )
        if actual_hash != expected_hash:
            raise ValueError(f'{path}: SHA-256 mismatch')
        rows.append(
            {
                'path': relative,
                'role': str(artifact['role']),
                'sha256': actual_hash,
                'size': actual_size,
            }
        )
    return {
        'schema': SCHEMA,
        'manifest': str(manifest.resolve()),
        'root': str(root.resolve()),
        'artifacts': rows,
        'verified': True,
    }


def main() -> None:
    args = parse_args()
    result = verify_manifest(args.manifest, args.root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
