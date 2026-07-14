#!/usr/bin/env python3
"""Download and hash the pinned M1918 parent and teacher checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = 'm1918_model_artifacts_v1'
ARTIFACTS = (
    (
        'opensearch-project/opensearch-neural-sparse-encoding-v2-distill',
        '269e6638b2c4f648996691f6d751495285d8f330',
        'opensearch-sparse-v2-distill',
        'sparse_parent',
    ),
    (
        'ibm-granite/granite-embedding-30m-sparse',
        'ad82b1fd09541c998c8d45045d601c51fdb8a9b7',
        'granite-embedding-30m-sparse',
        'compact_parent',
    ),
    (
        'perplexity-ai/pplx-embed-v1-0.6B',
        '2c4d510dd4a732063c31a0f70193e35067b51fd8',
        'pplx-embed-v1-0.6B',
        'dense_teacher',
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def artifact_manifest(path: Path) -> dict[str, Any]:
    files = []
    for file_path in sorted(item for item in path.rglob('*') if item.is_file()):
        relative = file_path.relative_to(path)
        if relative.parts and relative.parts[0] == '.cache':
            continue
        files.append(
            {
                'path': str(relative),
                'size': file_path.stat().st_size,
                'sha256': sha256_file(file_path),
            }
        )
    return {
        'path': str(path.resolve()),
        'files': files,
        'total_size': sum(item['size'] for item in files),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(f'{path.suffix}.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / 'summary.json'
    if summary_path.is_file():
        print(f'[m1918-models] already complete: {summary_path}', flush=True)
        return

    from huggingface_hub import snapshot_download

    artifacts = []
    for repo_id, revision, directory, role in ARTIFACTS:
        output_path = args.output_dir / directory
        print(f'[m1918-models] downloading {repo_id}@{revision}', flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=output_path,
        )
        manifest = artifact_manifest(output_path)
        if not manifest['files'] or not manifest['total_size']:
            raise RuntimeError(f'empty model artifact: {repo_id}')
        artifacts.append(
            {
                'repo_id': repo_id,
                'revision': revision,
                'role': role,
                **manifest,
            }
        )
        print(
            f"[m1918-models] verified {repo_id} "
            f"bytes={manifest['total_size']}",
            flush=True,
        )

    payload = {
        'schema': SCHEMA,
        'artifacts': artifacts,
        'gate': {
            'all_artifacts_present': len(artifacts) == len(ARTIFACTS),
            'all_artifacts_nonempty': all(item['files'] for item in artifacts),
            'all_revisions_pinned': all(
                len(item['revision']) == 40 for item in artifacts
            ),
        },
    }
    payload['gate']['authorize_teacher_audit'] = all(payload['gate'].values())
    atomic_write_json(summary_path, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
