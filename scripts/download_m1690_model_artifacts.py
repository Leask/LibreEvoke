#!/usr/bin/env python3
"""Download and hash the pinned M1690 model artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = 'm1690_model_artifacts_v1'
ARTIFACTS = (
    (
        'opensearch-project/opensearch-neural-sparse-encoding-v2-distill',
        '269e6638b2c4f648996691f6d751495285d8f330',
        'sparse-v2-distill',
    ),
    (
        'opensearch-project/opensearch-neural-sparse-encoding-v1',
        '708f7e68f4aada15c2d59144a5187c521da6d8db',
        'sparse-v1',
    ),
    (
        'Alibaba-NLP/gte-large-en-v1.5',
        '104333d6af6f97649377c2afbde10a7704870c7b',
        'gte-large-en-v1.5',
    ),
    (
        'Alibaba-NLP/new-impl',
        '40ced75c3017eb27626c9d4ea981bde21a2662f4',
        'gte-new-impl',
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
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


def main() -> None:
    args = parse_args()
    summary_path = args.output_dir / 'summary.json'
    if summary_path.exists():
        print(f'[m1690-models] already complete: {summary_path}', flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    artifacts = []
    for repo_id, revision, directory in ARTIFACTS:
        output_path = args.output_dir / directory
        print(f'[m1690-models] downloading {repo_id}@{revision}', flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=output_path,
        )
        manifest = artifact_manifest(output_path)
        artifacts.append(
            {
                'repo_id': repo_id,
                'revision': revision,
                **manifest,
            }
        )
        print(
            f"[m1690-models] verified {repo_id} bytes={manifest['total_size']}",
            flush=True,
        )

    payload = {
        'schema': SCHEMA,
        'artifacts': artifacts,
        'gate': {
            'all_artifacts_present': len(artifacts) == len(ARTIFACTS),
            'all_artifacts_nonempty': all(item['files'] for item in artifacts),
        },
    }
    payload['gate']['authorize_teacher_canary'] = all(
        payload['gate'].values()
    )
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(f'[m1690-models] wrote {summary_path}', flush=True)


if __name__ == '__main__':
    main()
