#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bm25v_segment_format as segment_format


MANIFEST_NAME = 'bm25v_manifest.json'
SEGMENT_SUFFIX = '.bm25vseg'
TEMP_SUFFIX = '.tmp'
VALID_CRASH_STAGES = {
    'after_segment_tmp',
    'after_segment_publish',
    'after_manifest_tmp',
}


@dataclass(frozen=True)
class GenerationManifest:
    generation_id: int
    segment_file: str
    segment: dict[str, Any]
    created_at_unix: float

    def to_dict(self) -> dict[str, Any]:
        return {
            'created_at_unix': self.created_at_unix,
            'generation_id': self.generation_id,
            'segment': self.segment,
            'segment_file': self.segment_file,
        }


def manifest_path(root: Path) -> Path:
    return root / MANIFEST_NAME


def segment_file_name(generation_id: int) -> str:
    return f'generation-{generation_id:020d}{SEGMENT_SUFFIX}'


def fsync_file(path: Path) -> None:
    with path.open('rb') as handle:
        os.fsync(handle.fileno())


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    tmp_path = path.with_name(f'{path.name}.{uuid.uuid4().hex}{TEMP_SUFFIX}')
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    fsync_file(tmp_path)
    return tmp_path


def load_manifest(root: Path) -> GenerationManifest | None:
    path = manifest_path(root)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    return GenerationManifest(
        generation_id=int(payload['generation_id']),
        segment_file=str(payload['segment_file']),
        segment=dict(payload['segment']),
        created_at_unix=float(payload['created_at_unix']),
    )


def validate_manifest(root: Path, manifest: GenerationManifest) -> None:
    segment_path = root / manifest.segment_file
    header = segment_format.read_segment_header(segment_path)
    summary = segment_format.segment_summary(header)
    if manifest.generation_id != header.generation_id:
        raise ValueError('manifest generation id does not match segment')
    if manifest.segment != summary:
        raise ValueError('manifest segment summary does not match segment')


def recover_store(root: Path) -> GenerationManifest | None:
    root.mkdir(parents=True, exist_ok=True)
    for path in root.iterdir():
        if path.name.endswith(TEMP_SUFFIX):
            path.unlink()

    manifest = load_manifest(root)
    if manifest is None:
        return None
    validate_manifest(root, manifest)
    active_file = manifest.segment_file
    for path in root.glob(f'*{SEGMENT_SUFFIX}'):
        if path.name != active_file:
            path.unlink()
    return manifest


def publish_generation(
    root: Path,
    generation: Any,
    *,
    crash_at: str | None = None,
) -> GenerationManifest:
    if crash_at is not None and crash_at not in VALID_CRASH_STAGES:
        raise ValueError(f'unknown crash stage: {crash_at}')

    root.mkdir(parents=True, exist_ok=True)
    header = segment_format.build_generation_header(generation)
    final_segment = root / segment_file_name(header.generation_id)
    tmp_segment = root / (
        f'{final_segment.name}.{uuid.uuid4().hex}{TEMP_SUFFIX}'
    )
    segment_format.write_generation_segment(generation, tmp_segment)
    fsync_file(tmp_segment)
    if crash_at == 'after_segment_tmp':
        raise RuntimeError('simulated crash after segment tmp')

    os.replace(tmp_segment, final_segment)
    fsync_dir(root)
    if crash_at == 'after_segment_publish':
        raise RuntimeError('simulated crash after segment publish')

    summary = segment_format.segment_summary(
        segment_format.read_segment_header(final_segment)
    )
    manifest = GenerationManifest(
        generation_id=header.generation_id,
        segment_file=final_segment.name,
        segment=summary,
        created_at_unix=time.time(),
    )
    final_manifest = manifest_path(root)
    tmp_manifest = atomic_write_json(final_manifest, manifest.to_dict())
    if crash_at == 'after_manifest_tmp':
        raise RuntimeError('simulated crash after manifest tmp')

    os.replace(tmp_manifest, final_manifest)
    fsync_dir(root)
    recover_store(root)
    return manifest
