from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'publish_m1972_compact_dense_pg',
    SCRIPTS / 'publish_m1972_compact_dense_pg.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_artifact(root: Path) -> None:
    root.mkdir()
    files = {
        'document_ids': ('document_ids.txt', b'd0\nd1\n', 2, 1),
        'document_codes': ('document_codes.u4.bin', b'\x12\x34', 2, 1),
        'document_scales': (
            'document_scales.f32.bin',
            np.asarray([1.0, 0.5], dtype='<f4').tobytes(),
            2,
            1,
        ),
        'query_ids': ('query_ids.txt', b'q0\n', 1, 1),
        'query_vectors': (
            'query_vectors.f32.bin',
            np.asarray([0.25, 0.75], dtype='<f4').tobytes(),
            1,
            2,
        ),
    }
    artifacts = {}
    for name, (filename, content, rows, width) in files.items():
        path = root / filename
        path.write_bytes(content)
        artifacts[name] = {
            'path': filename,
            'sha256': MODULE.sha256_file(path),
            'size': len(content),
            'rows': rows,
            'width': width,
        }
    (root / 'manifest.json').write_text(
        json.dumps({
            'schema': MODULE.ARTIFACT_SCHEMA,
            'dataset': 'toy',
            'dimensions': 2,
            'counts': {'documents': 2, 'queries': 1},
            'artifacts': artifacts,
        }),
        encoding='utf-8',
    )


def test_validate_artifact_checks_sizes_and_hashes(tmp_path: Path) -> None:
    artifact_dir = tmp_path / 'artifact'
    make_artifact(artifact_dir)
    artifact = MODULE.validate_artifact(artifact_dir, dataset='toy')
    assert artifact['document_ids'] == ('d0', 'd1')
    assert artifact['query_ids'] == ('q0',)
    assert artifact['code_bytes'] == 1
    assert list(MODULE.payload_rows(artifact)) == [
        ('d0', 1.0, b'\x12'),
        ('d1', 0.5, b'\x34'),
    ]


def test_validate_artifact_rejects_corrupt_payload(tmp_path: Path) -> None:
    artifact_dir = tmp_path / 'artifact'
    make_artifact(artifact_dir)
    (artifact_dir / 'document_codes.u4.bin').write_bytes(b'\x12')
    try:
        MODULE.validate_artifact(artifact_dir, dataset='toy')
    except ValueError as exc:
        assert 'size does not match' in str(exc)
    else:
        raise AssertionError('corrupt payload was accepted')
