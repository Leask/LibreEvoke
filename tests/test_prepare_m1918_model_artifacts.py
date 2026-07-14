from __future__ import annotations

import hashlib
from pathlib import Path

import scripts.prepare_m1918_model_artifacts as models


def test_artifact_revisions_are_pinned() -> None:
    assert len(models.ARTIFACTS) == 3
    assert all(len(revision) == 40 for _, revision, _, _ in models.ARTIFACTS)
    assert {role for _, _, _, role in models.ARTIFACTS} == {
        'sparse_parent',
        'compact_parent',
        'dense_teacher',
    }


def test_artifact_manifest_hashes_files(tmp_path: Path) -> None:
    (tmp_path / 'config.json').write_text('{}\n', encoding='utf-8')
    (tmp_path / '.cache').mkdir()
    (tmp_path / '.cache' / 'ignored').write_text('x', encoding='utf-8')
    manifest = models.artifact_manifest(tmp_path)
    assert manifest['total_size'] == 3
    assert manifest['files'] == [
        {
            'path': 'config.json',
            'size': 3,
            'sha256': hashlib.sha256(b'{}\n').hexdigest(),
        }
    ]
