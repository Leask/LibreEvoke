from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
MANIFEST = (
    ROOT
    / 'tests'
    / 'fixtures'
    / 'research'
    / 'ii42-m1520-ursi-baseline-manifest.json'
)
SCRIPTS = ROOT / 'scripts'
SCRIPT = SCRIPTS / 'verify_m1520_ursi_baseline_manifest.py'
SPEC = importlib.util.spec_from_file_location('m1520_manifest', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_committed_manifest_contract_is_portable() -> None:
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))

    assert payload['schema'] == MODULE.SCHEMA
    assert payload['product_contract']['dense_runtime'] is False
    assert payload['data_policy']['qrels_usage'] == (
        'evaluation_only_after_artifact_lock'
    )
    assert len(payload['frozen_artifacts']) >= 11
    paths = [artifact['path'] for artifact in payload['frozen_artifacts']]
    assert len(paths) == len(set(paths))
    for artifact in payload['frozen_artifacts']:
        assert len(artifact['sha256']) == 64
        assert artifact['size'] > 0


def test_verifier_checks_hashes_and_sizes(tmp_path: Path) -> None:
    artifact = tmp_path / 'artifact.json'
    artifact.write_text('{"ok":true}\n', encoding='utf-8')
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps(
            {
                'schema': MODULE.SCHEMA,
                'frozen_artifacts': [
                    {
                        'path': 'artifact.json',
                        'role': 'test',
                        'sha256': digest,
                        'size': artifact.stat().st_size,
                    }
                ],
            }
        ),
        encoding='utf-8',
    )

    result = MODULE.verify_manifest(manifest, tmp_path)

    assert result['verified'] is True
    assert result['artifacts'][0]['sha256'] == digest


def test_verifier_rejects_mismatch(tmp_path: Path) -> None:
    artifact = tmp_path / 'artifact.json'
    artifact.write_text('{}', encoding='utf-8')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps(
            {
                'schema': MODULE.SCHEMA,
                'frozen_artifacts': [
                    {
                        'path': 'artifact.json',
                        'role': 'test',
                        'sha256': '0' * 64,
                        'size': artifact.stat().st_size,
                    }
                ],
            }
        ),
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        MODULE.verify_manifest(manifest, tmp_path)
