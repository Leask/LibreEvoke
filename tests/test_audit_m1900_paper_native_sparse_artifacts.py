from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'audit_m1900_paper_native_sparse_artifacts.py'
SPEC = importlib.util.spec_from_file_location('m1900_artifact_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_hash_and_license_detection(tmp_path: Path) -> None:
    payload = tmp_path / 'payload'
    payload.write_bytes(b'paper-native')
    assert MODULE.sha256(payload) == (
        '8352b9c78367bafcfd5aed6aaab5d203a5e98e27e07fa488738542043b457757'
    )
    assert MODULE.find_license(tmp_path) is None
    (tmp_path / 'LICENSE').write_text('test', encoding='utf-8')
    assert MODULE.find_license(tmp_path) == 'LICENSE'


def test_git_revision_reads_exact_head(tmp_path: Path) -> None:
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    subprocess.run(
        ['git', '-C', str(tmp_path), 'config', 'user.email', 'test@example.com'],
        check=True,
    )
    subprocess.run(
        ['git', '-C', str(tmp_path), 'config', 'user.name', 'Test'],
        check=True,
    )
    (tmp_path / 'file').write_text('content', encoding='utf-8')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'file'], check=True)
    subprocess.run(
        ['git', '-C', str(tmp_path), 'commit', '-qm', 'test'],
        check=True,
    )
    expected = subprocess.run(
        ['git', '-C', str(tmp_path), 'rev-parse', 'HEAD'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert MODULE.git_revision(tmp_path) == expected


def test_route_matrix_keeps_product_and_research_roles_separate() -> None:
    routes = {route.name: route for route in MODULE.ROUTES}
    assert routes['OpenSearch sparse v2'].explicit_license == 'Apache-2.0'
    assert routes['SPLADE-v3'].checkpoint == 'naver/splade-v3'
    assert routes['SPLADE-v3'].explicit_license == 'CC-BY-NC-SA-4.0'
    assert (
        routes['OpenSearch sparse doc v3 GTE'].role
        == 'product_quality_control_seen_beir_rows'
    )
    assert routes['SAE-SPLADE'].checkpoint is None
    assert routes['SAE-SPLADE'].role == 'paired_mechanism_candidate'
    assert routes['Latent Terms'].checkpoint is None
