from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import scripts.audit_m1918_public_data as audit
import scripts.prepare_m1918_rlhn_public_pilot as prepare


def write_fixture(data_dir: Path) -> dict[str, object]:
    rows = {
        'train': {
            'query_id': 'q1',
            'query': 'train query',
            'query_hash': prepare.text_hash('train query'),
            'subset': 'nq',
            'split': 'train',
            'positive_passages': [
                {'doc_id': 'd1', 'title': '', 'text': 'positive'},
            ],
            'negative_passages': [
                {'doc_id': 'd2', 'title': '', 'text': 'negative'},
            ],
        },
        'heldout': {
            'query_id': 'q2',
            'query': 'heldout query',
            'query_hash': prepare.text_hash('heldout query'),
            'subset': 'fever',
            'split': 'heldout',
            'positive_passages': [
                {'doc_id': 'd3', 'title': '', 'text': 'positive'},
            ],
            'negative_passages': [
                {'doc_id': 'd4', 'title': '', 'text': 'negative'},
            ],
        },
    }
    signatures: dict[str, dict[str, object]] = {}
    for split, row in rows.items():
        path = data_dir / f'{split}.jsonl'
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        signatures[split] = {
            'path': str(path),
            'size': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest: dict[str, object] = {
        'schema': audit.EXPECTED_SCHEMA,
        'dataset': {
            'id': 'fixture',
            'revision': 'fixed',
            'allowed_subsets': ['fever', 'nq'],
        },
        'split': {
            'seed': 1918,
            'heldout_fraction': 0.5,
            'cross_split_query_hash_overlap': 0,
        },
        'max_negatives': 15,
        'outputs': signatures,
        'split_counts': {'train': 1, 'heldout': 1},
        'subset_counts': {'fever': 1, 'nq': 1},
    }
    (data_dir / 'manifest.json').write_text(
        json.dumps(manifest),
        encoding='utf-8',
    )
    return manifest


def test_validate_passages_rejects_duplicate_doc_ids() -> None:
    passages = [
        {'doc_id': 'd1', 'text': 'first'},
        {'doc_id': 'd1', 'text': 'second'},
    ]
    with pytest.raises(ValueError, match='repeats d1'):
        audit.validate_passages(passages, 'passages', 4)


def test_audit_split_checks_hash_and_structure(tmp_path: Path) -> None:
    manifest = write_fixture(tmp_path)
    seen: set[str] = set()
    result = audit.audit_split(
        tmp_path / 'train.jsonl',
        'train',
        manifest,
        seen,
        log_every=0,
    )
    assert result['rows'] == 1
    assert result['subset_counts'] == {'nq': 1}


def test_audit_split_rejects_query_hash_mismatch(tmp_path: Path) -> None:
    manifest = write_fixture(tmp_path)
    path = tmp_path / 'train.jsonl'
    row = json.loads(path.read_text(encoding='utf-8'))
    row['query_hash'] = 'wrong'
    path.write_text(json.dumps(row) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='query hash mismatch'):
        audit.audit_split(path, 'train', manifest, set(), log_every=0)
