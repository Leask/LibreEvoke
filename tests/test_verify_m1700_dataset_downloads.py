from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'verify_m1700_dataset_downloads.py'
SPEC = importlib.util.spec_from_file_location('m1700_downloads', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_verify_dataset_checks_lfs_hash_and_readme(tmp_path: Path) -> None:
    spec = MODULE.DatasetSpec(
        name='test',
        repo='org/data',
        revision='abc',
        expected_rows=1,
        expected_download_size=7,
        expected_parquet_files=1,
        required_card_fields=('query',),
    )
    data = tmp_path / 'data'
    data.mkdir()
    payload = b'parquet'
    (data / 'part.parquet').write_bytes(payload)
    (tmp_path / 'README.md').write_text('card\n', encoding='utf-8')
    tree = [
        {
            'path': 'data/part.parquet',
            'size': len(payload),
            'lfs': {
                'size': len(payload),
                'oid': hashlib.sha256(payload).hexdigest(),
            },
        }
    ]
    result = MODULE.verify_dataset(spec, tmp_path, tree, 'card\n')
    assert result['pass'] is True
    assert result['verified_bytes'] == len(payload)


def test_verify_dataset_rejects_corrupt_content(tmp_path: Path) -> None:
    spec = MODULE.DatasetSpec(
        name='test',
        repo='org/data',
        revision='abc',
        expected_rows=1,
        expected_download_size=3,
        expected_parquet_files=1,
        required_card_fields=('query',),
    )
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'part.parquet').write_bytes(b'bad')
    (tmp_path / 'README.md').write_text('card\n', encoding='utf-8')
    tree = [
        {
            'path': 'data/part.parquet',
            'size': 3,
            'lfs': {
                'size': 3,
                'oid': hashlib.sha256(b'good').hexdigest(),
            },
        }
    ]
    result = MODULE.verify_dataset(spec, tmp_path, tree, 'card\n')
    assert result['pass'] is False
    assert result['checks']['all_parquet_files_verified'] is False
