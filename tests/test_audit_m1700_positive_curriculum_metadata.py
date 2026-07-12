from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1700_positive_curriculum_metadata.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_metadata', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def card(rows: int, size: int, fields: tuple[str, ...]) -> str:
    names = '\n'.join(f'  - name: {field}' for field in fields)
    return (
        '---\n'
        'dataset_info:\n'
        '  features:\n'
        f'{names}\n'
        '  splits:\n'
        '  - name: train\n'
        f'    num_examples: {rows}\n'
        f'  download_size: {size}\n'
        '---\n'
    )


def test_audit_dataset_accepts_exact_pinned_surface() -> None:
    spec = MODULE.DatasetSpec(
        name='test',
        repo='org/data',
        revision='abc',
        expected_rows=10,
        expected_download_size=30,
        expected_parquet_files=2,
        required_card_fields=('query', 'positive_passages'),
    )
    tree = [
        {
            'path': 'data/a.parquet',
            'size': 10,
            'lfs': {'size': 10, 'oid': 'one'},
        },
        {
            'path': 'data/b.parquet',
            'size': 20,
            'lfs': {'size': 20, 'oid': 'two'},
        },
    ]
    result = MODULE.audit_dataset(
        spec,
        {'id': 'org/data', 'sha': 'abc'},
        tree,
        card(10, 30, spec.required_card_fields),
    )
    assert result['pass'] is True
    assert all(result['checks'].values())


def test_audit_dataset_rejects_row_or_revision_drift() -> None:
    spec = MODULE.DatasetSpec(
        name='test',
        repo='org/data',
        revision='abc',
        expected_rows=10,
        expected_download_size=10,
        expected_parquet_files=1,
        required_card_fields=('query',),
    )
    tree = [
        {
            'path': 'data/a.parquet',
            'size': 10,
            'lfs': {'size': 10, 'oid': 'one'},
        }
    ]
    result = MODULE.audit_dataset(
        replace(spec),
        {'id': 'org/data', 'sha': 'drift'},
        tree,
        card(9, 10, spec.required_card_fields),
    )
    assert result['pass'] is False
    assert result['checks']['revision_identity'] is False
    assert result['checks']['row_count'] is False


def test_dataset_urls_pin_every_remote_surface() -> None:
    urls = MODULE.dataset_urls(MODULE.SPECS[0])
    revision = MODULE.SPECS[0].revision
    assert all(revision in url for url in urls.values())
