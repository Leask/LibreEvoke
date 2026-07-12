from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


pytest.importorskip('pyarrow')
SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'materialize_m1700_positive_pair_manifests.py'
SPEC = importlib.util.spec_from_file_location('m1700_manifests', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_source(path: Path) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    records = []
    for index in range(10):
        records.append(
            {
                'query_id': str(index),
                'query': f'Query {index}',
                'positive_passages': [
                    {'docid': f'd{index}', 'text': f'Document {index}'}
                ],
            }
        )
    table = arrow.Table.from_pylist(records)
    parquet.write_table(table, path)


def test_normalization_is_unicode_and_whitespace_stable() -> None:
    left = MODULE.text_hash('  CAFÉ\nquery ')
    right = MODULE.text_hash('cafe\u0301 query')
    assert left == right


def test_scan_is_disjoint_and_excludes_evaluation_query(
    tmp_path: Path,
) -> None:
    source = tmp_path / 'source.parquet'
    write_source(source)
    excluded = {MODULE.text_hash('Query 0')}
    records, stats = MODULE.scan_positive_pairs(
        [source],
        evaluation_hashes=excluded,
        capacity=5,
        seed=1700,
        batch_size=3,
    )
    assert len(records) == 5
    assert len({row['query_hash'] for row in records}) == 5
    assert not ({row['query_hash'] for row in records} & excluded)
    assert stats['source_rows'] == 10
    assert stats['excluded_query_overlap'] == 1


def test_first_positive_rejects_empty_values() -> None:
    assert MODULE.first_positive([]) is None
    assert MODULE.first_positive([{'text': ''}]) is None
    assert MODULE.first_positive([{'docid': 'a', 'text': 'ok'}]) == (
        'a',
        'ok',
    )
