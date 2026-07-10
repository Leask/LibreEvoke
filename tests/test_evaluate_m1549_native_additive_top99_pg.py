from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'evaluate_m1549_native_additive_top99_pg.py'
SPEC = importlib.util.spec_from_file_location('m1549_top99', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rename_policy_records_top99_identity() -> None:
    dataset = {
        'variants': {
            'dense': {},
            'additive_head95_bm25': {'quality': {}},
        }
    }

    result = MODULE.rename_policy(dataset)

    assert 'additive_head95_bm25' not in result['variants']
    assert 'additive_head99_bm25' in result['variants']


class FakeConnection:
    def execute(self, *_args: object, **_kwargs: object) -> None:
        return None


def test_evaluate_dataset_batches_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    queries = [
        {'query_id': 'q1', 'text': 'one', 'embedding': '[1,0]'},
        {'query_id': 'q2', 'text': 'two', 'embedding': '[0,1]'},
    ]
    monkeypatch.setattr(
        MODULE,
        'fetch_dataset_info',
        lambda *_args, **_kwargs: {
            'table_name': 'docs_test',
            'vector_probes': 4,
        },
    )
    monkeypatch.setattr(
        MODULE,
        'load_queries',
        lambda *_args, **_kwargs: queries,
    )
    monkeypatch.setattr(
        MODULE,
        'load_qrels',
        lambda *_args, **_kwargs: {
            'q1': {'d1': 1.0},
            'q2': {'d2': 1.0},
        },
    )

    def fake_bm25(*_args: object, **_kwargs: object) -> list[str]:
        calls.append('bm25')
        return ['d3', 'd1']

    def fake_dense(*_args: object, **_kwargs: object) -> list[str]:
        calls.append('dense')
        return ['d1', 'd2']

    monkeypatch.setattr(MODULE, 'query_bm25', fake_bm25)
    monkeypatch.setattr(MODULE, 'query_dense', fake_dense)

    result = MODULE.evaluate_dataset(
        FakeConnection(),
        schema='test',
        dataset='test',
        dense_k=2,
        lexical_reserve=1,
        preserve_top_k=1,
        limit_queries=0,
        progress_every=0,
    )

    assert calls == ['bm25', 'bm25', 'dense', 'dense']
    assert result['queries'] == 2
    assert set(result['variants']) == {
        'dense',
        'bm25',
        'additive_append',
        'additive_head99_bm25',
    }
