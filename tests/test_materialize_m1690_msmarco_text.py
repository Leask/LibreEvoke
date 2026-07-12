from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'materialize_m1690_msmarco_text.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_materialize', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_transform_str_repairs_latin1_mojibake() -> None:
    assert MODULE.transform_str('cafÃ©') == 'café'
    assert MODULE.transform_str('already valid') == 'already valid'
    assert MODULE.transform_str('中文') == '中文'


def test_build_materialized_record_preserves_candidate_order() -> None:
    row = MODULE.SourceRow(
        source_index=7,
        query_id='q1',
        document_ids=('d2', 'd1'),
        scores=(2.0, 1.0),
    )

    result = MODULE.build_materialized_record(
        row,
        {'q1': 'query text'},
        {'d1': 'first text', 'd2': 'second text'},
    )

    assert result == {
        'source_index': 7,
        'query_id': 'q1',
        'query': 'query text',
        'doc_ids': ['d2', 'd1'],
        'docs': ['second text', 'first text'],
        'scores': [2.0, 1.0],
    }
