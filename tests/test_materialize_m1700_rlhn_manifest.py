from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'materialize_m1700_rlhn_manifest.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_rlhn_manifest', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def passage(docid: str, text: str, title: str = '') -> dict[str, str]:
    return {'docid': docid, 'text': text, 'title': title}


def test_passage_text_preserves_title() -> None:
    assert MODULE.passage_text(passage('1', 'body', 'title')) == 'title\nbody'
    assert MODULE.passage_text(passage('1', 'body')) == 'body'


def test_clean_candidate_row_removes_duplicates_and_overlap() -> None:
    row = {
        'query_id': 'q1',
        'query': 'question',
        'positive_passages': [passage('p1', 'positive')],
        'negative_passages': [
            passage('p1-copy', 'positive'),
            passage('eval', 'evaluation query'),
            passage('n1', 'negative one'),
            passage('n1-copy', 'negative one'),
            passage('n2', 'negative two'),
        ],
        'subset': 'msmarco_passage',
    }
    record, stats = MODULE.clean_candidate_row(
        row,
        evaluation_hashes={MODULE.text_hash('evaluation query')},
        negatives=2,
    )
    assert record is not None
    assert record['negative_doc_ids'] == ['n1', 'n2']
    assert stats['positive_duplicate_removed'] == 1
    assert stats['negative_overlap_removed'] == 1
    assert stats['duplicate_negative_removed'] == 1


def test_clean_candidate_row_rejects_evaluation_query() -> None:
    row = {
        'query_id': 'q1',
        'query': 'evaluation query',
        'positive_passages': [passage('p1', 'positive')],
        'negative_passages': [passage('n1', 'negative')],
        'subset': 'msmarco_passage',
    }
    record, stats = MODULE.clean_candidate_row(
        row,
        evaluation_hashes={MODULE.text_hash('evaluation query')},
        negatives=1,
    )
    assert record is None
    assert stats['query_overlap'] == 1
