from __future__ import annotations

from scripts.prepare_m1918_rlhn_public_pilot import (
    clean_passages,
    prepare_row,
    split_name,
)


def passage(doc_id: str, text: str) -> dict[str, str]:
    return {'docid': doc_id, 'title': '', 'text': text}


def test_split_name_is_query_text_stable() -> None:
    first = split_name('  Dense   retrieval ', 1918, 0.1)
    second = split_name('dense retrieval', 1918, 0.1)
    assert first == second


def test_clean_passages_removes_duplicates_and_positives() -> None:
    result = clean_passages(
        [
            passage('positive', 'excluded'),
            passage('negative', 'kept'),
            passage('negative', 'duplicate'),
            passage('', 'missing id'),
        ],
        excluded_ids={'positive'},
        limit=1,
    )
    assert result == [{'doc_id': 'negative', 'title': '', 'text': 'kept'}]


def test_prepare_row_requires_positive_and_negative() -> None:
    row = {
        'query_id': 'q1',
        'query': 'what is retrieval?',
        'subset': 'nq',
        'positive_passages': [passage('d1', 'positive text')],
        'negative_passages': [
            passage('d1', 'positive duplicate'),
            passage('d2', 'negative text'),
        ],
    }
    result = prepare_row(row, 1918, 0.1, 15)
    assert result is not None
    assert result['positive_passages'][0]['doc_id'] == 'd1'
    assert result['negative_passages'][0]['doc_id'] == 'd2'
    assert result['split'] in {'train', 'heldout'}


def test_prepare_row_rejects_empty_candidate_side() -> None:
    row = {
        'query_id': 'q1',
        'query': 'query',
        'subset': 'fever',
        'positive_passages': [passage('d1', 'positive text')],
        'negative_passages': [],
    }
    assert prepare_row(row, 1918, 0.1, 15) is None
