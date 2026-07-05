from scripts.evaluate_ii42_beir15_native_baselines import (
    filter_queries,
)
from scripts.evaluate_ii42_beir15_native_baselines import (
    read_query_ids as read_baseline_query_ids,
)
from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.evaluate_p1_native_atoms_pg import filter_query_atoms
from scripts.evaluate_p1_native_atoms_pg import read_query_ids as read_p1_query_ids


def test_baseline_query_filter_reads_comments_and_keeps_ids(tmp_path) -> None:
    query_ids_path = tmp_path / 'query_ids.txt'
    query_ids_path.write_text('# comment\nq2\n\nq3\n', encoding='utf-8')
    queries = [
        {'query_id': 'q1'},
        {'query_id': 'q2'},
        {'query_id': 'q3'},
    ]

    filtered = filter_queries(
        queries,
        query_ids=read_baseline_query_ids(query_ids_path),
    )

    assert [query['query_id'] for query in filtered] == ['q2', 'q3']


def test_p1_query_filter_keeps_matching_atom_queries(tmp_path) -> None:
    query_ids_path = tmp_path / 'query_ids.txt'
    query_ids_path.write_text('q2\n', encoding='utf-8')
    queries = [
        QueryAtoms(
            query_id='q1',
            text='one',
            atom_ids=[1],
            atom_impacts=[1.0],
        ),
        QueryAtoms(
            query_id='q2',
            text='two',
            atom_ids=[2],
            atom_impacts=[1.0],
        ),
    ]

    filtered = filter_query_atoms(
        queries,
        query_ids=read_p1_query_ids(query_ids_path),
    )

    assert [query.query_id for query in filtered] == ['q2']
