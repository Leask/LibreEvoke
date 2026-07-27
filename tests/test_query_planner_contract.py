from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_top_k_query_functions_use_bounded_row_estimates() -> None:
    sql = (
        REPO_ROOT / 'sql' / 'ii42--0.2.0.sql'
    ).read_text(encoding='utf-8')

    function_names = (
        'ii42_query_ids',
        'ii42_query_tokens',
        'ii42_field_aware_query_tokens',
        'ii42_field_aware_query',
        'ii42_query',
        'ii42_search',
    )

    for function_name in function_names:
        start = sql.index(f'CREATE FUNCTION {function_name}(')
        end = sql.find('\nCREATE FUNCTION ', start + 1)
        if end < 0:
            end = len(sql)
        assert 'ROWS 100' in sql[start:end]
