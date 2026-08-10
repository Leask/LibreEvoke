from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def current_sql() -> str:
    control = (REPO_ROOT / 'ii42.control').read_text(encoding='utf-8')
    version = control.split("default_version = '", 1)[1].split("'", 1)[0]
    return (REPO_ROOT / 'sql' / f'ii42--{version}.sql').read_text(
        encoding='utf-8'
    )


def test_top_k_query_functions_use_bounded_row_estimates() -> None:
    sql = current_sql()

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
