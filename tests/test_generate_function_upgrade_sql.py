import re
from pathlib import Path

import pytest

from scripts.generate_function_upgrade_sql import (
    render_upgrade,
    split_statements,
)


def test_split_statements_ignores_function_body_semicolons() -> None:
    text = """
CREATE FUNCTION sample()
RETURNS integer
LANGUAGE plpgsql
AS $body$
BEGIN
    RETURN 1;
END;
$body$;
COMMENT ON FUNCTION sample() IS 'sample; function';
"""

    statements = split_statements(text)

    assert len(statements) == 2
    assert 'RETURN 1;' in statements[0]
    assert statements[1].startswith('COMMENT ON FUNCTION')


def test_render_upgrade_selects_function_catalog_only(
    tmp_path: Path,
) -> None:
    install_sql = tmp_path / 'ii42.sql'
    install_sql.write_text(
        """
CREATE TYPE ignored_type AS (value integer);
CREATE FUNCTION sample(value integer)
RETURNS integer
AS 'MODULE_PATHNAME', 'sample'
LANGUAGE C STRICT;
COMMENT ON FUNCTION sample(integer) IS 'sample';
CREATE TABLE ignored_table(value integer);
REVOKE EXECUTE ON FUNCTION sample(integer) FROM PUBLIC;
-- A direct C entrypoint must not be public.
REVOKE EXECUTE ON FUNCTION sample(integer) FROM PUBLIC;
/* Nested /* catalog */ guard. */
REVOKE EXECUTE ON FUNCTION
sample(integer) FROM PUBLIC;
GRANT SELECT ON TABLE ignored_table TO PUBLIC;
""",
        encoding='utf-8',
    )

    rendered = render_upgrade(install_sql, '0.1.2', '0.2.0')

    assert 'CREATE OR REPLACE FUNCTION sample' in rendered
    assert 'COMMENT ON FUNCTION sample(integer)' in rendered
    assert len(
        re.findall(
            r'REVOKE\s+EXECUTE\s+ON\s+FUNCTION\s+sample\(integer\)',
            rendered,
        )
    ) == 3
    assert 'CREATE TYPE' not in rendered
    assert 'CREATE TABLE' not in rendered
    assert 'GRANT SELECT' not in rendered


def test_split_statements_rejects_unterminated_dollar_quote() -> None:
    with pytest.raises(ValueError, match='unterminated'):
        split_statements('CREATE FUNCTION sample() AS $$ SELECT 1;')
