from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts import bump_extension_version


def test_empty_upgrade_requires_explicit_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        'argv',
        ['bump_extension_version.py', '--version', '0.1.2'],
    )

    with pytest.raises(RuntimeError, match='--sql-unchanged'):
        bump_extension_version.main()


def test_bump_copies_install_sql_and_adds_upgrade(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    control = tmp_path / 'ii42.control'
    sql_dir = tmp_path / 'sql'
    sql_dir.mkdir()
    control.write_text(
        "default_version = '0.1.2'\n",
        encoding='utf-8',
    )
    current_sql = sql_dir / 'ii42--0.1.2.sql'
    current_sql.write_text('-- current install\n', encoding='utf-8')
    monkeypatch.setattr(bump_extension_version, 'repo_root', lambda: tmp_path)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'bump_extension_version.py',
            '--version',
            '0.1.3',
            '--sql-unchanged',
        ],
    )

    assert bump_extension_version.main() == 0

    assert current_sql.exists()
    assert (sql_dir / 'ii42--0.1.3.sql').read_text(
        encoding='utf-8',
    ) == '-- current install\n'
    assert (sql_dir / 'ii42--0.1.2--0.1.3.sql').read_text(
        encoding='utf-8',
    ) == (
        '-- ii42 0.1.2 -> 0.1.3\n'
        '-- No SQL catalog changes in this release.\n'
    )
    assert "default_version = '0.1.3'" in control.read_text(
        encoding='utf-8',
    )
