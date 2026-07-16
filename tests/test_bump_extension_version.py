from __future__ import annotations

import sys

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
