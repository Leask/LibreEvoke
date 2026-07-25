from pathlib import Path

import pytest

from scripts.test_onnxruntime_smoke import extension_control_root


def test_extension_control_root_accepts_share_directory(
    tmp_path: Path,
) -> None:
    extension_dir = tmp_path / 'extension'
    extension_dir.mkdir()
    (extension_dir / 'ii42.control').write_text(
        "default_version = '0.2.0'\n",
        encoding='utf-8',
    )

    assert extension_control_root(tmp_path) == tmp_path.resolve()


def test_extension_control_root_accepts_extension_directory(
    tmp_path: Path,
) -> None:
    extension_dir = tmp_path / 'extension'
    extension_dir.mkdir()
    (extension_dir / 'ii42.control').write_text(
        "default_version = '0.2.0'\n",
        encoding='utf-8',
    )

    assert extension_control_root(extension_dir) == tmp_path.resolve()


def test_extension_control_root_rejects_missing_control(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match='ii42.control'):
        extension_control_root(tmp_path)
