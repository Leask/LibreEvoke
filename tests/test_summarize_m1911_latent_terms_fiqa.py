from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_m1911_latent_terms_fiqa.py"
SPEC = importlib.util.spec_from_file_location("m1911_summary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_mean_std() -> None:
    rows = [
        {source_key: 1.0 for _label, source_key in MODULE.METRICS},
        {source_key: 3.0 for _label, source_key in MODULE.METRICS},
    ]
    result = MODULE.mean_std(rows)
    assert result["Recall@100"]["mean"] == 2.0
    assert result["Recall@100"]["std"] > 0.0


def test_prepare_staging_restarts_owned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "summary"
    staging = tmp_path / "summary.partial"
    staging.mkdir()
    (staging / "partial.json").write_text(
        json.dumps(
            {
                "schema": MODULE.PARTIAL_SCHEMA,
                "target": str(output_dir.resolve()),
            }
        ),
        encoding="utf-8",
    )
    discard = staging / "discard.txt"
    discard.write_text("partial output", encoding="utf-8")

    actual = MODULE.prepare_staging(output_dir)

    assert actual == staging
    assert not discard.exists()
    marker = json.loads((staging / "partial.json").read_text(encoding="utf-8"))
    assert marker["schema"] == MODULE.PARTIAL_SCHEMA


def test_prepare_staging_rejects_unowned_partial(tmp_path: Path) -> None:
    output_dir = tmp_path / "summary"
    staging = tmp_path / "summary.partial"
    staging.mkdir()
    (staging / "unrelated.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unowned"):
        MODULE.prepare_staging(output_dir)

    assert (staging / "unrelated.txt").read_text(encoding="utf-8") == "keep"
