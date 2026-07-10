from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from audit_m1518_df_flops_saved_postings import (  # noqa: E402
    audit_saved_postings,
)


def test_saved_posting_audit_detects_df_mechanism(tmp_path: Path) -> None:
    documents = tmp_path / 'documents.jsonl'
    rows = [{'dimensions': [0], 'weights': [2.0]} for _ in range(20)]
    rows[0] = {'dimensions': [0, 1], 'weights': [2.0, 1.0]}
    rows[1] = {'dimensions': [0, 2], 'weights': [2.0, 1.0]}
    documents.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')

    payload = audit_saved_postings(
        documents,
        width=4,
        alpha=0.10,
        beta=10.0,
    )

    assert payload['documents'] == 20
    assert payload['active_dimensions'] == 3
    assert payload['max_df_ratio'] == 1.0
    assert payload['high_df_dimension_count'] == 1
    assert payload['mechanism_pass'] is True


def test_saved_posting_audit_rejects_duplicate_dimensions(
    tmp_path: Path,
) -> None:
    documents = tmp_path / 'documents.jsonl'
    documents.write_text(
        json.dumps({'dimensions': [1, 1], 'weights': [1.0, 2.0]}) + '\n'
    )

    with pytest.raises(ValueError, match='duplicate dimension'):
        audit_saved_postings(
            documents,
            width=4,
            alpha=0.10,
            beta=10.0,
        )
