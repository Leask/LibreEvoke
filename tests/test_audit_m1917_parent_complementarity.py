from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'audit_m1917_parent_complementarity.py'
SPEC = importlib.util.spec_from_file_location('m1917_complementarity', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def trace(d1_rank: int | None, d2_rank: int | None) -> dict:
    return {
        'candidate_count': 1000,
        'query_id': 'q1',
        'relevant_docs': [
            {'doc_id': 'd1', 'grade': 1.0, 'rank': d1_rank},
            {'doc_id': 'd2', 'grade': 1.0, 'rank': d2_rank},
        ],
    }


def test_dense_and_sparse_unique_rescue_are_counted(tmp_path: Path) -> None:
    input_root = tmp_path / 'results'
    write_jsonl(
        input_root / 'fiqa' / 'p1' / 'relevance-trace.jsonl',
        [trace(1, None)],
    )
    write_jsonl(
        input_root / 'fiqa' / 'm1914' / 'relevance-trace.jsonl',
        [trace(1, None)],
    )
    write_jsonl(
        input_root / 'fiqa' / 'opensearch' / 'relevance-trace.jsonl',
        [trace(None, 1)],
    )
    dense_root = tmp_path / 'dense'
    write_jsonl(
        dense_root / 'fiqa' / 'dense_rankings.jsonl',
        [{'query_id': 'q1', 'doc_ids': ['d2']}],
    )
    row = MODULE.audit_dataset(
        'fiqa',
        input_root=input_root,
        dense_root=dense_root,
    )
    summary = MODULE.combine([row])
    assert summary['dense_teacher_gates']['p1']['dense_only'] == 1
    assert summary['dense_teacher_gates']['p1']['sparse_only'] == 1
    assert summary['dense_teacher_gates']['p1'][
        'pure_pplx_imitation_rejected'
    ] is True
