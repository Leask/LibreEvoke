from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'evaluate_m1812_citadel_full_corpus_beir.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1812_eval', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_load_rows_preserves_ids_text_and_embeddings(tmp_path: Path) -> None:
    path = tmp_path / 'rows.jsonl'
    path.write_text(
        json.dumps({'id': 'a', 'text': 'alpha', 'embedding': [1, 0]})
        + '\n'
        + json.dumps({'id': 'b', 'text': 'beta', 'embedding': [0, 1]})
        + '\n',
        encoding='utf-8',
    )
    rows = MODULE.load_rows(path)
    assert rows.ids == ('a', 'b')
    assert rows.texts == ('alpha', 'beta')
    assert rows.embeddings.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_dense_rankings_use_cosine_similarity() -> None:
    queries = MODULE.TextRows(
        ('q',),
        ('query',),
        np.asarray([[2.0, 0.0]], dtype=np.float32),
    )
    documents = MODULE.TextRows(
        ('d0', 'd1'),
        ('zero', 'one'),
        np.asarray([[1.0, 0.0], [0.0, 3.0]], dtype=np.float32),
    )
    assert MODULE.dense_rankings(queries, documents) == [[0, 1]]


def test_evaluate_rankings_uses_candidate_set_for_upper_bound() -> None:
    queries = MODULE.TextRows(
        ('q',),
        ('query',),
        np.asarray([[1.0]], dtype=np.float32),
    )
    documents = MODULE.TextRows(
        ('d0', 'd1'),
        ('zero', 'one'),
        np.asarray([[1.0], [1.0]], dtype=np.float32),
    )
    metrics, _rows = MODULE.evaluate_rankings(
        [[0]],
        [{0, 1}],
        queries=queries,
        documents=documents,
        qrels={'q': {'d1': 1.0}},
    )
    assert metrics['recall_at_100'] == 0.0
    assert metrics['touched_upper_bound'] == 1.0
