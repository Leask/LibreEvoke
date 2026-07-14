from argparse import Namespace
import json
from pathlib import Path

import pytest

from scripts.prepare_m1918_exact_baseline_source import run


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def test_run_preserves_id_text_and_order(tmp_path: Path) -> None:
    documents = tmp_path / 'documents-source.jsonl'
    queries = tmp_path / 'queries-source.jsonl'
    qrels = tmp_path / 'qrels.json'
    write_jsonl(
        documents,
        [
            {'id': 'd2', 'text': 'second', 'embedding': [1.0]},
            {'id': 'd1', 'text': 'first', 'metadata': {'unused': True}},
        ],
    )
    write_jsonl(queries, [{'id': 'q1', 'text': 'question'}])
    qrels.write_text('{}\n', encoding='utf-8')
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    (baseline / 'manifest.json').write_text(
        json.dumps({
            'dataset': 'fiqa',
            'source_documents': {'path': str(documents)},
            'source_queries': {'path': str(queries)},
            'source_qrels': {'path': str(qrels)},
        }),
        encoding='utf-8',
    )
    output = tmp_path / 'output'
    payload = run(Namespace(
        dataset='fiqa',
        baseline_surface=baseline,
        output_dir=output,
    ))

    rows = [
        json.loads(line)
        for line in (output / 'documents.jsonl').read_text().splitlines()
    ]
    assert [row['id'] for row in rows] == ['d2', 'd1']
    assert [row['text'] for row in rows] == ['second', 'first']
    assert all('embedding' not in row for row in rows)
    assert payload['document_count'] == 2


def test_run_refuses_existing_output(tmp_path: Path) -> None:
    output = tmp_path / 'output'
    output.mkdir()

    with pytest.raises(FileExistsError):
        run(Namespace(
            dataset='fiqa',
            baseline_surface=tmp_path,
            output_dir=output,
        ))
