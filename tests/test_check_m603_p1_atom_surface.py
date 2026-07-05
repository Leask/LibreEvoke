import json
import subprocess
import sys
from pathlib import Path

from scripts.check_m603_p1_atom_surface import check_surface


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows),
        encoding='utf-8',
    )


def atom_row(row_id: str) -> dict:
    return {
        'atom_ids': [0, 3],
        'atom_impacts': [1.0, 0.25],
        'atom_sources': [1, 1],
        'id': row_id,
    }


def test_check_surface_ready_with_manifest_counts(tmp_path: Path) -> None:
    atom_root = tmp_path / 'atoms'
    row_counts = tmp_path / 'row_counts.json'
    row_counts.write_text(
        json.dumps({'demo': {'documents': 2, 'queries': 1}}),
        encoding='utf-8',
    )
    write_jsonl(
        atom_root / 'demo' / 'documents.p1_atoms.jsonl',
        [atom_row('d1'), atom_row('d2')],
    )
    write_jsonl(
        atom_root / 'demo' / 'queries.p1_atoms.jsonl',
        [atom_row('q1')],
    )

    payload = check_surface(type('Args', (), {
        'atom_root': atom_root,
        'datasets': 'demo',
        'fail_if_not_ready': False,
        'output_json': None,
        'pattern': '{dataset}/{split}.p1_atoms.jsonl',
        'row_counts_json': row_counts,
        'schema_sample_size': 3,
        'source_root': None,
        'splits': 'documents,queries',
    })())

    assert payload['ready'] is True
    assert [row['ready'] for row in payload['rows']] == [True, True]


def test_cli_fails_when_surface_is_not_ready(tmp_path: Path) -> None:
    atom_root = tmp_path / 'atoms'
    row_counts = tmp_path / 'row_counts.json'
    row_counts.write_text(
        json.dumps({'demo': {'documents': 2, 'queries': 1}}),
        encoding='utf-8',
    )
    write_jsonl(
        atom_root / 'demo' / 'documents.p1_atoms.jsonl',
        [atom_row('d1')],
    )
    write_jsonl(
        atom_root / 'demo' / 'queries.p1_atoms.jsonl',
        [{'atom_ids': [1], 'id': 'bad'}],
    )

    result = subprocess.run(
        [
            sys.executable,
            'scripts/check_m603_p1_atom_surface.py',
            '--atom-root',
            str(atom_root),
            '--datasets',
            'demo',
            '--row-counts-json',
            str(row_counts),
            '--fail-if-not-ready',
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload['ready'] is False
    doc_row = payload['rows'][0]
    query_row = payload['rows'][1]
    assert doc_row['actual_rows'] == 1
    assert doc_row['expected_rows'] == 2
    assert query_row['schema_errors']
