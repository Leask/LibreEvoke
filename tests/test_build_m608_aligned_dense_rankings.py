import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path('scripts/build_m608_aligned_dense_rankings.py')


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def test_build_aligned_dense_rankings_orders_by_cosine(
    tmp_path: Path,
) -> None:
    atom_root = tmp_path / 'atoms'
    output_root = tmp_path / 'rankings'
    write_jsonl(
        atom_root / 'demo' / 'queries.p1_atoms.jsonl',
        [
            {'id': 'q-east', 'embedding': [10.0, 0.0]},
            {'id': 'q-north', 'embedding': [0.0, 5.0]},
        ],
    )
    write_jsonl(
        atom_root / 'demo' / 'documents.p1_atoms.jsonl',
        [
            {'id': 'd-east', 'embedding': [2.0, 0.0]},
            {'id': 'd-north', 'embedding': [0.0, 3.0]},
            {'id': 'd-west', 'embedding': [-1.0, 0.0]},
        ],
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--atom-root',
            str(atom_root),
            '--output-root',
            str(output_root),
            '--datasets',
            'demo',
            '--top-k',
            '2',
            '--doc-batch-size',
            '2',
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    rows = [
        json.loads(line)
        for line in (
            output_root / 'demo' / 'dense_rankings.jsonl'
        ).read_text(encoding='utf-8').splitlines()
    ]
    assert rows == [
        {'query_id': 'q-east', 'doc_ids': ['d-east', 'd-north']},
        {'query_id': 'q-north', 'doc_ids': ['d-north', 'd-east']},
    ]
    manifest = json.loads(
        (
            output_root / 'aligned_dense_rankings_manifest.json'
        ).read_text(encoding='utf-8'),
    )
    assert manifest['results'][0]['document_count'] == 3
    assert manifest['results'][0]['query_count'] == 2

