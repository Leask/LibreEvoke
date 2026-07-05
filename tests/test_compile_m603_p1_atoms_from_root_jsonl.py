import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.research_sae_m549u_encode_jsonl import (
    l2_normalize,
    signed_coordinate_product_atoms,
)


SCRIPT = Path('scripts/compile_m603_p1_atoms_from_root_jsonl.py')


def test_compile_root_embedding_to_product_atoms(tmp_path: Path) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    root = [0.25, -0.5, 0.0, 0.125]
    source.write_text(
        json.dumps({
            'embedding': root,
            'id': 'q1',
            'metadata': {'dataset': 'demo'},
            'text': 'demo query',
        }) + '\n',
        encoding='utf-8',
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--input',
            str(source),
            '--output',
            str(output),
            '--tail-identity-dims',
            '4',
            '--product-atom-active-dims',
            '3',
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    row = json.loads(output.read_text(encoding='utf-8'))
    normalized = l2_normalize(np.asarray([root], dtype=np.float32))[0]
    atom_ids, atom_weights, atom_sources = signed_coordinate_product_atoms(
        normalized,
        active_dims=3,
        scale=1.0,
        source=1,
    )
    assert row['id'] == 'q1'
    assert row['atom_ids'] == atom_ids
    np.testing.assert_allclose(row['atom_impacts'], atom_weights)
    assert row['atom_sources'] == atom_sources
    assert row['metadata']['m549u']['root_source'] == (
        'precomputed_jsonl_embedding'
    )


def test_compile_root_embedding_line_range_and_resume(tmp_path: Path) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    source.write_text(
        '\n'.join([
            json.dumps({'embedding': [1, 0], 'id': 'q1', 'text': 'one'}),
            json.dumps({'embedding': [0, 1], 'id': 'q2', 'text': 'two'}),
            json.dumps({'embedding': [-1, 0], 'id': 'q3', 'text': 'three'}),
        ]) + '\n',
        encoding='utf-8',
    )

    first = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--input',
            str(source),
            '--output',
            str(output),
            '--line-start',
            '2',
            '--line-end',
            '3',
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    second = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--input',
            str(source),
            '--output',
            str(output),
            '--line-start',
            '2',
            '--line-end',
            '3',
            '--resume',
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    rows = [
        json.loads(line)
        for line in output.read_text(encoding='utf-8').splitlines()
    ]
    assert [row['id'] for row in rows] == ['q2', 'q3']
    assert json.loads(second.stdout)['skipped'] == 2
