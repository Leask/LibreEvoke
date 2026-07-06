import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path('scripts').resolve()))

from scripts.research_sae_m549u_encode_jsonl import (
    l2_normalize,
    signed_coordinate_product_atoms,
)
from scripts.research_sae_m551_dream_lite_posting import (
    DreamLitePostingEncoder,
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


def test_compile_root_identity_support_mode_is_explicit(tmp_path: Path) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    root = [0.2, -0.6, 0.1, 0.0, 0.3]
    source.write_text(
        json.dumps({
            'embedding': root,
            'id': 'd1',
            'text': 'demo document',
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
            '--support-mode',
            'root_identity',
            '--product-atom-active-dims',
            '4',
            '--atom-namespace',
            'p1p2_dense_root_signed_coordinate_v1',
            '--semantic-source-name',
            'p1p2_dense_root_identity',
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
        active_dims=4,
        scale=1.0,
        source=1,
    )
    assert row['atom_ids'] == atom_ids
    np.testing.assert_allclose(row['atom_impacts'], atom_weights)
    assert row['atom_sources'] == atom_sources
    assert row['atom_metadata']['namespace'] == (
        'p1p2_dense_root_signed_coordinate_v1'
    )
    assert row['atom_metadata']['source_name'] == 'p1p2_dense_root_identity'
    assert row['metadata']['m549u']['support_mode'] == (
        'root_identity_from_precomputed_root'
    )
    assert row['metadata']['m549u']['transform'] == 'root_identity'


def test_root_identity_rejects_compiler_checkpoint(tmp_path: Path) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    checkpoint = tmp_path / 'compiler.pt'
    source.write_text(
        json.dumps({'embedding': [1.0, 0.0], 'id': 'd1'}) + '\n',
        encoding='utf-8',
    )
    checkpoint.write_bytes(b'not a torch checkpoint')

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--input',
            str(source),
            '--output',
            str(output),
            '--support-mode',
            'root_identity',
            '--compiler-checkpoint',
            str(checkpoint),
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert 'root_identity cannot use a compiler' in result.stderr


def test_signed_dot_query_dual_emits_both_signs(tmp_path: Path) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    root = [3.0, -4.0, 0.0]
    source.write_text(
        json.dumps({
            'embedding': root,
            'id': 'q1',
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
            '--support-mode',
            'root_identity',
            '--product-atom-active-dims',
            '2',
            '--atom-emission-mode',
            'signed_dot_query_dual',
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    row = json.loads(output.read_text(encoding='utf-8'))
    assert row['atom_ids'] == [2, 3, 0, 1]
    np.testing.assert_allclose(row['atom_impacts'], [-0.8, 0.8, 0.6, -0.6])
    assert row['atom_metadata']['emission_mode'] == 'signed_dot_query_dual'


def test_compile_dream_lite_query_projection_checkpoint(
    tmp_path: Path,
) -> None:
    source = tmp_path / 'roots.jsonl'
    output = tmp_path / 'atoms.jsonl'
    checkpoint = tmp_path / 'dream_lite.pt'
    root = [3.0, -4.0, 0.0, 1.0]
    source.write_text(
        json.dumps({
            'embedding': root,
            'id': 'q1',
            'text': 'demo query',
        }) + '\n',
        encoding='utf-8',
    )
    model = DreamLitePostingEncoder(
        input_dims=4,
        hidden_dims=0,
        residual_scale=0.0,
        variant='query_adaptive_locked_coordinate_gain',
        active_dims=2,
        coordinate_gain_clip=0.0,
    )
    torch.save(
        {
            'config': {
                'active_dims': 2,
                'coordinate_gain_clip': 0.0,
                'hidden_dims': 0,
                'residual_scale': 0.0,
                'variant': 'query_adaptive_locked_coordinate_gain',
            },
            'state_dict': model.state_dict(),
        },
        checkpoint,
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--input',
            str(source),
            '--output',
            str(output),
            '--support-mode',
            'trained_checkpoint',
            '--compiler-checkpoint',
            str(checkpoint),
            '--compiler-projection-side',
            'query',
            '--product-atom-active-dims',
            '2',
            '--atom-emission-mode',
            'signed_dot_query_dual',
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    row = json.loads(output.read_text(encoding='utf-8'))
    assert row['atom_metadata']['emission_mode'] == 'signed_dot_query_dual'
    assert row['metadata']['m549u']['compiler']['projection_side'] == 'query'
    assert row['metadata']['m549u']['support_mode'] == (
        'trained_checkpoint_from_precomputed_root'
    )
    assert row['atom_ids'] == [2, 3, 0, 1]
    np.testing.assert_allclose(
        row['atom_impacts'],
        [-0.8, 0.8, 0.6, -0.6],
        atol=1.0e-6,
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
