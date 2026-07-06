import json
import os
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path('scripts').resolve()))

from scripts.research_sae_m551_dream_lite_posting import (
    DreamLitePostingEncoder,
)


SCRIPT = Path('scripts/run_m608_p1p2_root_identity_atoms_spark.sh')


def run_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env.update(env)
    return subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        text=True,
        capture_output=True,
        env=merged_env,
    )


def test_root_identity_runner_writes_native_atom_files(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    row = {
        'embedding': [0.5, -0.25, 0.0, 0.125],
        'id': 'demo:1',
        'text': 'demo text',
    }
    (source / 'documents.jsonl').write_text(
        json.dumps(row) + '\n',
        encoding='utf-8',
    )

    result = run_script({
        'ATOM_ROOT': str(tmp_path / 'out'),
        'DATASETS': 'demo',
        'PRODUCT_ATOM_ACTIVE_DIMS': '3',
        'RUN_DOCUMENTS': '1',
        'RUN_QUERIES': '0',
        'SOURCE_ROOT': str(tmp_path / 'src'),
    })

    assert result.returncode == 0, result.stderr
    output = tmp_path / 'out' / 'demo' / 'documents.p1_atoms.jsonl'
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['id'] == 'demo:1'
    assert len(payload['atom_ids']) == 3
    assert payload['atom_metadata']['source_name'] == (
        'p1p2_dense_root_identity'
    )
    assert payload['metadata']['m549u']['support_mode'] == (
        'root_identity_from_precomputed_root'
    )


def test_root_identity_runner_skips_empty_shard(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    (source / 'documents.jsonl').write_text('{}\n{}\n', encoding='utf-8')

    result = run_script({
        'ATOM_ROOT': str(tmp_path / 'out'),
        'DATASETS': 'demo',
        'DOCUMENT_LINE_END': '12',
        'DOCUMENT_LINE_START': '10',
        'RUN_DOCUMENTS': '1',
        'RUN_QUERIES': '0',
        'SHARD_LABEL': 'empty',
        'SOURCE_ROOT': str(tmp_path / 'src'),
    })

    assert result.returncode == 0, result.stderr
    assert 'empty shard demo documents; skip' in result.stdout
    assert not (
        tmp_path
        / 'out'
        / 'demo'
        / 'documents.p1_atoms.empty.jsonl'
    ).exists()


def test_root_identity_runner_can_emit_dual_query_atoms(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    row = {
        'embedding': [3.0, -4.0],
        'id': 'query:1',
        'text': 'demo query',
    }
    (source / 'queries.jsonl').write_text(
        json.dumps(row) + '\n',
        encoding='utf-8',
    )

    result = run_script({
        'ATOM_ROOT': str(tmp_path / 'out'),
        'DATASETS': 'demo',
        'PRODUCT_ATOM_ACTIVE_DIMS': '2',
        'QUERY_ATOM_EMISSION_MODE': 'signed_dot_query_dual',
        'RUN_DOCUMENTS': '0',
        'RUN_QUERIES': '1',
        'SOURCE_ROOT': str(tmp_path / 'src'),
    })

    assert result.returncode == 0, result.stderr
    output = tmp_path / 'out' / 'demo' / 'queries.p1_atoms.jsonl'
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['atom_ids'] == [2, 3, 0, 1]
    assert payload['atom_metadata']['emission_mode'] == 'signed_dot_query_dual'


def test_runner_can_publish_trained_query_projection(
    tmp_path: Path,
) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    checkpoint = tmp_path / 'dream_lite.pt'
    row = {
        'embedding': [3.0, -4.0, 0.0, 1.0],
        'id': 'query:1',
        'text': 'demo query',
    }
    (source / 'queries.jsonl').write_text(
        json.dumps(row) + '\n',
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

    result = run_script({
        'ATOM_ROOT': str(tmp_path / 'out'),
        'DATASETS': 'demo',
        'PRODUCT_ATOM_ACTIVE_DIMS': '2',
        'QUERY_ATOM_EMISSION_MODE': 'signed_dot_query_dual',
        'QUERY_COMPILER_CHECKPOINT': str(checkpoint),
        'QUERY_COMPILER_PROJECTION_SIDE': 'query',
        'RUN_DOCUMENTS': '0',
        'RUN_QUERIES': '1',
        'SOURCE_ROOT': str(tmp_path / 'src'),
        'SUPPORT_MODE': 'trained_checkpoint',
    })

    assert result.returncode == 0, result.stderr
    output = tmp_path / 'out' / 'demo' / 'queries.p1_atoms.jsonl'
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['metadata']['m549u']['compiler']['projection_side'] == 'query'
    assert payload['metadata']['m549u']['support_mode'] == (
        'trained_checkpoint_from_precomputed_root'
    )
    assert payload['atom_ids'] == [2, 3, 0, 1]
