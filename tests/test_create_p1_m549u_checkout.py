import json
import subprocess
import sys
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def test_create_p1_m549u_checkout_artifacts(tmp_path: Path) -> None:
    output = tmp_path / 'p1_checkout'

    subprocess.run(
        [
            sys.executable,
            'scripts/create_p1_m549u_checkout.py',
            '--output',
            str(output),
            '--model-id',
            'ii42_p1_test',
            '--bm25-weight',
            '0.125',
            '--sae-weight',
            '0.875',
        ],
        check=True,
    )

    manifest = read_json(output / 'manifest.json')
    scoring = read_json(output / 'calibration' / 'scoring_profile.json')
    atom_space = read_json(output / 'sae' / 'atom_space.json')

    assert manifest['model_id'] == 'ii42_p1_test'
    assert manifest['runtime'] == 'offline_precomputed_atoms'
    assert manifest['runtime_parameters']['direct_atom_query_ready'] is True
    assert manifest['runtime_parameters']['text_query_runtime_ready'] is False
    assert manifest['index_compatibility']['scoring'] == 'bm25sae_v1'
    assert 'scoring_profile' in manifest['artifacts']
    assert 'atom_space' in manifest['artifacts']

    assert scoring['profile'] == 'bm25sae_v1'
    assert scoring['score_inputs'] == ['bm25', 'sae']
    assert scoring['dense_runtime_dependency'] is False
    assert set(scoring['normalization']) == {'bm25', 'sae'}
    assert scoring['weights'] == {'bm25': 0.125, 'sae': 0.875}
    assert scoring['admission_policy']['candidate_union'] is True
    assert scoring['fanout_policy']['impact_head_size'] == 128

    assert atom_space['namespace'] == 'm549u_signed_coordinate_v1'
    assert atom_space['signed_coordinate']['positive_atom_id'] == (
        '2 * dense_dim'
    )
