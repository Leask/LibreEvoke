import json
import subprocess
import sys
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def test_create_p2_b1125_checkout_artifacts(tmp_path: Path) -> None:
    vocabulary = tmp_path / 'vocabulary.json'
    queries = tmp_path / 'queries.jsonl'
    output = tmp_path / 'p2_checkout'
    vocabulary.write_text(
        json.dumps(['alpha', 'beta', 'gamma']) + '\n',
        encoding='utf-8',
    )
    queries.write_text(
        json.dumps(
            {
                'atom_ids': [0, 3, 6],
                'atom_impacts': [1.0, 0.5, 0.25],
                'id': 'query-a',
            },
        ) + '\n',
        encoding='utf-8',
    )

    subprocess.run(
        [
            sys.executable,
            'scripts/create_p2_b1125_checkout.py',
            '--output',
            str(output),
            '--dataset',
            'smoke',
            '--lexical-vocabulary',
            str(vocabulary),
            '--query-atoms',
            str(queries),
            '--semantic-dims',
            '4',
            '--model-id',
            'ii42_p2_test',
        ],
        check=True,
    )

    manifest = read_json(output / 'manifest.json')
    scoring = read_json(output / 'calibration/scoring_profile.json')
    atom_space = read_json(output / 'sae/atom_space.json')
    contract = read_json(output / 'provenance/p2_contract.json')

    assert manifest['model_id'] == 'ii42_p2_test'
    assert manifest['latent_dims'] == 7
    assert manifest['runtime'] == 'offline_precomputed_atoms'
    assert manifest['runtime_parameters']['direct_atom_query_ready'] is True
    assert manifest['runtime_parameters']['model_only_index_required'] is True
    assert manifest['runtime_parameters']['query_compiler_ready'] is False
    assert manifest['runtime_parameters']['text_query_runtime_ready'] is False
    assert manifest['index_compatibility']['scoring'] == (
        'p2_unified_sparse_dot_v1'
    )

    assert scoring['profile'] == 'p2_unified_sparse_dot_v1'
    assert scoring['score_inputs'] == [
        'lexical_postings',
        'semantic_postings',
    ]
    assert scoring['document_compiler']['semantic_budget_ratio_to_lexical'] == (
        1.125
    )
    assert scoring['query_compiler']['mode'] == 'rms'
    assert scoring['query_compiler']['multiplier'] == 4.0
    assert scoring['query_compiler']['semantic_encoder']['active_dims'] == 50
    assert scoring['query_compiler']['semantic_encoder']['pooling'] == (
        'relu_log1p_masked_max'
    )

    assert atom_space['lexical']['start'] == 0
    assert atom_space['lexical']['end_exclusive'] == 3
    assert atom_space['semantic']['start'] == 3
    assert atom_space['semantic']['end_exclusive'] == 7
    assert contract['query_stats']['rows'] == 1
    assert contract['route'] == 'M1934-b1.125-rms_m4'
    assert contract['m1914_transform']['selected_branch'] == 'global_power'


def test_create_p2_b1125_native_runtime_checkout(tmp_path: Path) -> None:
    vocabulary = tmp_path / 'vocabulary.json'
    queries = tmp_path / 'queries.jsonl'
    runtime = tmp_path / 'runtime'
    output = tmp_path / 'p2_native_checkout'
    vocabulary.write_text(json.dumps(['alpha', 'beta']) + '\n')
    queries.write_text(json.dumps({
        'atom_ids': [0, 2],
        'atom_impacts': [1.0, 0.5],
        'id': 'query-a',
    }) + '\n')
    runtime.mkdir()
    (runtime / 'semantic_query_compiler.onnx').write_bytes(b'onnx-fixture')
    (runtime / 'semantic_runtime.json').write_text(json.dumps({
        'abi': 'ii42_p2_semantic_onnx_v1',
    }) + '\n')
    for name in (
        'merges.txt',
        'tokenizer.json',
        'tokenizer_config.json',
        'vocab.json',
    ):
        (runtime / name).write_text('{}\n')

    subprocess.run(
        [
            sys.executable,
            'scripts/create_p2_b1125_checkout.py',
            '--output',
            str(output),
            '--dataset',
            'smoke',
            '--lexical-vocabulary',
            str(vocabulary),
            '--query-atoms',
            str(queries),
            '--semantic-runtime-dir',
            str(runtime),
            '--semantic-dims',
            '4',
            '--model-id',
            'ii42_p2_native_test',
        ],
        check=True,
    )

    manifest = read_json(output / 'manifest.json')
    assert manifest['model_format'] == 'onnx'
    assert manifest['runtime'] == 'onnxruntime'
    assert manifest['runtime_abi'] == 'ii42_p2_unified_text_atoms_v1'
    assert manifest['runtime_io'] == {
        'attention_mask': 'attention_mask',
        'input_ids': 'input_ids',
        'semantic_ids': 'semantic_ids',
        'semantic_weights': 'semantic_weights',
    }
    assert manifest['artifacts']['encoder']['path'] == (
        'encoder/semantic_query_compiler.onnx'
    )
    assert manifest['artifacts']['tokenizer_vocabulary']['path'] == (
        'encoder/vocab.json'
    )
    assert manifest['artifacts']['tokenizer_merges']['path'] == (
        'encoder/merges.txt'
    )
