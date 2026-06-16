#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create a minimal runtime fixture ONNX runtime checkout fixture.',
    )
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model-id', default='ii42_runtime_fixture')
    parser.add_argument('--atom-space', default='ii42_fixture_atoms')
    parser.add_argument('--scoring-profile', default='bm25sae_v1')
    parser.add_argument('--onnx-file', type=Path)
    parser.add_argument('--tiny-onnx', action='store_true')
    parser.add_argument('--runtime-input-name', default='input_ids')
    parser.add_argument('--runtime-atom-ids-name', default='atom_ids')
    parser.add_argument('--runtime-atom-weights-name', default='atom_weights')
    parser.add_argument('--runtime-max-length', default=1, type=int)
    parser.add_argument('--runtime-hash-modulo', default=65536, type=int)
    parser.add_argument('--runtime-output-max-atoms', default=4096, type=int)
    parser.add_argument(
        '--runtime-provider',
        default='cpu',
        choices=['auto', 'cpu', 'cuda', 'coreml'],
        help='ONNX Runtime execution provider requested by the fixture.',
    )
    parser.add_argument('--runtime-cuda-device-id', default=0, type=int)
    parser.add_argument('--runtime-coreml-flags', default=0, type=int)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f'{path} already exists; pass --overwrite to replace it',
            )
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def validate_runtime_name(value: str, flag: str) -> None:
    if value == '':
        raise ValueError(f'{flag} must not be empty')


def write_tiny_onnx(
    path: Path,
    input_name: str,
    atom_ids_name: str,
    atom_weights_name: str,
    max_length: int,
) -> None:
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError as exc:
        raise RuntimeError(
            'creating --tiny-onnx fixtures requires the Python onnx package',
        ) from exc

    input_ids = helper.make_tensor_value_info(
        input_name,
        TensorProto.INT64,
        [1, max_length],
    )
    atom_ids = helper.make_tensor_value_info(
        atom_ids_name,
        TensorProto.INT64,
        [3],
    )
    atom_weights = helper.make_tensor_value_info(
        atom_weights_name,
        TensorProto.FLOAT,
        [3],
    )
    atom_tensor = helper.make_tensor(
        name='const_atom_ids',
        data_type=TensorProto.INT64,
        dims=[3],
        vals=[0, 1, 2],
    )
    weight_tensor = helper.make_tensor(
        name='const_atom_weights',
        data_type=TensorProto.FLOAT,
        dims=[3],
        vals=[2.0, 1.0, 0.5],
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node(
                'Constant',
                inputs=[],
                outputs=[atom_ids_name],
                value=atom_tensor,
            ),
            helper.make_node(
                'Constant',
                inputs=[],
                outputs=[atom_weights_name],
                value=weight_tensor,
            ),
        ],
        name='ii42_tiny_text_to_atoms',
        inputs=[input_ids],
        outputs=[atom_ids, atom_weights],
    )
    model = helper.make_model(
        graph,
        producer_name='ii42-model_runtime-fixture',
        opset_imports=[helper.make_opsetid('', 13)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> None:
    args = parse_args()
    validate_runtime_name(args.runtime_input_name, '--runtime-input-name')
    validate_runtime_name(
        args.runtime_atom_ids_name,
        '--runtime-atom-ids-name',
    )
    validate_runtime_name(
        args.runtime_atom_weights_name,
        '--runtime-atom-weights-name',
    )
    if args.runtime_max_length <= 0:
        raise ValueError('--runtime-max-length must be positive')
    if args.runtime_hash_modulo < 2:
        raise ValueError('--runtime-hash-modulo must be at least 2')
    if args.runtime_output_max_atoms <= 0:
        raise ValueError('--runtime-output-max-atoms must be positive')
    if args.runtime_cuda_device_id < 0:
        raise ValueError('--runtime-cuda-device-id must be non-negative')
    if args.runtime_coreml_flags < 0:
        raise ValueError('--runtime-coreml-flags must be non-negative')
    prepare_output(args.output, args.overwrite)

    encoder_dir = args.output / 'encoder'
    sae_dir = args.output / 'sae'
    calibration_dir = args.output / 'calibration'
    encoder_dir.mkdir()
    sae_dir.mkdir()
    calibration_dir.mkdir()

    onnx_path = encoder_dir / 'model.onnx'
    tokenizer_path = encoder_dir / 'tokenizer.json'
    normalizer_path = encoder_dir / 'normalizer.json'
    atom_space_path = sae_dir / 'atom_space.json'
    scoring_path = calibration_dir / 'scoring_profile.json'

    if args.onnx_file is not None and args.tiny_onnx:
        raise ValueError('--onnx-file and --tiny-onnx are mutually exclusive')

    if args.onnx_file is not None:
        shutil.copyfile(args.onnx_file, onnx_path)
    elif args.tiny_onnx:
        write_tiny_onnx(
            onnx_path,
            args.runtime_input_name,
            args.runtime_atom_ids_name,
            args.runtime_atom_weights_name,
            args.runtime_max_length,
        )
    else:
        onnx_path.write_bytes(
            b'ii42 runtime fixture placeholder; replace with a real ONNX model\n',
        )

    write_json(
        tokenizer_path,
        {
            'type': 'ii42_token_hash_v1',
            'max_length': args.runtime_max_length,
            'pad_token_id': 0,
            'hash_modulo': args.runtime_hash_modulo,
            'normalization': 'utf8-lowercase-whitespace',
            'note': (
                'engineering tokenizer contract; replace artifact to switch '
                'models without changing SQL code'
            ),
        },
    )
    write_json(
        normalizer_path,
        {
            'type': 'ii42_fixture_normalizer',
            'lowercase': True,
            'strip': True,
        },
    )
    write_json(
        atom_space_path,
        {
            'atom_space': args.atom_space,
            'source_types': {
                '0': 'bm25_token',
                '1': 'sae_latent',
            },
        },
    )
    write_json(
        scoring_path,
        {
            'profile': args.scoring_profile,
            'version': 1,
            'dense_runtime_dependency': False,
            'score_inputs': ['bm25', 'sae'],
            'normalization': {
                'bm25': {
                    'method': 'max_in_candidate_pool',
                    'epsilon': 1e-6,
                },
                'sae': {
                    'method': 'impact_dot',
                    'clamp_min': 0.0,
                },
            },
            'weights': {
                'bm25': 0.35,
                'sae': 0.65,
            },
            'admission_policy': {
                'bm25_candidates': 100,
                'sae_candidates': 100,
                'candidate_union': True,
            },
            'fanout_policy': {
                'max_atom_df': 0.05,
                'high_df_action': 'downweight',
            },
        },
    )

    manifest = {
        'schema_version': 1,
        'api_version': 'ii42_model_v1',
        'model_id': args.model_id,
        'encoder_type': 'text_to_sae_atoms',
        'runtime': 'onnxruntime',
        'runtime_abi': 'ii42_onnx_text_atoms_v1',
        'model_format': 'onnx',
        'runtime_parameters': {
            'provider': args.runtime_provider,
            'cuda_device_id': args.runtime_cuda_device_id,
            'coreml_flags': args.runtime_coreml_flags,
        },
        'runtime_io': {
            'input_ids': args.runtime_input_name,
            'atom_ids': args.runtime_atom_ids_name,
            'atom_weights': args.runtime_atom_weights_name,
        },
        'runtime_output': {
            'atom_id_dtype': 'int64',
            'atom_weight_dtype': 'float32',
            'max_atoms': args.runtime_output_max_atoms,
        },
        'latent_dims': 128,
        'query_active_default': 16,
        'doc_active_default': 32,
        'index_compatibility': {
            'atom_space': args.atom_space,
            'scoring': args.scoring_profile,
        },
        'artifacts': {
            'encoder': {
                'path': 'encoder/model.onnx',
                'sha256': sha256_file(onnx_path),
            },
            'tokenizer': {
                'path': 'encoder/tokenizer.json',
                'sha256': sha256_file(tokenizer_path),
            },
            'normalizer': {
                'path': 'encoder/normalizer.json',
                'sha256': sha256_file(normalizer_path),
            },
            'atom_space': {
                'path': 'sae/atom_space.json',
                'sha256': sha256_file(atom_space_path),
            },
            'scoring_profile': {
                'path': 'calibration/scoring_profile.json',
                'sha256': sha256_file(scoring_path),
            },
        },
    }
    write_json(args.output / 'manifest.json', manifest)

    print(json.dumps({
        'model_id': args.model_id,
        'path': str(args.output),
        'manifest': str(args.output / 'manifest.json'),
        'runtime_execution_ready': (
            args.onnx_file is not None or args.tiny_onnx
        ),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
