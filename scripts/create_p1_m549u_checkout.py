#!/usr/bin/env python3
"""Create the P1/M549U model checkout metadata.

This script only packages the model/scoring contract artifacts needed by the
existing II-42 model-backed index path.  It does not create indexes, publish
generations, or replace the existing atom-table lifecycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


DEFAULT_MODEL_ID = 'ii42_p1_m549u_v1'
DEFAULT_ATOM_SPACE = 'p1_m549u_signed_coordinate_v1'
DEFAULT_SCORING_PROFILE = 'bm25sae_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Create a P1/M549U II-42 model checkout.',
    )
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model-id', default=DEFAULT_MODEL_ID)
    parser.add_argument('--atom-space', default=DEFAULT_ATOM_SPACE)
    parser.add_argument('--scoring-profile', default=DEFAULT_SCORING_PROFILE)
    parser.add_argument('--latent-dims', default=1024, type=int)
    parser.add_argument('--doc-active', default=128, type=int)
    parser.add_argument('--query-active', default=128, type=int)
    parser.add_argument('--bm25-weight', default=0.10, type=float)
    parser.add_argument('--sae-weight', default=0.90, type=float)
    parser.add_argument('--bm25-candidates', default=200, type=int)
    parser.add_argument('--sae-candidates', default=128, type=int)
    parser.add_argument('--impact-head-size', default=128, type=int)
    parser.add_argument('--semantic-atom-source', default=1, type=int)
    parser.add_argument('--semantic-atom-scale', default=1.0, type=float)
    parser.add_argument('--m549-tail-identity-dims', default=768, type=int)
    parser.add_argument('--m549-tail-gamma', default=1.02562527, type=float)
    parser.add_argument('--compiler-name', default='tail768_1p025625')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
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


def validate_args(args: argparse.Namespace) -> None:
    if args.latent_dims <= 0:
        raise ValueError('--latent-dims must be positive')
    if args.doc_active <= 0:
        raise ValueError('--doc-active must be positive')
    if args.query_active <= 0:
        raise ValueError('--query-active must be positive')
    if args.doc_active > args.latent_dims:
        raise ValueError('--doc-active must be <= --latent-dims')
    if args.query_active > args.latent_dims:
        raise ValueError('--query-active must be <= --latent-dims')
    if args.bm25_weight < 0.0 or args.sae_weight < 0.0:
        raise ValueError('--bm25-weight and --sae-weight must be non-negative')
    if args.bm25_weight == 0.0 and args.sae_weight == 0.0:
        raise ValueError('at least one scoring weight must be positive')
    if args.bm25_candidates < 0:
        raise ValueError('--bm25-candidates must be non-negative')
    if args.sae_candidates <= 0:
        raise ValueError('--sae-candidates must be positive')
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')
    if not 0 <= args.semantic_atom_source <= 255:
        raise ValueError('--semantic-atom-source must be in [0, 255]')
    if args.semantic_atom_scale <= 0.0:
        raise ValueError('--semantic-atom-scale must be positive')
    if args.m549_tail_identity_dims < 0:
        raise ValueError('--m549-tail-identity-dims must be non-negative')
    if args.m549_tail_gamma <= 0.0:
        raise ValueError('--m549-tail-gamma must be positive')


def atom_space_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'atom_space': args.atom_space,
        'latent_dims': args.latent_dims,
        'namespace': 'm549u_signed_coordinate_v1',
        'source_types': {
            '0': 'bm25_token',
            str(args.semantic_atom_source): 'p1_m549u_signed_coordinate',
        },
        'signed_coordinate': {
            'negative_atom_id': '2 * dense_dim + 1',
            'positive_atom_id': '2 * dense_dim',
            'query_document_convention': 'same_id_dot_product',
            'weight': 'abs(coordinate) * semantic_atom_scale',
        },
        'semantic_atom_scale': args.semantic_atom_scale,
    }


def scoring_profile_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        'admission_policy': {
            'bm25_candidates': args.bm25_candidates,
            'candidate_union': True,
            'sae_candidates': args.sae_candidates,
        },
        'dense_runtime_dependency': False,
        'fanout_policy': {
            'high_df_action': 'profile_defined',
            'impact_head_size': args.impact_head_size,
            'max_atom_df': 1.0,
        },
        'normalization': {
            'bm25': {
                'epsilon': 1.0e-6,
                'method': 'profile_defined_query_scale',
            },
            'sae': {
                'clamp_min': 0.0,
                'method': 'signed_coordinate_impact_dot',
            },
        },
        'p1_m549u': {
            'atom_space': args.atom_space,
            'compiler_name': args.compiler_name,
            'doc_active': args.doc_active,
            'm549_tail_gamma': args.m549_tail_gamma,
            'm549_tail_identity_dims': args.m549_tail_identity_dims,
            'query_active': args.query_active,
            'semantic_atom_scale': args.semantic_atom_scale,
            'semantic_atom_source': args.semantic_atom_source,
            'stage': 'p1_first_stage_dense_equivalent',
        },
        'profile': args.scoring_profile,
        'query_scale': {
            'bm25_alpha': args.bm25_weight,
            'default': 1.0,
            'source': 'p1_profile_artifact',
        },
        'score_inputs': ['bm25', 'sae'],
        'tie_break': ['score desc', 'doc id asc'],
        'version': 1,
        'weights': {
            'bm25': args.bm25_weight,
            'sae': args.sae_weight,
        },
    }


def manifest_payload(
    args: argparse.Namespace,
    *,
    atom_space_path: Path,
    scoring_path: Path,
) -> dict[str, Any]:
    return {
        'api_version': 'ii42_model_v1',
        'artifacts': {
            'atom_space': {
                'path': 'sae/atom_space.json',
                'sha256': sha256_file(atom_space_path),
            },
            'scoring_profile': {
                'path': 'calibration/scoring_profile.json',
                'sha256': sha256_file(scoring_path),
            },
        },
        'doc_active': args.doc_active,
        'encoder_type': 'p1_m549u_text_to_signed_coordinate_atoms',
        'index_compatibility': {
            'atom_space': args.atom_space,
            'scoring': args.scoring_profile,
        },
        'latent_dims': args.latent_dims,
        'model_format': 'offline_m549u_compiler',
        'model_id': args.model_id,
        'query_active': args.query_active,
        'runtime': 'offline_precomputed_atoms',
        'runtime_parameters': {
            'direct_atom_query_ready': True,
            'text_query_runtime_ready': False,
        },
        'schema_version': 1,
    }


def main() -> int:
    args = parse_args()
    validate_args(args)
    prepare_output(args.output, args.overwrite)

    sae_dir = args.output / 'sae'
    calibration_dir = args.output / 'calibration'
    sae_dir.mkdir()
    calibration_dir.mkdir()

    atom_space_path = sae_dir / 'atom_space.json'
    scoring_path = calibration_dir / 'scoring_profile.json'
    manifest_path = args.output / 'manifest.json'

    write_json(atom_space_path, atom_space_payload(args))
    write_json(scoring_path, scoring_profile_payload(args))
    write_json(
        manifest_path,
        manifest_payload(
            args,
            atom_space_path=atom_space_path,
            scoring_path=scoring_path,
        ),
    )

    print(
        json.dumps(
            {
                'atom_space': str(atom_space_path),
                'direct_atom_query_ready': True,
                'manifest': str(manifest_path),
                'model_id': args.model_id,
                'path': str(args.output),
                'scoring_profile': str(scoring_path),
                'text_query_runtime_ready': False,
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
