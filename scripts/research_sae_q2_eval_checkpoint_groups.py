#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from research_sae_m109_diffsae_aligned_train import (
    evaluate_baselines,
    group_indices,
    load_candidate_bank,
)
from research_sae_m130_bm25sae_stage_b_train import (
    build_retriever_with_feature_k,
    configure_matmul_precision,
    evaluate_model,
    load_latent_idf,
    resolve_device,
    scale_init,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Post-hoc BM25-SAE checkpoint group evaluation.',
    )
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--latent-idf-snapshot', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--matmul-precision', default='high')
    parser.add_argument('--indexed-doc-bank', action='store_true')
    parser.add_argument(
        '--include-substring',
        action='append',
        default=[],
        help='Evaluate groups whose names contain this substring. all is always included.',
    )
    parser.add_argument('--profile-name', default='')
    parser.add_argument('--override-m310-latent-weight', type=float, default=None)
    parser.add_argument('--override-m310-sparse-dot-weight', type=float, default=None)
    parser.add_argument('--override-score-fusion-sae-weight', type=float, default=None)
    parser.add_argument('--override-score-fusion-bm25-weight', type=float, default=None)
    return parser.parse_args()


def checkpoint_args(
    config: dict[str, Any],
    *,
    latent_weight: float | None,
    sparse_dot_weight: float | None,
) -> argparse.Namespace:
    return SimpleNamespace(
        n_features=int(config.get('n_features', 16384)),
        feature_k=int(config.get('feature_k', 96)),
        query_feature_k=int(config.get('query_feature_k') or config.get('feature_k', 96)),
        doc_feature_k=int(config.get('doc_feature_k') or config.get('feature_k', 96)),
        retrieval_k=int(config.get('retrieval_k', 10)),
        sae_score_mode=str(config.get('sae_score_mode', 'm310_latent_plus_sparse_dot')),
        m310_latent_score_weight=(
            float(latent_weight)
            if latent_weight is not None
            else float(config.get('m310_latent_score_weight', 1.0))
        ),
        m310_sparse_dot_weight=(
            float(sparse_dot_weight)
            if sparse_dot_weight is not None
            else float(config.get('m310_sparse_dot_weight', 0.5))
        ),
        latent_bm25_k1=float(config.get('latent_bm25_k1', 1.2)),
        latent_bm25_b=float(config.get('latent_bm25_b', 0.0)),
        latent_bm25_idf_gamma=float(config.get('latent_bm25_idf_gamma', 1.0)),
        latent_bm25_tf_transform=str(config.get('latent_bm25_tf_transform', 'binary')),
        latent_bm25_query_transform=str(config.get('latent_bm25_query_transform', 'raw')),
        latent_bm25_length_mode=str(config.get('latent_bm25_length_mode', 'l0')),
        sparse_dot_idf_mode=str(config.get('sparse_dot_idf_mode', 'none')),
        sparse_dot_idf_gamma=float(config.get('sparse_dot_idf_gamma', 0.0)),
    )


def wanted_group(name: str, needles: list[str]) -> bool:
    if name == 'all':
        return True
    return any(needle in name for needle in needles)


def checkpoint_latent_idf_snapshot(
    payload: dict[str, Any],
    explicit_path: Path | None,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path
    event = payload.get('best_event') or {}
    snapshot = event.get('latent_idf_snapshot') or {}
    path = snapshot.get('idf_snapshot_path')
    return Path(path) if path else None


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    configure_matmul_precision(str(args.matmul_precision), device)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = dict(payload.get('config') or {})
    ckpt_args = checkpoint_args(
        config,
        latent_weight=args.override_m310_latent_weight,
        sparse_dot_weight=args.override_m310_sparse_dot_weight,
    )
    retriever = build_retriever_with_feature_k(
        args=ckpt_args,
        device=device,
        q_k=int(ckpt_args.query_feature_k),
        d_k=int(ckpt_args.doc_feature_k),
        checkpoint=args.checkpoint,
    )
    bank = load_candidate_bank(
        args.candidate_root,
        name='candidate',
        candidate_k=int(args.candidate_k),
        max_rows=0,
        seed=0,
        materialize_doc_embeddings=not bool(args.indexed_doc_bank),
    )
    latent_idf_snapshot = checkpoint_latent_idf_snapshot(
        payload,
        args.latent_idf_snapshot,
    )
    latent_idf = load_latent_idf(
        latent_idf_snapshot,
        n_features=int(ckpt_args.n_features),
        device=device,
    )
    sae_scale_weight = (
        float(args.override_score_fusion_sae_weight)
        if args.override_score_fusion_sae_weight is not None
        else float(config.get('score_fusion_sae_weight', 1.0))
    )
    bm25_scale_weight = (
        float(args.override_score_fusion_bm25_weight)
        if args.override_score_fusion_bm25_weight is not None
        else float(config.get('score_fusion_bm25_weight', 1.0e-6))
    )
    sae_scale = scale_init(sae_scale_weight).to(device)
    bm25_scale = scale_init(bm25_scale_weight).to(device)
    all_groups = group_indices(bank)
    selected = {
        group: rows
        for group, rows in all_groups.items()
        if wanted_group(group, list(args.include_substring))
    }
    groups: dict[str, Any] = {}
    for group, rows in selected.items():
        groups[group] = {
            **evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=int(args.eval_batch_size),
                device=device,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=bool(config.get('fusion_normalize_sae', False)),
                bm25_mode=str(config.get('fusion_bm25_mode', 'additive')),
                args=ckpt_args,
                latent_idf=latent_idf,
                query_active_k_override=int(ckpt_args.query_feature_k),
                doc_active_k_override=int(ckpt_args.doc_feature_k),
            ),
            **evaluate_baselines(bank, rows),
            'rows': int(rows.numel()),
        }
    report = {
        'candidate_root': str(args.candidate_root),
        'checkpoint': str(args.checkpoint),
        'profile_name': str(args.profile_name),
        'latent_idf_snapshot': (
            str(latent_idf_snapshot)
            if latent_idf_snapshot is not None
            else None
        ),
        'checkpoint_id': config.get('checkpoint_id'),
        'score_fusion_sae_weight': sae_scale_weight,
        'score_fusion_bm25_weight': bm25_scale_weight,
        'query_feature_k': int(ckpt_args.query_feature_k),
        'doc_feature_k': int(ckpt_args.doc_feature_k),
        'm310_latent_score_weight': float(ckpt_args.m310_latent_score_weight),
        'm310_sparse_dot_weight': float(ckpt_args.m310_sparse_dot_weight),
        'sparse_dot_idf_mode': str(ckpt_args.sparse_dot_idf_mode),
        'sparse_dot_idf_gamma': float(ckpt_args.sparse_dot_idf_gamma),
        'groups': groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'groups': sorted(groups),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
