#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from research_sae_m109_diffsae_aligned_train import (
    group_indices,
    load_candidate_bank,
    summarize_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m130_bm25sae_stage_b_train import (
    evaluate_model,
    final_bm25_sae_scores,
    load_latent_idf,
    scale_init,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT = RUNS_ROOT / 'ii42-rlt-sae-q1-m351-candidate-root-checkpoint-eval-v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate one or more BM25+SAE checkpoints on candidate roots.',
    )
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--checkpoint', action='append', type=Path, required=True)
    parser.add_argument('--checkpoint-label', action='append', default=[])
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def checkpoint_label(path: Path, labels: list[str], index: int) -> str:
    if index < len(labels) and labels[index]:
        return str(labels[index])
    return path.parent.name


def scorer_args_from_payload(payload: dict[str, Any]) -> SimpleNamespace:
    config = payload.get('config') or {}
    protocol = payload.get('q1_protocol') or {}
    profile = protocol.get('scorer_profile') or {}
    active_k = protocol.get('active_k_profile') or {}
    feature_k = int(config.get('feature_k', active_k.get('feature_k', 96)))
    return SimpleNamespace(
        doc_feature_k=int(
            config.get('doc_feature_k', active_k.get('doc_feature_k', feature_k)),
        ),
        feature_k=feature_k,
        latent_bm25_b=float(
            config.get('latent_bm25_b', profile.get('latent_bm25_b', 0.75)),
        ),
        latent_bm25_idf_gamma=float(
            config.get('latent_bm25_idf_gamma', profile.get('latent_bm25_idf_gamma', 1.0)),
        ),
        latent_bm25_idf_path=(
            Path(config['latent_bm25_idf_path'])
            if config.get('latent_bm25_idf_path')
            else None
        ),
        latent_bm25_k1=float(
            config.get('latent_bm25_k1', profile.get('latent_bm25_k1', 1.2)),
        ),
        latent_bm25_length_mode=str(
            config.get(
                'latent_bm25_length_mode',
                profile.get('latent_bm25_length_mode', 'sum'),
            ),
        ),
        latent_bm25_query_transform=str(
            config.get(
                'latent_bm25_query_transform',
                profile.get('latent_bm25_query_transform', 'sqrt'),
            ),
        ),
        latent_bm25_tf_transform=str(
            config.get(
                'latent_bm25_tf_transform',
                profile.get('latent_bm25_tf_transform', 'sqrt'),
            ),
        ),
        m310_latent_score_weight=float(
            config.get(
                'm310_latent_score_weight',
                profile.get('m310_latent_score_weight', 1.0),
            ),
        ),
        m310_sparse_dot_weight=float(
            config.get(
                'm310_sparse_dot_weight',
                profile.get('m310_sparse_dot_weight', 0.5),
            ),
        ),
        query_feature_k=int(
            config.get(
                'query_feature_k',
                active_k.get('query_feature_k', feature_k),
            ),
        ),
        sae_score_mode=str(config.get('sae_score_mode', profile.get('sae_score_mode', 'latent_bm25'))),
        sparse_dot_idf_gamma=float(
            config.get(
                'sparse_dot_idf_gamma',
                profile.get('sparse_dot_idf_gamma', 0.0),
            ),
        ),
        sparse_dot_idf_mode=str(
            config.get(
                'sparse_dot_idf_mode',
                profile.get('sparse_dot_idf_mode', 'none'),
            ),
        ),
    )


def fusion_config_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    config = payload.get('config') or {}
    profile = (payload.get('q1_protocol') or {}).get('scorer_profile') or {}
    return {
        'bm25_mode': str(
            config.get('fusion_bm25_mode', profile.get('bm25_mode', 'additive')),
        ),
        'bm25_scale': float(
            config.get('initial_bm25_scale', profile.get('initial_bm25_scale', 0.45)),
        ),
        'normalize_sae': bool(
            config.get('fusion_normalize_sae', profile.get('normalize_sae', True)),
        ),
        'sae_scale': float(
            config.get('initial_sae_scale', profile.get('initial_sae_scale', 1.0)),
        ),
    }


def evaluate_checkpoint_on_bank(
    *,
    checkpoint: Path,
    bank: Any,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    retriever = load_retriever(checkpoint, device=device)
    scorer_args = scorer_args_from_payload(payload)
    fusion = fusion_config_from_payload(payload)
    latent_idf = load_latent_idf(
        scorer_args.latent_bm25_idf_path,
        n_features=int((payload.get('config') or {}).get('n_features', 16384)),
        device=device,
    )
    sae_scale = scale_init(fusion['sae_scale']).to(device)
    bm25_scale = scale_init(fusion['bm25_scale']).to(device)
    output: dict[str, Any] = {}
    for group, rows in group_indices(bank).items():
        output[group] = {
            **evaluate_model(
                retriever,
                bank,
                rows,
                batch_size=batch_size,
                device=device,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
                args=scorer_args,
                latent_idf=latent_idf,
            ),
            'rows': int(rows.numel()),
        }
    return output


def flatten_metric_rows(
    *,
    checkpoint_label_value: str,
    checkpoint: Path,
    candidate_root: Path,
    groups: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group, payload in sorted(groups.items()):
        for scorer in ('bm25_sae_model', 'sae_model'):
            metrics = payload.get(scorer) or {}
            rows.append(
                {
                    'candidate_root': str(candidate_root),
                    'checkpoint': str(checkpoint),
                    'checkpoint_label': checkpoint_label_value,
                    'group': group,
                    'rows': int(payload.get('rows') or 0),
                    'scorer': scorer,
                    'hit20': metrics.get('hit@20'),
                    'mrr20': metrics.get('mrr@20'),
                },
            )
    return rows


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        'batch_size': int(args.batch_size),
        'candidate_k': int(args.candidate_k),
        'candidate_roots': [str(path) for path in args.candidate_root],
        'checkpoints': [str(path) for path in args.checkpoint],
        'results': {},
    }
    for root in args.candidate_root:
        bank = load_candidate_bank(
            root,
            name=root.name,
            candidate_k=int(args.candidate_k),
            max_rows=0,
            seed=351,
        )
        root_result: dict[str, Any] = {
            'bank_summary': summarize_bank(bank),
            'checkpoints': {},
        }
        for index, checkpoint in enumerate(args.checkpoint):
            label = checkpoint_label(checkpoint, list(args.checkpoint_label), index)
            groups = evaluate_checkpoint_on_bank(
                checkpoint=checkpoint,
                bank=bank,
                batch_size=int(args.batch_size),
                device=device,
            )
            root_result['checkpoints'][label] = groups
            all_rows.extend(
                flatten_metric_rows(
                    checkpoint_label_value=label,
                    checkpoint=checkpoint,
                    candidate_root=root,
                    groups=groups,
                ),
            )
        summary['results'][str(root)] = root_result

    write_json(args.output_root / 'm351_candidate_root_checkpoint_eval_summary.json', summary)
    write_jsonl(args.output_root / 'm351_candidate_root_checkpoint_eval_metrics.jsonl', all_rows)
    print(json.dumps({'output_root': str(args.output_root), 'metric_rows': len(all_rows)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
