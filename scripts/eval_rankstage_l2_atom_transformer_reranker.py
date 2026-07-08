#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    OodEvalBank,
    group_summary,
    load_ood_eval_bank,
    metric_rows_for_scores,
    root_label,
    summarize_bank,
)
from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_transformer_reranker import (
    SCALAR_FEATURE_NAMES,
    AtomSlateTransformer,
    freeze_module,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s24-transformer-ood-eval-v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate S24 atom transformer reranker checkpoints on OOD roots.',
    )
    parser.add_argument('--head-checkpoint', action='append', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--baseline-label', default='m6e_atom')
    parser.add_argument(
        '--scalar-ablation',
        default='auto',
        help=(
            'Comma-separated scalar feature names or groups to zero at scoring '
            'time, or auto to use the checkpoint config. Built-in groups: '
            'none, rank, bm25, all.'
        ),
    )
    parser.add_argument(
        '--delta-scale-override',
        type=float,
        default=None,
        help='Override checkpoint delta_scale at scoring time for conservative residual sweeps.',
    )
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42500)
    parser.add_argument('--seed', type=int, default=42500)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def load_head(
    head_checkpoint: Path,
    device: torch.device,
    delta_scale_override: float | None = None,
) -> tuple[str, AtomSlateTransformer, Path, dict[str, Any]]:
    payload = torch.load(head_checkpoint, map_location='cpu', weights_only=False)
    if payload.get('kind') != 'rankstage_l2_atom_transformer_reranker':
        raise ValueError(f'not an atom transformer checkpoint: {head_checkpoint}')
    scalar_features = list(payload.get('scalar_feature_names') or [])
    if scalar_features != SCALAR_FEATURE_NAMES:
        raise ValueError(
            f'scalar feature mismatch in checkpoint: {head_checkpoint}',
        )
    arch = dict(payload.get('architecture') or {})
    config = dict(payload.get('config') or {})
    delta_scale = arch.get('delta_scale')
    if delta_scale is None:
        delta_scale = config.get('delta_scale')
    if delta_scale is None:
        delta_scale = 1.0
    if delta_scale_override is not None:
        delta_scale = float(delta_scale_override)
    head = AtomSlateTransformer(
        n_features=int(arch['n_features']),
        atom_dim=int(arch['atom_dim']),
        pool_topk=int(arch['pool_topk']),
        d_model=int(arch['d_model']),
        layers=int(arch['transformer_layers']),
        heads=int(arch['transformer_heads']),
        ffn_dim=int(arch['transformer_ffn']),
        dropout=float(arch['dropout']),
        base_bm25_weight=float(arch['base_bm25_weight']),
        delta_activation=str(arch.get('delta_activation') or config.get('delta_activation') or 'linear'),
        delta_scale=float(delta_scale),
    )
    head.load_state_dict(payload['head_state'])
    head.to(device)
    head.eval()
    init_checkpoint = Path(str(config.get('init_checkpoint') or ''))
    label = str(payload.get('run_name') or head_checkpoint.parent.name)
    return label, head, init_checkpoint, payload


def resolve_scalar_ablation(requested: str | None, payload: dict[str, Any]) -> str:
    if requested is None or str(requested).strip() == 'auto':
        config = dict(payload.get('config') or {})
        return str(config.get('scalar_ablation') or 'none')
    return str(requested)


def score_bank(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None = None,
) -> dict[str, torch.Tensor]:
    final_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    head.eval()
    retriever.eval()
    with torch.no_grad():
        for start in range(0, bank.kept_rows, int(batch_size)):
            batch_rows = rows[start: start + int(batch_size)]
            out = retriever(
                query_emb=bank.query_embeddings[batch_rows].to(device),
                doc_embs=bank.doc_embeddings[batch_rows].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            payload = head(
                query_z=out.query.z.detach().float(),
                doc_z=out.docs.z.detach().float(),
                atom_scores=out.scores.detach().float(),
                bm25_scores=bank.bm25_scores[batch_rows].to(device),
                scalar_ablation=scalar_ablation,
            )
            final_chunks.append(payload['final_scores'].detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            atom_chunks.append(out.scores.detach().float().cpu())
    return {
        'head_model': torch.cat(final_chunks, dim=0),
        'base_score': torch.cat(base_chunks, dim=0),
        'm6e_atom': torch.cat(atom_chunks, dim=0),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    banks = [
        load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + index,
        )
        for index, root in enumerate(args.candidate_root)
    ]

    retriever_cache: dict[str, torch.nn.Module] = {}
    head_payloads: dict[str, Any] = {}
    head_sources: dict[str, str] = {}
    results: dict[str, Any] = {}

    for head_index, checkpoint in enumerate(args.head_checkpoint):
        head_label, head, init_checkpoint, payload = load_head(
            checkpoint,
            device,
            delta_scale_override=args.delta_scale_override,
        )
        if args.init_checkpoint is not None:
            init_checkpoint = args.init_checkpoint
        scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
        if not str(init_checkpoint):
            raise ValueError(f'no init checkpoint found for head {checkpoint}')
        retriever_key = str(init_checkpoint)
        if retriever_key not in retriever_cache:
            retriever = load_retriever(init_checkpoint, device=device)
            freeze_module(retriever)
            retriever_cache[retriever_key] = retriever
        retriever = retriever_cache[retriever_key]

        safe_head_label = f'h{head_index}_{re.sub(r"[^A-Za-z0-9_.-]+", "_", head_label)}'
        head_sources[safe_head_label] = str(checkpoint)
        head_payloads[safe_head_label] = {
            'architecture': payload.get('architecture'),
            'checkpoint': str(checkpoint),
            'head_parameters': int(sum(parameter.numel() for parameter in head.parameters())),
            'init_checkpoint': str(init_checkpoint),
            'run_name': head_label,
            'scalar_ablation': scalar_ablation,
            'scalar_ablation_request': str(args.scalar_ablation),
            'delta_scale_override': args.delta_scale_override,
            'effective_delta_scale': float(head.delta_scale),
        }
        results[safe_head_label] = {}

        for bank in banks:
            model_scores = score_bank(
                head=head,
                retriever=retriever,
                bank=bank,
                batch_size=int(args.eval_batch_size),
                device=device,
                scalar_ablation=scalar_ablation,
            )
            rows_by_label = {
                'original': metric_rows_for_scores(
                    bank=bank,
                    label='original',
                    scores=None,
                    depth=int(args.candidate_k),
                ),
                'head_model': metric_rows_for_scores(
                    bank=bank,
                    label='head_model',
                    scores=model_scores['head_model'],
                    depth=int(args.candidate_k),
                ),
                'base_score': metric_rows_for_scores(
                    bank=bank,
                    label='base_score',
                    scores=model_scores['base_score'],
                    depth=int(args.candidate_k),
                ),
                'm6e_atom': metric_rows_for_scores(
                    bank=bank,
                    label='m6e_atom',
                    scores=model_scores['m6e_atom'],
                    depth=int(args.candidate_k),
                ),
                'bm25': metric_rows_for_scores(
                    bank=bank,
                    label='bm25',
                    scores=bank.bm25_scores,
                    depth=int(args.candidate_k),
                ),
                'qwen4_teacher': metric_rows_for_scores(
                    bank=bank,
                    label='qwen4_teacher',
                    scores=bank.dense_scores,
                    depth=int(args.candidate_k),
                ),
            }
            results[safe_head_label][bank.name] = group_summary(
                bank=bank,
                rows_by_label=rows_by_label,
                baseline_label=str(args.baseline_label),
                bootstrap_samples=int(args.bootstrap_samples),
                bootstrap_seed=int(args.bootstrap_seed),
            )

    return {
        'banks': {bank.name: summarize_bank(bank) for bank in banks},
        'baseline_label': str(args.baseline_label),
        'candidate_k': int(args.candidate_k),
        'candidate_roots': {bank.name: str(bank.root) for bank in banks},
        'scalar_ablation_request': str(args.scalar_ablation),
        'device': str(device),
        'elapsed_seconds': time.perf_counter() - started,
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'head_checkpoints': head_payloads,
        'head_sources': head_sources,
        'metric_keys': list(METRIC_KEYS),
        'results': results,
        'run_name': str(args.run_name),
    }


def main() -> int:
    args = parse_args()
    summary = evaluate(args)
    write_json(args.output_dir / 'rankstage_l2_atom_transformer_ood_eval_summary.json', summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
