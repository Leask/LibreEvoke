#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import torch

from analyze_rankstage_l2_atom_runtime_gate import (
    DEFAULT_SCALES,
    policy_breakdowns,
    runtime_feature_rows,
    scale_label,
    scale_metric_rows,
    select_fixed_policy,
    select_gate_policy,
    split_group,
    write_json,
)
from eval_rankstage_l2_atom_transformer_reranker import load_head
from eval_rankstage_l2_frozen_atom_head import load_ood_eval_bank, root_label
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_hidden_gate import HiddenGate, parse_scales, score_bank_hidden
from train_rankstage_l2_atom_transformer_reranker import freeze_module


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s45-hidden-gate-eval-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate a saved RankStage-L2 atom hidden admission gate checkpoint.',
    )
    parser.add_argument('--gate-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--head-checkpoint', type=Path)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=512)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--scalar-ablation', default='auto')
    parser.add_argument('--scale', action='append', default=[])
    parser.add_argument(
        '--gate-threshold',
        action='append',
        default=[],
        help='Optional gate thresholds to evaluate. Defaults to checkpoint threshold.',
    )
    parser.add_argument('--seed', type=int, default=42900)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if abs(value) > 1.0e-12 else '0.000000'
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _key in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append(
            '| ' + ' | '.join(format_float(row.get(key, '')) for _title, key in columns) + ' |',
        )
    return lines


def compact_row(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    all_summary = summary['all']
    return {
        'policy': name,
        'rows': all_summary['rows'],
        'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
        'negative_rows': all_summary['negative_rows'],
        'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
        'rank1_demotion_rate': all_summary['rank1_demotion_rate'],
        'large_loss_rate': all_summary['large_loss_rate'],
        'selected_scales': ', '.join(
            f'{key}:{value}'
            for key, value in sorted(summary.get('selected_scale_counts', {}).items())
        ),
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = [
        compact_row(name, value)
        for name, value in summary['policies'].items()
    ]
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- gate_checkpoint: `{summary['gate_checkpoint']}`",
        f"- rows: `{summary['row_count']}`",
        '',
        '## Policies',
        '',
        *markdown_table(
            rows,
            [
                ('policy', 'policy'),
                ('rows', 'rows'),
                ('mean delta', 'mean_delta_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('rank1 demotion', 'rank1_demotion_rate'),
                ('large loss', 'large_loss_rate'),
                ('selected scales', 'selected_scales'),
            ],
        ),
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def predict_gate(
    model: HiddenGate,
    features: torch.Tensor,
    *,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    device: torch.device,
) -> list[float]:
    model.eval()
    with torch.no_grad():
        x = ((features - feature_mean) / feature_std).to(device)
        probs = torch.sigmoid(model(x)).detach().cpu().tolist()
    return [float(value) for value in probs]


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    gate_payload = torch.load(args.gate_checkpoint, map_location='cpu', weights_only=False)
    if gate_payload.get('kind') != 'rankstage_l2_atom_hidden_gate':
        raise ValueError(f'not a hidden gate checkpoint: {args.gate_checkpoint}')

    head_checkpoint = args.head_checkpoint or Path(str(gate_payload['head_checkpoint']))
    init_checkpoint_arg = args.init_checkpoint or Path(str(gate_payload['init_checkpoint']))
    scalar_ablation = (
        str(gate_payload.get('scalar_ablation') or 'bm25')
        if str(args.scalar_ablation) == 'auto'
        else str(args.scalar_ablation)
    )
    scales = parse_scales(args.scale, DEFAULT_SCALES)
    gate_scale = float(gate_payload['scale'])
    if gate_scale not in scales:
        scales.append(gate_scale)
        scales = sorted(set(scales))

    head_label, head, init_checkpoint, _payload = load_head(
        head_checkpoint,
        device,
        delta_scale_override=1.0,
    )
    init_checkpoint = init_checkpoint_arg or init_checkpoint
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)
    freeze_module(head)

    gate_model = HiddenGate(
        input_dim=int(gate_payload['hidden_feature_dim']),
        hidden_dim=int(gate_payload['hidden_dim']),
        dropout=float(gate_payload['dropout']),
    ).to(device)
    gate_model.load_state_dict(gate_payload['model_state'])
    gate_model.eval()
    feature_mean = gate_payload['feature_mean'].float()
    feature_std = gate_payload['feature_std'].float()

    all_rows: list[dict[str, Any]] = []
    feature_chunks: list[torch.Tensor] = []
    banks_summary: dict[str, Any] = {}
    for root_index, root in enumerate(args.candidate_root):
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        banks_summary[bank.name] = {
            'root': str(root),
            'rows': bank.kept_rows,
            'dropped_rows': bank.dropped_rows,
            'split_group': split_group(bank.name),
        }
        scored = score_bank_hidden(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
        )
        rows_by_scale = scale_metric_rows(
            bank=bank,
            scores=scored,
            scales=scales,
            depth=int(args.candidate_k),
        )
        all_rows.extend(
            runtime_feature_rows(
                bank=bank,
                scores=scored,
                rows_by_scale=rows_by_scale,
                scales=scales,
            ),
        )
        feature_chunks.append(scored['features'])

    features = torch.cat(feature_chunks, dim=0).float()
    probs = predict_gate(
        gate_model,
        features,
        feature_mean=feature_mean,
        feature_std=feature_std,
        device=device,
    )
    gate_policy_name = f"loaded_{gate_payload['policy']}"
    thresholds = (
        [float(value) for value in args.gate_threshold]
        if args.gate_threshold
        else [float(gate_payload['threshold'])]
    )
    policies: dict[str, Any] = {}
    for threshold in thresholds:
        threshold_name = f'{gate_policy_name}_t{str(f"{threshold:.2f}").replace(".", "p")}'
        gate_rows = select_gate_policy(
            all_rows,
            probs=probs,
            threshold=float(threshold),
            scale=gate_scale,
            name=threshold_name,
        )
        policies[threshold_name] = policy_breakdowns(gate_rows)
    for scale in scales:
        name = f'fixed_scale_{scale_label(scale).replace(".", "p")}'
        policies[name] = policy_breakdowns(
            select_fixed_policy(all_rows, scale=scale, name=name),
        )

    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'gate_checkpoint': str(args.gate_checkpoint),
        'gate_policy': gate_payload.get('policy'),
        'gate_scale': gate_payload.get('scale'),
        'gate_threshold': gate_payload.get('threshold'),
        'evaluated_gate_thresholds': thresholds,
        'head_checkpoint': str(head_checkpoint),
        'head_label': head_label,
        'init_checkpoint': str(init_checkpoint),
        'scalar_ablation': scalar_ablation,
        'candidate_roots': [str(root) for root in args.candidate_root],
        'banks': banks_summary,
        'row_count': len(all_rows),
        'policies': policies,
        'outputs': {
            'summary_json': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_eval_summary.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_eval_summary.md'),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_hidden_gate_eval_summary.json', summary)
    write_markdown(args.output_dir / 'rankstage_l2_atom_hidden_gate_eval_summary.md', summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'row_count': len(all_rows),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
