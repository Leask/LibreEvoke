#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/m40/lexical-df-gate-train-eval-current'
    / 'm31_joint_final_ranking_student.pt'
)
DEFAULT_M48_RESULT = (
    REPO_ROOT
    / 'results/sae/m48/selector-holdout-full15'
    / 'm48_selector_holdout.json'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m49/runtime-selector-contract'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Emit the M49 runtime selector contract from M48 evidence.',
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--m48-result', type=Path, default=DEFAULT_M48_RESULT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def load_checkpoint_config(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    return dict(payload['config'])


def profile_contracts() -> dict[str, dict[str, Any]]:
    return {
        'm44_low_cost': {
            'pool_active_dims': 96,
            'export_active_dims': 48,
            'export_fanout_power': 0.25,
            'df_gate_content_mean_df_threshold': 0.12,
            'df_gate_content_high_share_threshold': 0.25,
            'low_sae_weight': 0.40,
            'high_sae_weight': 1.00,
            'role': 'high-fanout fallback and lower-cost baseline',
        },
        'm45_balanced': {
            'pool_active_dims': 128,
            'export_active_dims': 48,
            'export_fanout_power': 0.10,
            'df_gate_content_mean_df_threshold': 0.12,
            'df_gate_content_high_share_threshold': 0.25,
            'low_sae_weight': 0.45,
            'high_sae_weight': 1.00,
            'role': 'available balanced research fallback, inactive in M49',
        },
        'm45_high_quality': {
            'pool_active_dims': 96,
            'export_active_dims': 48,
            'export_fanout_power': 0.15,
            'df_gate_content_mean_df_threshold': 0.12,
            'df_gate_content_high_share_threshold': 0.25,
            'low_sae_weight': 0.45,
            'high_sae_weight': 1.00,
            'role': 'default high-quality profile',
        },
    }


def build_contract(
    *,
    checkpoint_path: Path,
    checkpoint_config: dict[str, Any],
    m48_result_path: Path,
    m48: dict[str, Any],
) -> dict[str, Any]:
    canonical = m48['canonical']
    return {
        'contract_id': 'sae_runtime_selector_m49_v0',
        'status': 'research_contract_not_public_api',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'model': {
            'checkpoint': str(checkpoint_path),
            'encoder_count': 1,
            'encoder_runtime_role': 'text -> support/value logits',
            'checkpoint_config': checkpoint_config,
            'dense_embedding_dependency_claim': 'not_removed_for_product_claims',
        },
        'runtime_inputs': {
            'query_text': 'utf-8 text',
            'bm25_posting_stats': [
                'content_mean_df',
                'content_high_df_share',
                'bm25_concentration',
            ],
            'sae_posting_stats': [
                'predicted_sae_postings from selected query atoms',
                'predicted_candidate_docs from selected query atoms',
            ],
        },
        'profiles': profile_contracts(),
        'selector': {
            'name': 'fanout_to_m44',
            'version': 'm46_m48_canonical',
            'signal_profile': 'm45_high_quality',
            'signal': 'predicted_sae_postings',
            'threshold': 3000.0,
            'if_greater_or_equal': 'm44_low_cost',
            'otherwise': 'm45_high_quality',
            'requires_dataset_id': False,
            'requires_qrels': False,
            'requires_query_time_dense_embedding': False,
            'requires_multiple_encoders': False,
        },
        'scoring': {
            'bm25_weight': 1.0,
            'sae_weight_rule': (
                'profile low/high SAE weight selected by lexical-DF broadness'
            ),
            'score_surface': 'BM25 token atoms + SAE latent atoms',
            'physical_engine_target': 'single source-blind evidence-atom index',
        },
        'current_evidence': {
            'source': str(m48_result_path),
            'canonical_mean': canonical['mean'],
            'canonical_physical_means': canonical['physical_means'],
            'canonical_hard_datasets': canonical['hard_datasets'],
            'selected_counts': canonical['selected_counts'],
            'lodo_canonical_count': sum(
                1
                for row in m48['lodo']
                if row['selected_policy']
                == 'fanout_to_m44|df=0.12|fanout=3000|bm25=0.10'
            ),
            'lodo_total': len(m48['lodo']),
            'family_holdout': m48['families'],
        },
        'non_goals': [
            'no SQL/API freeze',
            'no mutable index or maintenance design',
            'no dense-removal product claim',
            'no real-workload quality claim without qrels or proxy-qrels',
        ],
    }


def render_markdown(contract: dict[str, Any], path: Path) -> None:
    model = contract['model']
    selector = contract['selector']
    evidence = contract['current_evidence']
    mean = evidence['canonical_mean']
    physical = evidence['canonical_physical_means']
    trec = evidence['canonical_hard_datasets']['trec-covid']
    lines = [
        '# SAE M49 Runtime Selector Contract',
        '',
        f"- `contract_id`: `{contract['contract_id']}`",
        f"- `status`: `{contract['status']}`",
        '',
        '## Runtime Shape',
        '',
        '```text',
        'query text',
        '-> one text-to-atoms encoder',
        '-> support/value logits',
        '-> runtime-safe fanout selector',
        '-> selected export profile',
        '-> unified evidence-atom sparse search',
        '```',
        '',
        '## Model',
        '',
        f"- `checkpoint`: `{model['checkpoint']}`",
        f"- `encoder_count`: `{model['encoder_count']}`",
        f"- `latent_dims`: `{model['checkpoint_config']['latent_dims']}`",
        f"- `feature_mode`: `{model['checkpoint_config']['feature_mode']}`",
        f"- `max_tokens`: `{model['checkpoint_config']['max_tokens']}`",
        '',
        '## Selector',
        '',
        f"- `name`: `{selector['name']}`",
        f"- `signal_profile`: `{selector['signal_profile']}`",
        f"- `signal`: `{selector['signal']}`",
        f"- `threshold`: `{selector['threshold']:.0f}`",
        f"- `if_greater_or_equal`: `{selector['if_greater_or_equal']}`",
        f"- `otherwise`: `{selector['otherwise']}`",
        '',
        '## Profiles',
        '',
        '| Profile | Pool | Export | Fanout power | Low SAE | High SAE | Role |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for name, profile in contract['profiles'].items():
        lines.append(
            f'| `{name}` | {profile["pool_active_dims"]} | '
            f'{profile["export_active_dims"]} | '
            f'{profile["export_fanout_power"]:.2f} | '
            f'{profile["low_sae_weight"]:.2f} | '
            f'{profile["high_sae_weight"]:.2f} | {profile["role"]} |'
        )
    lines.extend(
        [
            '',
            '## Evidence',
            '',
            '| Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings |',
            '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            (
                f'| {mean["recall@100"]:.6f} | {mean["mrr@20"]:.6f} | '
                f'{mean["ndcg@10"]:.6f} | {mean["map@100"]:.6f} | '
                f'{trec["map@100"]:.6f} | '
                f'{physical["candidate_docs"]:.3f} | '
                f'{physical["sae_postings"]:.3f} |'
            ),
            '',
            '## Holdout Summary',
            '',
            (
                f"- LODO selected canonical in "
                f"`{evidence['lodo_canonical_count']}/{evidence['lodo_total']}` "
                'splits.'
            ),
            '- Family holdout found no clear replacement that dominates canonical.',
            '',
            '## Non-Goals',
            '',
        ]
    )
    for item in contract['non_goals']:
        lines.append(f'- {item}')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    checkpoint_config = load_checkpoint_config(args.checkpoint)
    m48 = read_json(args.m48_result)
    contract = build_contract(
        checkpoint_path=args.checkpoint,
        checkpoint_config=checkpoint_config,
        m48_result_path=args.m48_result,
        m48=m48,
    )
    write_json(args.output_dir / 'sae_runtime_selector_contract.json', contract)
    render_markdown(
        contract,
        args.output_dir / 'sae_runtime_selector_contract.md',
    )
    print(f'wrote M49 runtime selector contract -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
