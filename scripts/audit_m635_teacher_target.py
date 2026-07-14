#!/usr/bin/env python3
"""Audit the teacher target contract for M635/P1.9.

M635 is intentionally not another reranker over frozen P1 rows.  This audit
collects the strongest prior evidence and turns it into an explicit target
contract for the next unified dense-root output compiler.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch


DEFAULT_M549U_JSON = Path(
    'runs/m549u_active_locked_numpy_broad10_seed5532/'
    'm549u_active_locked_numpy_broad10_seed5532.json',
)
DEFAULT_M549U_CHECKPOINT = Path(
    'runs/m549u_active_locked_numpy_broad10_seed5532/'
    'm549u_active_locked_numpy_broad10_seed5532.compiler.pt',
)
DEFAULT_M551_JSON = Path(
    'runs/m551_promoted_resid025_seed551/'
    'm551_locked_broad10_sharp_resid025_seed551.json',
)
DEFAULT_P1P3_MATRIX = Path(
    'runs/m608_p1p3_native_shared15_aligned_dense_v1/'
    'm603_p1_native_p1p3_signed_dot_query_shared15_aligned_dense_matrix.json',
)
DEFAULT_M630_GAP = Path(
    'runs/m630_p1p4_gap_delta_smoke_v1/m630_p1p4_gap_delta_smoke.json',
)
DEFAULT_M633_GAP = Path(
    'runs/m633_p1p7_representation_compiler_smoke_v1/'
    'm633_gap_delta_smoke.json',
)
DEFAULT_M634_GAP = Path(
    'runs/m634_p1p8_compiler_basis_repair_smoke_v1/'
    'm634_gap_delta_smoke.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m635_p1p9_teacher_target_audit_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the M635 teacher-target audit report.',
    )
    parser.add_argument('--m549u-json', type=Path, default=DEFAULT_M549U_JSON)
    parser.add_argument(
        '--m549u-checkpoint',
        type=Path,
        default=DEFAULT_M549U_CHECKPOINT,
    )
    parser.add_argument('--m551-json', type=Path, default=DEFAULT_M551_JSON)
    parser.add_argument('--p1p3-matrix', type=Path, default=DEFAULT_P1P3_MATRIX)
    parser.add_argument('--m630-gap', type=Path, default=DEFAULT_M630_GAP)
    parser.add_argument('--m633-gap', type=Path, default=DEFAULT_M633_GAP)
    parser.add_argument('--m634-gap', type=Path, default=DEFAULT_M634_GAP)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected JSON object')
    return data


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = torch.load(path, map_location='cpu')
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected checkpoint dict')
    return data


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def number(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value)


def macro_row(matrix: dict[str, Any], row_name: str) -> dict[str, float]:
    macro = matrix.get('macro', {})
    row = macro.get(row_name, {})
    if not isinstance(row, dict):
        return {}
    keys = (
        'candidate_upper_bound',
        'dense_overlap_at_100',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    return {key: number(row.get(key)) for key in keys}


def m551_macro(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    source_macro = (
        payload.get('summary', {})
        .get('source_macro', {})
    )
    if not isinstance(source_macro, dict):
        return {}
    result = {}
    for source in ('dense_topk128_sparse',
                   'm551_shared_locked_support_residual_dream_lite'):
        row = source_macro.get(source, {})
        if not isinstance(row, dict):
            continue
        result[source] = {
            'dense_overlap_at_100': number(row.get('dense_overlap_at_100')),
            'map_at_100': number(row.get('map_at_100')),
            'mrr_at_20': number(row.get('mrr_at_20')),
            'ndcg_at_10': number(row.get('ndcg_at_10')),
            'recall_at_100': number(row.get('recall_at_100')),
        }
    return result


def gap_summary(payload: dict[str, Any]) -> dict[str, Any]:
    best = payload.get('best')
    if not isinstance(best, dict):
        decision = payload.get('decision')
        if isinstance(decision, dict):
            return {
                'status': decision.get('status'),
                'reason': decision.get('reason'),
            }
        return {}
    return {
        'best': {
            key: value for key, value in best.items()
            if key != 'delta'
        },
        'delta': best.get('delta', {}),
        'reason': payload.get('reason'),
        'status': payload.get('status'),
    }


def build_contract(
    *,
    m549u_checkpoint: dict[str, Any],
    m549u_json: dict[str, Any],
    m551_json: dict[str, Any],
    p1p3_matrix: dict[str, Any],
    m630_gap: dict[str, Any],
    m633_gap: dict[str, Any],
    m634_gap: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_summary = m549u_checkpoint.get('summary', {})
    checkpoint_training = m549u_checkpoint.get('training', {})
    m549u_summary = m549u_json.get('summary', checkpoint_summary)
    p1p3_a010 = macro_row(p1p3_matrix, 'P1.3-a010')
    p1p3_plain = macro_row(p1p3_matrix, 'P1.3')
    m551 = m551_macro(m551_json)

    target_contract = {
        'primary_target': 'm549u_active_locked_tail_power',
        'input': 'frozen_dense_root_embedding',
        'output': 'dense_derived_signed_posting_support',
        'trainable_scope': [
            'posting_output_layer',
            'small_output_adapter',
        ],
        'forbidden_training_signals': [
            'bm25',
            'qrels_primary',
            'dataset_id',
            'query_id',
            'doc_id',
            'alpha_search',
            'frozen_row_reranking',
        ],
        'allowed_training_signals': [
            'dense_teacher',
            'dense_derived_posting_target',
            'qrels_blind_corpus_rows',
            'qrels_blind_synthetic_corpus',
        ],
        'loss_components': [
            'active_support_membership_top128',
            'signed_support_mass_kl_prefix512',
            'support_cosine',
            'dense_tail_vs_false_head_pairwise_guard',
            'top20_top50_head_preservation_regularizer',
        ],
        'not_training_targets': [
            'P1.3-a010_fixed_alpha_fused_ranking',
            'M630_dense_calibrated_frozen_row_score',
            'M633_M634_artifact_suppression_scores',
        ],
    }

    decision = {
        'status': 'teacher_target_contract_ready',
        'selected_teacher': 'M549U active-locked tail-power compiler',
        'selected_eval_baseline': 'P1.3-a010 native shared15 aligned dense',
        'reason': (
            'M549U is the clean dense-root-to-posting compiler seed; P1.3-a010 '
            'is the native retrieval reference; M630-M634 are stop evidence '
            'against frozen-row scorer/suppression expansion.'
        ),
        'next_step': (
            'Run M635 output compiler smoke with frozen dense root and the '
            'M549U target contract before any BM25 or qrels-facing scorer work.'
        ),
    }

    return {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'evidence': {
            'm549u_checkpoint_config': m549u_checkpoint.get('config', {}),
            'm549u_checkpoint_summary': checkpoint_summary,
            'm549u_json_summary': m549u_summary,
            'm549u_training': {
                'best_epoch': checkpoint_training.get('best_epoch'),
                'best_global_step': checkpoint_training.get('best_global_step'),
                'global_steps': checkpoint_training.get('global_steps'),
                'learned_gamma': checkpoint_training.get('learned_gamma'),
                'train_rows': checkpoint_training.get('train_rows'),
                'trainable_parameters': (
                    checkpoint_training.get('trainable_parameters')
                    or checkpoint_training.get('total_parameters')
                ),
            },
            'm551_bm25_free_candidate_set_signal': m551,
            'p1p3_native_reference': {
                'P1.3': p1p3_plain,
                'P1.3-a010': p1p3_a010,
                'recommendation': p1p3_matrix.get('recommendation'),
            },
            'negative_evidence': {
                'm630': gap_summary(m630_gap),
                'm633': gap_summary(m633_gap),
                'm634': gap_summary(m634_gap),
            },
        },
        'schema': 'm635_teacher_target_audit_v1',
        'target_contract': target_contract,
    }


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, (int, float)):
        return f'{float(value):.{digits}f}'
    return str(value)


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    evidence = payload['evidence']
    m549 = evidence['m549u_checkpoint_summary']
    train = evidence['m549u_training']
    p1p3 = evidence['p1p3_native_reference']['P1.3-a010']
    negative = evidence['negative_evidence']
    contract = payload['target_contract']
    lines = [
        '# M635 / P1.9 Teacher-Target Audit',
        '',
        '## Decision',
        '',
        f"Status: `{payload['decision']['status']}`",
        '',
        payload['decision']['reason'],
        '',
        'M635 should train a generated posting compiler, not a reranker over '
        'frozen P1 rows.',
        '',
        '## Selected Teacher Target',
        '',
        '| Field | Value |',
        '| --- | --- |',
        f"| Teacher | `{payload['decision']['selected_teacher']}` |",
        f"| Input | `{contract['input']}` |",
        f"| Output | `{contract['output']}` |",
        f"| Learned gamma | {fmt(train.get('learned_gamma'), 9)} |",
        f"| Train rows | {train.get('train_rows', 'n/a')} |",
        f"| Trainable parameters | {train.get('trainable_parameters', 'n/a')} |",
        '',
        '## M549U Teacher-Fit Evidence',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| doc active recall | {fmt(m549.get('doc_active_recall'))} |",
        f"| query active recall | {fmt(m549.get('query_active_recall'))} |",
        f"| doc support cosine | {fmt(m549.get('doc_support_cosine'))} |",
        f"| query support cosine | {fmt(m549.get('query_support_cosine'))} |",
        f"| doc support KL | {fmt(m549.get('doc_support_kl'))} |",
        f"| query support KL | {fmt(m549.get('query_support_kl'))} |",
        f"| score Pearson vs M549 | {fmt(m549.get('score_pearson_m549'))} |",
        f"| top100 overlap vs M549 | {fmt(m549.get('top100_overlap_m549'))} |",
        f"| top100 overlap vs dense | {fmt(m549.get('top100_overlap_dense'))} |",
        '',
        '## Native Retrieval Reference',
        '',
        'P1.3-a010 is the retrieval baseline and engineering reference.  It is '
        'not the training target for M635.',
        '',
        '| Metric | P1.3-a010 |',
        '| --- | ---: |',
        f"| CUB | {fmt(p1p3.get('candidate_upper_bound'))} |",
        f"| dense overlap@100 | {fmt(p1p3.get('dense_overlap_at_100'))} |",
        f"| NDCG@10 | {fmt(p1p3.get('ndcg_at_10'))} |",
        f"| MAP@100 | {fmt(p1p3.get('map_at_100'))} |",
        f"| Recall@100 | {fmt(p1p3.get('recall_at_100'))} |",
        f"| MRR@20 | {fmt(p1p3.get('mrr_at_20'))} |",
        '',
        '## Stop Evidence From Recent Frozen-Row Lines',
        '',
        '| Line | Status | Main evidence |',
        '| --- | --- | --- |',
    ]
    for name in ('m630', 'm633', 'm634'):
        row = negative[name]
        delta = row.get('delta', {})
        if delta:
            detail = (
                f"dR={fmt(delta.get('recall_at_100'))}, "
                f"dMAP={fmt(delta.get('map_at_100'))}, "
                f"dO100={fmt(delta.get('dense_overlap_at_100'))}, "
                f"dKL={fmt(delta.get('dense_kl'))}"
            )
        else:
            detail = row.get('reason', 'n/a')
        lines.append(f"| {name.upper()} | `{row.get('status')}` | {detail} |")
    lines.extend([
        '',
        '## Target Contract',
        '',
        'The M635 target is a composite dense-derived posting target:',
        '',
        '- `active_support_membership_top128`: preserve active posting support.',
        '- `signed_support_mass_kl_prefix512`: preserve signed mass shape.',
        '- `support_cosine`: preserve geometry, not only membership.',
        '- `dense_tail_vs_false_head_pairwise_guard`: prevent M633/M634 false '
        'head artifact repeats.',
        '- `top20_top50_head_preservation_regularizer`: protect the retrieval '
        'head before trying Recall recovery.',
        '',
        'Forbidden signals remain BM25, qrels-primary labels, dataset ids, '
        'query/doc ids, alpha search, and frozen-row reranking.',
        '',
        '## Next Step',
        '',
        payload['decision']['next_step'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    m549u_json = load_json(args.m549u_json)
    m549u_checkpoint = load_checkpoint(args.m549u_checkpoint)
    m551_json = load_json(args.m551_json)
    p1p3_matrix = load_json(args.p1p3_matrix)
    m630_gap = load_json(args.m630_gap)
    m633_gap = load_json(args.m633_gap)
    m634_gap = load_json(args.m634_gap)
    payload = build_contract(
        m549u_checkpoint=m549u_checkpoint,
        m549u_json=m549u_json,
        m551_json=m551_json,
        p1p3_matrix=p1p3_matrix,
        m630_gap=m630_gap,
        m633_gap=m633_gap,
        m634_gap=m634_gap,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / 'm635_teacher_target_audit.json'
    report_path = (
        args.report_root / 'docs/research-reports/m0600-m0699/ii42-m635-p1p9-teacher-target-audit-report.md'
    )
    write_json(json_path, payload)
    render_markdown(report_path, payload)
    return payload


def main() -> int:
    run(parse_args())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
