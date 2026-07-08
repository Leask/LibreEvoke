#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from eval_rankstage_l2_atom_transformer_reranker import (
    load_head,
    resolve_scalar_ablation,
)
from eval_rankstage_l2_frozen_atom_head import (
    METRIC_KEYS,
    OodEvalBank,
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
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-rootcause-ood-v1'
DEFAULT_BASELINE_LABEL = 'm6e_atom'
PROBE_LABELS = (
    'original',
    'probe_rank',
    'probe_bm25',
    'probe_atom_dot',
    'probe_base_score',
    'probe_teacher_dense',
    'head_model',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a RankStage-L2 OOD root-cause registry and single-feature '
            'probe summary without retraining.'
        ),
    )
    parser.add_argument('--head-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=128)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument(
        '--scalar-ablation',
        default='auto',
        help=(
            'Scalar feature ablation for head scoring. Use auto to honor the '
            'checkpoint config. Built-in groups: none, rank, bm25, all.'
        ),
    )
    parser.add_argument(
        '--delta-scale-override',
        type=float,
        default=None,
        help='Override checkpoint delta_scale at scoring time.',
    )
    parser.add_argument(
        '--gate-apply-rows',
        action='append',
        type=Path,
        default=[],
        help=(
            'Optional rankstage_l2_atom_hidden_gate_apply_rows.jsonl files. '
            'Rows are joined as diagnostic gate_would_accept labels.'
        ),
    )
    parser.add_argument('--large-loss-threshold', type=float, default=-0.05)
    parser.add_argument('--seed', type=int, default=42880)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    return len(rows)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"# {summary['run_name']}",
        '',
        '## Inputs',
        '',
        f"- head_checkpoint: `{summary['head_checkpoint']}`",
        f"- init_checkpoint: `{summary['init_checkpoint']}`",
        f"- scalar_ablation: `{summary['scalar_ablation']}`",
        f"- registry_rows: `{summary['registry_rows']}`",
        f"- registry_path: `{summary['registry_path']}`",
        '',
        '## Probe Summary',
        '',
        '| probe | rows | mean delta ndcg@20 | negative rows | rank1 demotion | large loss |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in summary['probe_summary']:
        lines.append(
            '| {probe} | {rows} | {mean_delta_ndcg20:.6f} | {negative_rows} | '
            '{rank1_demotion_rows} | {large_loss_rows} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## Distribution Alignment',
            '',
            '| group | rows | positive@0 | mean positives | rank1 demotion | large loss |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in summary['distribution_alignment'][:40]:
        lines.append(
            '| {group} | {rows} | {positive_at_0_rate:.6f} | '
            '{mean_positive_count:.6f} | {rank1_demotion_rate:.6f} | '
            '{large_loss_rate:.6f} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## Feature Failure Predictability',
            '',
            '| feature_group | value | rows | failure rate | rank1 demotion | large loss | mean delta ndcg@20 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in summary['feature_failure_predictability'][:60]:
        lines.append(
            '| {feature_group} | {value} | {rows} | {failure_rate:.6f} | '
            '{rank1_demotion_rate:.6f} | {large_loss_rate:.6f} | '
            '{mean_delta_ndcg20:.6f} |'.format(**row),
        )
    lines.extend(
        [
            '',
            '## Coverage Notes',
            '',
        ],
    )
    for note in summary['coverage_notes']:
        lines.append(f"- {note}")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def rate(values: Sequence[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def safe_get_metric(row: dict[str, Any], metric: str) -> float:
    return finite_float(row.get(metric), 0.0)


def stable_desc_order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-finite_float(scores[index]), index))


def top_margin(scores: Sequence[float]) -> float:
    if not scores:
        return 0.0
    ordered = sorted((finite_float(value) for value in scores), reverse=True)
    if len(ordered) < 2:
        return 0.0
    return float(ordered[0] - ordered[1])


def top_index(scores: Sequence[float]) -> int | None:
    if not scores:
        return None
    return stable_desc_order(scores)[0]


def label_at_index(labels: Sequence[float], index: int | None) -> float:
    if index is None or index < 0 or index >= len(labels):
        return 0.0
    return finite_float(labels[index], 0.0)


def positive_rank_in_order(labels: Sequence[float], order: Sequence[int]) -> int | None:
    for rank, index in enumerate(order, start=1):
        if 0 <= index < len(labels) and finite_float(labels[index]) > 0.0:
            return rank
    return None


def positive_position_bucket(first_rank: int | None) -> str:
    if first_rank is None:
        return 'none'
    if first_rank == 1:
        return 'positive@0'
    if 2 <= first_rank <= 5:
        return 'positive@1-4'
    if 6 <= first_rank <= 10:
        return 'positive@5-9'
    if 11 <= first_rank <= 20:
        return 'positive@10-19'
    return 'positive@20+'


def numeric_bucket(value: float, *, low: float, high: float) -> str:
    value = finite_float(value)
    if value < low:
        return f'<{low:g}'
    if value >= high:
        return f'>={high:g}'
    return f'[{low:g},{high:g})'


def source_dataset(source_family: str) -> str:
    text = str(source_family or 'unknown')
    if ':' in text:
        return text.rsplit(':', 1)[-1]
    return text


def infer_label_source(*, row_category: str, root: Path, split: str) -> str:
    text = ' '.join(
        [
            str(row_category or ''),
            str(root),
            str(split or ''),
        ],
    ).lower()
    if 'human' in text:
        return 'human_qrel'
    if 'weak' in text:
        return 'weak_qrel'
    if 'qwen' in text or 'pseudo' in text or 'synthetic' in text:
        return 'qwen_pseudo'
    if 'qrel' in text:
        return 'qrel_unknown'
    return 'unknown'


def split_surface(*, bank: OodEvalBank, row_index: int) -> str:
    text = f'{bank.root} {bank.name} {bank.splits[row_index]}'.lower()
    if 'q1_ood' in text or 'strict' in text or 'test' in text:
        return 'strict_ood'
    if 'train' in text and 'candidate_roots' in text:
        return 'train'
    if 'holdout' in text or 'eval' in text or 'validation' in text:
        return 'id_eval' if 'qwen' in text or 'synthetic' in text else 'domain_transfer'
    return str(bank.splits[row_index] or 'unknown')


def rank_prior_scores(rows: int, candidate_k: int) -> torch.Tensor:
    base = torch.arange(candidate_k, 0, -1, dtype=torch.float32).unsqueeze(0)
    return base.expand(rows, -1).clone()


def load_gate_rows(paths: Sequence[Path]) -> dict[tuple[str, str, str], dict[str, Any]]:
    output: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = (
                    str(row.get('bank') or ''),
                    str(row.get('query_id') or ''),
                    str(row.get('row_id') or ''),
                )
                output[key] = row
                fallback = (
                    '',
                    str(row.get('query_id') or ''),
                    str(row.get('row_id') or ''),
                )
                output.setdefault(fallback, row)
    return output


def lookup_gate_row(
    gate_rows: dict[tuple[str, str, str], dict[str, Any]],
    *,
    bank: OodEvalBank,
    row_index: int,
) -> dict[str, Any] | None:
    keys = (
        (
            bank.name,
            str(bank.query_ids[row_index]),
            str(bank.row_ids[row_index]),
        ),
        (
            '',
            str(bank.query_ids[row_index]),
            str(bank.row_ids[row_index]),
        ),
    )
    for key in keys:
        if key in gate_rows:
            return gate_rows[key]
    return None


def score_bank_detailed(
    *,
    head: AtomSlateTransformer,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
    scalar_ablation: str | None,
) -> dict[str, torch.Tensor]:
    final_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    raw_delta_chunks: list[torch.Tensor] = []
    scalar_chunks: list[torch.Tensor] = []
    query_l0_chunks: list[torch.Tensor] = []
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
            query_z = out.query.z.detach().float()
            doc_z = out.docs.z.detach().float()
            atom_scores = out.scores.detach().float()
            bm25_scores = bank.bm25_scores[batch_rows].to(device)
            raw_scalar = head.scalar_features(
                query_z=query_z,
                doc_z=doc_z,
                atom_scores=atom_scores,
                bm25_scores=bm25_scores,
            )
            payload = head(
                query_z=query_z,
                doc_z=doc_z,
                atom_scores=atom_scores,
                bm25_scores=bm25_scores,
                scalar_ablation=scalar_ablation,
            )
            final_chunks.append(payload['final_scores'].detach().cpu())
            base_chunks.append(payload['base_scores'].detach().cpu())
            atom_chunks.append(atom_scores.detach().cpu())
            raw_delta_chunks.append(payload['raw_delta'].detach().cpu())
            scalar_chunks.append(raw_scalar.detach().cpu())
            query_l0_chunks.append((query_z > 0.0).float().sum(dim=-1).detach().cpu())
    return {
        'head_model': torch.cat(final_chunks, dim=0),
        'base_score': torch.cat(base_chunks, dim=0),
        'm6e_atom': torch.cat(atom_chunks, dim=0),
        'raw_delta': torch.cat(raw_delta_chunks, dim=0),
        'scalar_features': torch.cat(scalar_chunks, dim=0),
        'query_l0': torch.cat(query_l0_chunks, dim=0),
    }


def build_rows_by_label(
    *,
    bank: OodEvalBank,
    scores: dict[str, torch.Tensor],
    candidate_k: int,
) -> dict[str, list[dict[str, Any]]]:
    rank_scores = rank_prior_scores(bank.kept_rows, candidate_k)
    return {
        'original': metric_rows_for_scores(
            bank=bank,
            label='original',
            scores=None,
            depth=candidate_k,
        ),
        'probe_rank': metric_rows_for_scores(
            bank=bank,
            label='probe_rank',
            scores=rank_scores,
            depth=candidate_k,
        ),
        'probe_bm25': metric_rows_for_scores(
            bank=bank,
            label='probe_bm25',
            scores=bank.bm25_scores,
            depth=candidate_k,
        ),
        'probe_atom_dot': metric_rows_for_scores(
            bank=bank,
            label='probe_atom_dot',
            scores=scores['m6e_atom'],
            depth=candidate_k,
        ),
        'm6e_atom': metric_rows_for_scores(
            bank=bank,
            label='m6e_atom',
            scores=scores['m6e_atom'],
            depth=candidate_k,
        ),
        'probe_base_score': metric_rows_for_scores(
            bank=bank,
            label='probe_base_score',
            scores=scores['base_score'],
            depth=candidate_k,
        ),
        'probe_teacher_dense': metric_rows_for_scores(
            bank=bank,
            label='probe_teacher_dense',
            scores=bank.dense_scores,
            depth=candidate_k,
        ),
        'head_model': metric_rows_for_scores(
            bank=bank,
            label='head_model',
            scores=scores['head_model'],
            depth=candidate_k,
        ),
    }


def metric_payload(
    rows_by_label: dict[str, list[dict[str, Any]]],
    *,
    row_index: int,
    baseline_label: str,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    metrics: dict[str, dict[str, float]] = {}
    deltas: dict[str, dict[str, float]] = {}
    baseline = rows_by_label[baseline_label][row_index]
    for label, rows in rows_by_label.items():
        metric_row = rows[row_index]
        metrics[label] = {
            metric: safe_get_metric(metric_row, metric)
            for metric in METRIC_KEYS
        }
        if label != baseline_label:
            deltas[label] = {
                metric: safe_get_metric(metric_row, metric) - safe_get_metric(baseline, metric)
                for metric in METRIC_KEYS
            }
    return metrics, deltas


def scalar_value(
    scalar_features: torch.Tensor,
    row_index: int,
    candidate_index: int,
    feature_name: str,
) -> float:
    feature_index = SCALAR_FEATURE_NAMES.index(feature_name)
    return float(scalar_features[row_index, candidate_index, feature_index])


def build_registry_for_bank(
    *,
    bank: OodEvalBank,
    scores: dict[str, torch.Tensor],
    rows_by_label: dict[str, list[dict[str, Any]]],
    gate_rows: dict[tuple[str, str, str], dict[str, Any]],
    candidate_k: int,
    large_loss_threshold: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    scalar_features = scores['scalar_features']
    for row_index in range(bank.kept_rows):
        labels = [finite_float(value) for value in bank.labels[row_index]]
        top_labels = labels[:candidate_k]
        positive_count = sum(1 for value in labels if value > 0.0)
        original_first_rank = positive_rank_in_order(top_labels, list(range(len(top_labels))))
        bm25_values = bank.bm25_scores[row_index].tolist()
        atom_values = scores['m6e_atom'][row_index].tolist()
        base_values = scores['base_score'][row_index].tolist()
        head_values = scores['head_model'][row_index].tolist()
        teacher_values = bank.dense_scores[row_index].tolist()
        bm25_top = top_index(bm25_values)
        atom_top = top_index(atom_values)
        base_top = top_index(base_values)
        head_top = top_index(head_values)
        teacher_top = top_index(teacher_values)

        metrics, deltas = metric_payload(
            rows_by_label,
            row_index=row_index,
            baseline_label=DEFAULT_BASELINE_LABEL,
        )
        head_delta_ndcg20 = deltas['head_model']['ndcg@20']
        teacher_delta_ndcg20 = deltas['probe_teacher_dense']['ndcg@20']
        head_first = rows_by_label['head_model'][row_index].get('first_positive_rank')
        base_first = rows_by_label[DEFAULT_BASELINE_LABEL][row_index].get('first_positive_rank')
        teacher_first = rows_by_label['probe_teacher_dense'][row_index].get('first_positive_rank')
        bm25_first = rows_by_label['probe_bm25'][row_index].get('first_positive_rank')
        rank1_demotion = bool(
            base_first == 1
            and (head_first is None or int(head_first) > 1)
        )
        large_loss = bool(head_delta_ndcg20 <= float(large_loss_threshold))
        label_source = infer_label_source(
            row_category=bank.row_categories[row_index],
            root=bank.root,
            split=bank.splits[row_index],
        )
        gate_row = lookup_gate_row(gate_rows, bank=bank, row_index=row_index)
        gate_would_accept = (
            bool(gate_row.get('should_rerank'))
            if gate_row is not None and 'should_rerank' in gate_row
            else None
        )
        row_payload: dict[str, Any] = {
            'bank': bank.name,
            'candidate_root': str(bank.root),
            'query_id': bank.query_ids[row_index],
            'row_id': bank.row_ids[row_index],
            'source_family': bank.source_families[row_index],
            'dataset': source_dataset(bank.source_families[row_index]),
            'row_category': bank.row_categories[row_index],
            'split': bank.splits[row_index],
            'surface': split_surface(bank=bank, row_index=row_index),
            'label_source': label_source,
            'candidate_depth': bank.candidate_depths[row_index],
            'candidate_k': candidate_k,
            'positive_count': positive_count,
            'positive_at_0': bool(top_labels and top_labels[0] > 0.0),
            'positive_count_top5': sum(1 for value in top_labels[:5] if value > 0.0),
            'positive_count_top10': sum(1 for value in top_labels[:10] if value > 0.0),
            'positive_at_top5': any(value > 0.0 for value in top_labels[:5]),
            'positive_at_top10': any(value > 0.0 for value in top_labels[:10]),
            'positive_position_bucket': positive_position_bucket(original_first_rank),
            'original_first_positive_rank': original_first_rank,
            'base_first_positive_rank': base_first,
            'bm25_first_positive_rank': bm25_first,
            'teacher_first_positive_rank': teacher_first,
            'head_first_positive_rank': head_first,
            'bm25_top1': finite_float(bm25_values[bm25_top]) if bm25_top is not None else 0.0,
            'bm25_margin_top1_top2': top_margin(bm25_values),
            'bm25_top1_rank': None if bm25_top is None else bm25_top + 1,
            'bm25_top1_is_positive': bool(label_at_index(top_labels, bm25_top) > 0.0),
            'atom_top1': finite_float(atom_values[atom_top]) if atom_top is not None else 0.0,
            'atom_margin_top1_top2': top_margin(atom_values),
            'atom_top1_rank': None if atom_top is None else atom_top + 1,
            'atom_top1_is_positive': bool(label_at_index(top_labels, atom_top) > 0.0),
            'base_top1_is_positive': bool(label_at_index(top_labels, base_top) > 0.0),
            'teacher_top_is_qrel_positive': bool(label_at_index(top_labels, teacher_top) > 0.0),
            'head_top1_is_positive': bool(label_at_index(top_labels, head_top) > 0.0),
            'original_rank1_is_positive': bool(top_labels and top_labels[0] > 0.0),
            'bm25_vs_atom_top_disagree': bool(bm25_top is not None and atom_top is not None and bm25_top != atom_top),
            'bm25_atom_margin_delta': top_margin(bm25_values) - top_margin(atom_values),
            'query_active_atom_count': float(scores['query_l0'][row_index]),
            'doc_l0_original_top1': scalar_value(scalar_features, row_index, 0, 'doc_l0_norm'),
            'doc_l1_original_top1': scalar_value(scalar_features, row_index, 0, 'doc_l1_norm'),
            'overlap_frac_original_top1': scalar_value(scalar_features, row_index, 0, 'overlap_frac'),
            'overlap_mass_original_top1': scalar_value(scalar_features, row_index, 0, 'overlap_mass_norm'),
            'product_mass_original_top1': scalar_value(scalar_features, row_index, 0, 'product_mass_norm'),
            'slate_entropy_bm25': entropy_from_scores(bm25_values),
            'slate_entropy_atom': entropy_from_scores(atom_values),
            'rank1_demotion': rank1_demotion,
            'large_loss': large_loss,
            'student_only_loss': bool(head_delta_ndcg20 < 0.0 and teacher_delta_ndcg20 >= head_delta_ndcg20),
            'teacher_helped_student_hurt': bool(teacher_delta_ndcg20 > 0.0 and head_delta_ndcg20 < 0.0),
            'head_delta_ndcg20_vs_m6e_atom': head_delta_ndcg20,
            'teacher_delta_ndcg20_vs_m6e_atom': teacher_delta_ndcg20,
            'metrics': metrics,
            'deltas_vs_m6e_atom': deltas,
            'gate_would_accept': gate_would_accept,
            'gate_would_reject': None if gate_would_accept is None else not gate_would_accept,
            'gate_probability': (
                finite_float(gate_row.get('gate_probability'))
                if gate_row is not None and 'gate_probability' in gate_row
                else None
            ),
        }
        row_payload['feature_buckets'] = {
            'bm25_margin': numeric_bucket(row_payload['bm25_margin_top1_top2'], low=0.05, high=0.25),
            'atom_margin': numeric_bucket(row_payload['atom_margin_top1_top2'], low=0.05, high=0.25),
            'bm25_atom_margin_delta': numeric_bucket(row_payload['bm25_atom_margin_delta'], low=-0.05, high=0.05),
            'bm25_top1_positive': str(row_payload['bm25_top1_is_positive']),
            'atom_top1_positive': str(row_payload['atom_top1_is_positive']),
            'teacher_top_positive': str(row_payload['teacher_top_is_qrel_positive']),
            'bm25_atom_top_disagree': str(row_payload['bm25_vs_atom_top_disagree']),
            'gate_would_accept': str(row_payload['gate_would_accept']),
            'positive_position_bucket': row_payload['positive_position_bucket'],
        }
        output.append(row_payload)
    return output


def entropy_from_scores(scores: Sequence[float]) -> float:
    if not scores:
        return 0.0
    tensor = torch.tensor([finite_float(value) for value in scores], dtype=torch.float32)
    prob = torch.softmax(tensor, dim=0)
    entropy = -(prob * prob.clamp_min(1.0e-12).log()).sum()
    return float(entropy)


def summarize_distribution(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {'all': list(rows)}
    for key in ('surface', 'split', 'bank', 'source_family', 'row_category', 'label_source'):
        for row in rows:
            groups.setdefault(f'{key}:{row.get(key) or "unknown"}', []).append(row)
    output: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        output.append(
            {
                'group': group,
                'rows': len(group_rows),
                'positive_at_0_rate': rate([bool(row['positive_at_0']) for row in group_rows]),
                'positive_at_top5_rate': rate([bool(row['positive_at_top5']) for row in group_rows]),
                'positive_at_top10_rate': rate([bool(row['positive_at_top10']) for row in group_rows]),
                'mean_positive_count': mean([float(row['positive_count']) for row in group_rows]),
                'rank1_demotion_rate': rate([bool(row['rank1_demotion']) for row in group_rows]),
                'large_loss_rate': rate([bool(row['large_loss']) for row in group_rows]),
                'mean_head_delta_ndcg20': mean([float(row['head_delta_ndcg20_vs_m6e_atom']) for row in group_rows]),
            },
        )
    output.sort(key=lambda row: (0 if row['group'] == 'all' else 1, str(row['group'])))
    return output


def summarize_predictability(
    rows: Sequence[dict[str, Any]],
    *,
    label_filter: set[str],
    table_name: str,
) -> list[dict[str, Any]]:
    selected = [row for row in rows if str(row.get('label_source')) in label_filter]
    groups: dict[str, list[dict[str, Any]]] = {'all': selected}
    for key in ('source_family', 'row_category', 'bank', 'positive_position_bucket'):
        for row in selected:
            groups.setdefault(f'{key}:{row.get(key) or "unknown"}', []).append(row)
    output: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        if not group_rows:
            continue
        output.append(
            {
                'table': table_name,
                'group': group,
                'rows': len(group_rows),
                'p_original_rank1_positive': rate([bool(row['original_rank1_is_positive']) for row in group_rows]),
                'p_bm25_top1_positive': rate([bool(row['bm25_top1_is_positive']) for row in group_rows]),
                'p_atom_top1_positive': rate([bool(row['atom_top1_is_positive']) for row in group_rows]),
                'p_teacher_top_positive': rate([bool(row['teacher_top_is_qrel_positive']) for row in group_rows]),
                'p_head_top1_positive': rate([bool(row['head_top1_is_positive']) for row in group_rows]),
                'mean_bm25_margin': mean([float(row['bm25_margin_top1_top2']) for row in group_rows]),
                'mean_atom_margin': mean([float(row['atom_margin_top1_top2']) for row in group_rows]),
            },
        )
    output.sort(key=lambda row: (-int(row['rows']), str(row['group'])))
    return output


def summarize_feature_failures(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        feature_buckets = dict(row.get('feature_buckets') or {})
        group_values = {
            'source_family': str(row.get('source_family') or 'unknown'),
            'row_category': str(row.get('row_category') or 'unknown'),
            'label_source': str(row.get('label_source') or 'unknown'),
            'surface': str(row.get('surface') or 'unknown'),
            **feature_buckets,
        }
        for feature_group, value in group_values.items():
            grouped.setdefault((feature_group, str(value)), []).append(row)
    output: list[dict[str, Any]] = []
    for (feature_group, value), group_rows in grouped.items():
        output.append(
            {
                'feature_group': feature_group,
                'value': value,
                'rows': len(group_rows),
                'failure_rate': rate([float(row['head_delta_ndcg20_vs_m6e_atom']) < 0.0 for row in group_rows]),
                'rank1_demotion_rate': rate([bool(row['rank1_demotion']) for row in group_rows]),
                'large_loss_rate': rate([bool(row['large_loss']) for row in group_rows]),
                'teacher_helped_student_hurt_rate': rate([bool(row['teacher_helped_student_hurt']) for row in group_rows]),
                'mean_delta_ndcg20': mean([float(row['head_delta_ndcg20_vs_m6e_atom']) for row in group_rows]),
            },
        )
    output.sort(key=lambda row: (-float(row['failure_rate']), -int(row['rows']), str(row['feature_group'])))
    return output


def summarize_probes(
    registry_rows: Sequence[dict[str, Any]],
    *,
    large_loss_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overall: list[dict[str, Any]] = []
    grouped: list[dict[str, Any]] = []
    group_keys = ('bank', 'source_family', 'row_category', 'label_source', 'positive_position_bucket')
    for probe in PROBE_LABELS:
        if probe == DEFAULT_BASELINE_LABEL:
            continue
        deltas = [
            float(row['deltas_vs_m6e_atom'].get(probe, {}).get('ndcg@20', 0.0))
            if probe != 'probe_atom_dot'
            else 0.0
            for row in registry_rows
        ]
        first_ranks = [
            row_first_rank_for_probe(row, probe)
            for row in registry_rows
        ]
        baseline_first = [row.get('base_first_positive_rank') for row in registry_rows]
        demotions = [
            base == 1 and (rank is None or int(rank) > 1)
            for base, rank in zip(baseline_first, first_ranks)
        ]
        overall.append(
            {
                'probe': probe,
                'rows': len(registry_rows),
                'mean_delta_ndcg20': mean(deltas),
                'negative_rows': sum(1 for value in deltas if value < 0.0),
                'rank1_demotion_rows': sum(1 for value in demotions if value),
                'large_loss_rows': sum(1 for value in deltas if value <= float(large_loss_threshold)),
            },
        )
        buckets: dict[str, list[int]] = {}
        for index, row in enumerate(registry_rows):
            for key in group_keys:
                buckets.setdefault(f'{key}:{row.get(key) or "unknown"}', []).append(index)
        for group, indices in buckets.items():
            selected_deltas = [deltas[index] for index in indices]
            selected_demotions = [demotions[index] for index in indices]
            grouped.append(
                {
                    'probe': probe,
                    'group': group,
                    'rows': len(indices),
                    'mean_delta_ndcg20': mean(selected_deltas),
                    'negative_rows': sum(1 for value in selected_deltas if value < 0.0),
                    'rank1_demotion_rows': sum(1 for value in selected_demotions if value),
                    'large_loss_rows': sum(
                        1 for value in selected_deltas if value <= float(large_loss_threshold)
                    ),
                },
            )
    overall.sort(key=lambda row: str(row['probe']))
    grouped.sort(key=lambda row: (str(row['probe']), str(row['group'])))
    return overall, grouped


def row_first_rank_for_probe(row: dict[str, Any], probe: str) -> int | None:
    if probe == 'original' or probe == 'probe_rank':
        return row.get('original_first_positive_rank')
    if probe == 'probe_bm25':
        return row.get('bm25_first_positive_rank')
    if probe == 'probe_atom_dot' or probe == DEFAULT_BASELINE_LABEL:
        return row.get('base_first_positive_rank')
    if probe == 'probe_teacher_dense':
        return row.get('teacher_first_positive_rank')
    if probe == 'head_model':
        return row.get('head_first_positive_rank')
    if probe == 'probe_base_score':
        return row.get('base_first_positive_rank')
    return None


def coverage_notes(rows: Sequence[dict[str, Any]], gate_paths: Sequence[Path]) -> list[str]:
    label_sources = sorted({str(row.get('label_source') or 'unknown') for row in rows})
    notes = [
        f'label_source values are derived heuristically from row_category/root/split: {label_sources}',
        'source-specific atom MI and high-DF atom masking require atom-id activation dumps and are not computed in this registry pass.',
        'doc/query length fields are approximated from active atom counts and scalar doc norms, not raw text token length.',
    ]
    if gate_paths:
        matched = sum(1 for row in rows if row.get('gate_would_accept') is not None)
        notes.append(f'joined hidden-gate diagnostic rows for {matched}/{len(rows)} registry rows.')
    else:
        notes.append('hidden-gate diagnostics were not joined because --gate-apply-rows was not provided.')
    return notes


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    head_label, head, init_checkpoint, payload = load_head(
        args.head_checkpoint,
        device,
        delta_scale_override=args.delta_scale_override,
    )
    if args.init_checkpoint is not None:
        init_checkpoint = args.init_checkpoint
    if not str(init_checkpoint):
        raise ValueError(f'no init checkpoint found for head {args.head_checkpoint}')
    scalar_ablation = resolve_scalar_ablation(str(args.scalar_ablation), payload)
    retriever = load_retriever(init_checkpoint, device=device)
    freeze_module(retriever)
    gate_rows = load_gate_rows(args.gate_apply_rows)

    all_registry_rows: list[dict[str, Any]] = []
    bank_summaries: dict[str, Any] = {}
    for root_index, root in enumerate(args.candidate_root):
        bank = load_ood_eval_bank(
            root,
            name=root_label(root),
            candidate_k=int(args.candidate_k),
            max_rows=int(args.max_rows),
            seed=int(args.seed) + root_index,
        )
        bank_summaries[bank.name] = summarize_bank(bank)
        scores = score_bank_detailed(
            head=head,
            retriever=retriever,
            bank=bank,
            batch_size=int(args.eval_batch_size),
            device=device,
            scalar_ablation=scalar_ablation,
        )
        rows_by_label = build_rows_by_label(
            bank=bank,
            scores=scores,
            candidate_k=int(args.candidate_k),
        )
        all_registry_rows.extend(
            build_registry_for_bank(
                bank=bank,
                scores=scores,
                rows_by_label=rows_by_label,
                gate_rows=gate_rows,
                candidate_k=int(args.candidate_k),
                large_loss_threshold=float(args.large_loss_threshold),
            ),
        )

    registry_path = args.output_dir / 'ood_root_cause_registry.jsonl'
    write_jsonl(registry_path, all_registry_rows)
    probe_summary, probe_group_summary = summarize_probes(
        all_registry_rows,
        large_loss_threshold=float(args.large_loss_threshold),
    )
    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'head_checkpoint': str(args.head_checkpoint),
        'head_label': head_label,
        'init_checkpoint': str(init_checkpoint),
        'candidate_roots': [str(path) for path in args.candidate_root],
        'candidate_k': int(args.candidate_k),
        'max_rows': int(args.max_rows),
        'scalar_ablation': scalar_ablation,
        'scalar_ablation_request': str(args.scalar_ablation),
        'delta_scale_override': args.delta_scale_override,
        'effective_delta_scale': float(head.delta_scale),
        'large_loss_threshold': float(args.large_loss_threshold),
        'gate_apply_rows': [str(path) for path in args.gate_apply_rows],
        'bank_summaries': bank_summaries,
        'registry_rows': len(all_registry_rows),
        'registry_path': str(registry_path),
        'distribution_alignment': summarize_distribution(all_registry_rows),
        'feature_pseudo_label_predictability': summarize_predictability(
            all_registry_rows,
            label_filter={'qwen_pseudo'},
            table_name='feature_to_pseudo_label_predictability',
        ),
        'feature_qrel_predictability': summarize_predictability(
            all_registry_rows,
            label_filter={'human_qrel', 'weak_qrel', 'qrel_unknown', 'unknown'},
            table_name='feature_to_qrel_predictability',
        ),
        'feature_failure_predictability': summarize_feature_failures(all_registry_rows),
        'probe_summary': probe_summary,
        'probe_group_summary': probe_group_summary,
        'coverage_notes': coverage_notes(all_registry_rows, args.gate_apply_rows),
    }
    write_json(args.output_dir / 'ood_root_cause_summary.json', summary)
    write_markdown(args.output_dir / 'ood_root_cause_summary.md', summary)
    return summary


def main() -> int:
    args = parse_args()
    summary = evaluate(args)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'registry_rows': summary['registry_rows'],
                'run_name': summary['run_name'],
                'summary_json': str(args.output_dir / 'ood_root_cause_summary.json'),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
