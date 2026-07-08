#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from eval_rankstage_l2_atom_hidden_gate import predict_gate
from eval_rankstage_l2_atom_transformer_reranker import load_head
from eval_rankstage_l2_frozen_atom_head import (
    OodEvalBank,
    group_summary,
    metric_rows_for_scores,
    root_label,
    summarize_bank,
)
from research_sae_m109_diffsae_aligned_train import load_embedding_map
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_atom_hidden_gate import HiddenGate, score_bank_hidden
from train_rankstage_l2_atom_transformer_reranker import freeze_module


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/rankstage-l2-s49-apply-v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply a saved RankStage-L2 atom hidden gate and export final rerank orders.',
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
    parser.add_argument('--scale', type=float)
    parser.add_argument(
        '--gate-threshold',
        type=float,
        help='Gate threshold. Defaults to the checkpoint threshold when omitted.',
    )
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def read_jsonl_prefix(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def jsonl_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open('w', encoding='utf-8')


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def zero_list(length: int) -> list[float]:
    return [0.0 for _ in range(length)]


def score_list(row: dict[str, Any], key: str, length: int) -> tuple[list[float], bool]:
    raw = row.get(key)
    if isinstance(raw, list) and len(raw) >= length:
        return [finite_float(value) for value in raw[:length]], True
    return zero_list(length), False


def labels_list(row: dict[str, Any], length: int) -> tuple[list[float], bool]:
    raw = row.get('labels')
    if isinstance(raw, list) and len(raw) >= length:
        return [finite_float(value) for value in raw[:length]], True
    return zero_list(length), False


def graded_list(row: dict[str, Any], labels: Sequence[float], length: int) -> list[float]:
    raw = row.get('graded_labels') or row.get('qrel_grades')
    if isinstance(raw, list) and len(raw) >= length:
        return [finite_float(value) for value in raw[:length]]
    return [float(value) for value in labels[:length]]


def load_apply_bank(
    root: Path,
    *,
    name: str,
    candidate_k: int,
    max_rows: int,
) -> tuple[OodEvalBank, list[bool]]:
    raw_rows = read_jsonl_prefix(root / 'candidate_rows.jsonl', max_rows)
    query_ids = {str(row['query_id']) for row in raw_rows if row.get('query_id')}
    doc_ids = {
        str(doc_id)
        for row in raw_rows
        for doc_id in (row.get('candidate_doc_ids') or [])[:candidate_k]
    }
    query_by_id = load_embedding_map(root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(root / 'documents.jsonl', doc_ids)

    query_embeddings: list[torch.Tensor] = []
    doc_embeddings: list[torch.Tensor] = []
    bm25_scores: list[list[float]] = []
    dense_scores: list[list[float]] = []
    labels: list[list[float]] = []
    graded_labels: list[list[float]] = []
    splits: list[str] = []
    source_families: list[str] = []
    row_categories: list[str] = []
    row_ids: list[str] = []
    kept_query_ids: list[str] = []
    kept_candidate_doc_ids: list[list[str]] = []
    candidate_depths: list[int] = []
    label_available: list[bool] = []
    dropped = {
        'short_candidates': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'missing_bm25_scores': 0,
    }

    for raw_index, row in enumerate(raw_rows):
        doc_ids_full = [str(doc_id) for doc_id in row.get('candidate_doc_ids') or []]
        if len(doc_ids_full) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        query_id = str(row.get('query_id') or '')
        query_embedding = query_by_id.get(query_id)
        if query_embedding is None:
            dropped['missing_query_embedding'] += 1
            continue
        top_doc_ids = doc_ids_full[:candidate_k]
        missing_docs = [doc_id for doc_id in top_doc_ids if doc_id not in doc_by_id]
        if missing_docs:
            dropped['missing_doc_embedding'] += 1
            continue
        bm25, has_bm25 = score_list(row, 'bm25_scores', candidate_k)
        if not has_bm25:
            dropped['missing_bm25_scores'] += 1
            continue
        dense, _has_dense = score_list(row, 'dense_scores', candidate_k)
        row_labels, has_labels = labels_list(row, len(doc_ids_full))
        row_graded = graded_list(row, row_labels, len(doc_ids_full))

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in top_doc_ids]))
        bm25_scores.append(bm25)
        dense_scores.append(dense)
        labels.append(row_labels)
        graded_labels.append(row_graded)
        splits.append(str(row.get('split') or 'unknown'))
        source_families.append(str(row.get('source_family') or 'unknown'))
        row_categories.append(str(row.get('row_category') or 'unknown'))
        row_ids.append(str(row.get('id') or row.get('row_id') or raw_index))
        kept_query_ids.append(query_id)
        kept_candidate_doc_ids.append(doc_ids_full)
        candidate_depths.append(len(doc_ids_full))
        label_available.append(has_labels)

    if not query_embeddings:
        raise ValueError(f'no usable candidate rows loaded from {root}')

    bank = OodEvalBank(
        name=name,
        root=root,
        query_embeddings=torch.stack(query_embeddings),
        doc_embeddings=torch.stack(doc_embeddings),
        bm25_scores=torch.tensor(bm25_scores, dtype=torch.float32),
        dense_scores=torch.tensor(dense_scores, dtype=torch.float32),
        labels=labels,
        graded_labels=graded_labels,
        splits=splits,
        source_families=source_families,
        row_categories=row_categories,
        row_ids=row_ids,
        query_ids=kept_query_ids,
        candidate_doc_ids=kept_candidate_doc_ids,
        candidate_depths=candidate_depths,
        kept_rows=len(row_ids),
        dropped_rows=dropped,
    )
    return bank, label_available


def stable_desc_order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def scale_label(scale: float) -> str:
    return f'{float(scale):.2f}'


def build_selected_scores(
    scored: dict[str, torch.Tensor],
    *,
    probabilities: Sequence[float],
    threshold: float,
    scale: float,
) -> torch.Tensor:
    atom_scores = scored['atom_scores'].float()
    rerank_scores = scored['base_scores'].float() + float(scale) * scored['unit_delta'].float()
    gate = torch.tensor(
        [float(probability) >= float(threshold) for probability in probabilities],
        dtype=torch.bool,
    ).unsqueeze(-1)
    return torch.where(gate, rerank_scores, atom_scores)


def export_rows(
    *,
    bank: OodEvalBank,
    scored: dict[str, torch.Tensor],
    selected_scores: torch.Tensor,
    probabilities: Sequence[float],
    threshold: float,
    scale: float,
    label_available: Sequence[bool],
    row_handle,
    candidate_handle,
) -> dict[str, Any]:
    selected_scale_rerank = scale_label(scale)
    selected_scale_noop = scale_label(0.0)
    rerank_rows = 0
    top_changed_rows = 0
    for row_index in range(bank.kept_rows):
        probability = float(probabilities[row_index])
        should_rerank = probability >= float(threshold)
        if should_rerank:
            rerank_rows += 1
        top_doc_ids = bank.candidate_doc_ids[row_index][: selected_scores.shape[1]]
        tail_doc_ids = bank.candidate_doc_ids[row_index][selected_scores.shape[1] :]
        final_scores = selected_scores[row_index].tolist()
        order = stable_desc_order(final_scores)
        original_top_doc_id = top_doc_ids[0] if top_doc_ids else ''
        selected_top_doc_id = top_doc_ids[order[0]] if order else original_top_doc_id
        if selected_top_doc_id != original_top_doc_id:
            top_changed_rows += 1
        selected_scale = selected_scale_rerank if should_rerank else selected_scale_noop
        ordered_top_doc_ids = [top_doc_ids[index] for index in order]
        row_payload = {
            'bank': bank.name,
            'candidate_root': str(bank.root),
            'row_index': row_index,
            'row_id': bank.row_ids[row_index],
            'query_id': bank.query_ids[row_index],
            'split': bank.splits[row_index],
            'source_family': bank.source_families[row_index],
            'row_category': bank.row_categories[row_index],
            'candidate_depth': bank.candidate_depths[row_index],
            'scored_candidate_count': len(top_doc_ids),
            'label_available': bool(label_available[row_index]),
            'gate_probability': probability,
            'gate_threshold': float(threshold),
            'should_rerank': should_rerank,
            'selected_scale': selected_scale,
            'selected_score_policy': (
                f'base_plus_delta_scale_{selected_scale}'
                if should_rerank
                else 'm6e_atom_noop'
            ),
            'original_top_doc_id': original_top_doc_id,
            'selected_top_doc_id': selected_top_doc_id,
            'top_changed': selected_top_doc_id != original_top_doc_id,
            'ordered_top_doc_ids': ordered_top_doc_ids,
            'final_order_doc_ids': ordered_top_doc_ids + tail_doc_ids,
            'ordered_top_scores': [float(final_scores[index]) for index in order],
        }
        row_handle.write(json.dumps(row_payload, ensure_ascii=False, sort_keys=True) + '\n')

        for final_rank, candidate_index in enumerate(order, start=1):
            candidate_payload = {
                'bank': bank.name,
                'candidate_root': str(bank.root),
                'row_index': row_index,
                'row_id': bank.row_ids[row_index],
                'query_id': bank.query_ids[row_index],
                'doc_id': top_doc_ids[candidate_index],
                'original_rank': candidate_index + 1,
                'final_rank': final_rank,
                'gate_probability': probability,
                'gate_threshold': float(threshold),
                'should_rerank': should_rerank,
                'selected_scale': selected_scale,
                'final_score': float(selected_scores[row_index, candidate_index]),
                'atom_score': float(scored['atom_scores'][row_index, candidate_index]),
                'base_score': float(scored['base_scores'][row_index, candidate_index]),
                'unit_delta': float(scored['unit_delta'][row_index, candidate_index]),
                'bm25_score': float(bank.bm25_scores[row_index, candidate_index]),
            }
            candidate_handle.write(
                json.dumps(candidate_payload, ensure_ascii=False, sort_keys=True) + '\n',
            )
    return {
        'rows': bank.kept_rows,
        'rerank_rows': rerank_rows,
        'noop_rows': bank.kept_rows - rerank_rows,
        'rerank_rate': rerank_rows / bank.kept_rows if bank.kept_rows else 0.0,
        'top_changed_rows': top_changed_rows,
        'top_changed_rate': top_changed_rows / bank.kept_rows if bank.kept_rows else 0.0,
        'mean_gate_probability': (
            sum(float(value) for value in probabilities) / len(probabilities)
            if probabilities
            else 0.0
        ),
        'min_gate_probability': min((float(value) for value in probabilities), default=0.0),
        'max_gate_probability': max((float(value) for value in probabilities), default=0.0),
    }


def labeled_metrics(
    bank: OodEvalBank,
    *,
    scored: dict[str, torch.Tensor],
    selected_scores: torch.Tensor,
) -> dict[str, Any] | None:
    rows_by_label = {
        'm6e_atom': metric_rows_for_scores(
            bank=bank,
            label='m6e_atom',
            scores=scored['atom_scores'],
            depth=int(selected_scores.shape[1]),
        ),
        'selected': metric_rows_for_scores(
            bank=bank,
            label='selected',
            scores=selected_scores,
            depth=int(selected_scores.shape[1]),
        ),
    }
    return group_summary(
        bank=bank,
        rows_by_label=rows_by_label,
        baseline_label='m6e_atom',
        bootstrap_samples=0,
        bootstrap_seed=0,
    )


def compact_metric(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    all_group = metrics['all']
    selected = all_group['metrics']['selected']
    baseline = all_group['metrics']['m6e_atom']
    delta = all_group['deltas_vs_m6e_atom']['selected']
    return {
        'rows': all_group['rows'],
        'baseline_ndcg@20': baseline['ndcg@20'],
        'selected_ndcg@20': selected['ndcg@20'],
        'delta_ndcg@20': delta['ndcg@20'],
        'delta_mrr@20': delta['mrr@20'],
        'delta_hit@20': delta['hit@20'],
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# {summary['run_name']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- gate_checkpoint: `{summary['gate_checkpoint']}`",
        f"- threshold: `{summary['gate_threshold']}`",
        f"- scale: `{summary['scale']}`",
        f"- scalar_ablation: `{summary['scalar_ablation']}`",
        f"- row_output: `{summary['outputs']['rows_jsonl']}`",
        f"- candidate_output: `{summary['outputs']['candidates_jsonl']}`",
        '',
        '| bank | rows | rerank rows | rerank rate | top changed | mean gate prob | ΔNDCG@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for bank_name, bank_summary in summary['banks'].items():
        apply_summary = bank_summary['apply_summary']
        metric_summary = bank_summary.get('metric_summary') or {}
        delta = metric_summary.get('delta_ndcg@20', '')
        if isinstance(delta, float):
            delta_text = f'{delta:+.6f}'
        else:
            delta_text = ''
        lines.append(
            f"| {bank_name} | {apply_summary['rows']} | {apply_summary['rerank_rows']} | "
            f"{apply_summary['rerank_rate']:.4f} | {apply_summary['top_changed_rate']:.4f} | "
            f"{apply_summary['mean_gate_probability']:.6f} | {delta_text} |",
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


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
    scale = float(args.scale if args.scale is not None else gate_payload['scale'])
    threshold = float(
        args.gate_threshold
        if args.gate_threshold is not None
        else gate_payload['threshold']
    )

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

    rows_path = args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_rows.jsonl'
    candidates_path = args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_candidates.jsonl'
    banks_summary: dict[str, Any] = {}
    total_rows = 0
    total_rerank_rows = 0
    total_top_changed_rows = 0

    with jsonl_writer(rows_path) as row_handle, jsonl_writer(candidates_path) as candidate_handle:
        for root in args.candidate_root:
            bank, label_available = load_apply_bank(
                root,
                name=root_label(root),
                candidate_k=int(args.candidate_k),
                max_rows=int(args.max_rows),
            )
            scored = score_bank_hidden(
                head=head,
                retriever=retriever,
                bank=bank,
                batch_size=int(args.eval_batch_size),
                device=device,
                scalar_ablation=scalar_ablation,
            )
            probabilities = predict_gate(
                gate_model,
                scored['features'].float(),
                feature_mean=feature_mean,
                feature_std=feature_std,
                device=device,
            )
            selected_scores = build_selected_scores(
                scored,
                probabilities=probabilities,
                threshold=threshold,
                scale=scale,
            )
            apply_summary = export_rows(
                bank=bank,
                scored=scored,
                selected_scores=selected_scores,
                probabilities=probabilities,
                threshold=threshold,
                scale=scale,
                label_available=label_available,
                row_handle=row_handle,
                candidate_handle=candidate_handle,
            )
            total_rows += int(apply_summary['rows'])
            total_rerank_rows += int(apply_summary['rerank_rows'])
            total_top_changed_rows += int(apply_summary['top_changed_rows'])
            metrics = (
                labeled_metrics(bank, scored=scored, selected_scores=selected_scores)
                if all(label_available)
                else None
            )
            banks_summary[bank.name] = {
                'root': str(root),
                'bank': summarize_bank(bank),
                'label_available_rows': sum(1 for value in label_available if value),
                'apply_summary': apply_summary,
                'metric_summary': compact_metric(metrics),
                'metrics': metrics,
            }

    summary = {
        'run_name': str(args.run_name),
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'device': str(device),
        'gate_checkpoint': str(args.gate_checkpoint),
        'gate_policy': gate_payload.get('policy'),
        'gate_threshold': threshold,
        'checkpoint_threshold': gate_payload.get('threshold'),
        'scale': scale,
        'checkpoint_scale': gate_payload.get('scale'),
        'head_checkpoint': str(head_checkpoint),
        'head_label': head_label,
        'init_checkpoint': str(init_checkpoint),
        'scalar_ablation': scalar_ablation,
        'candidate_k': int(args.candidate_k),
        'candidate_roots': [str(root) for root in args.candidate_root],
        'row_count': total_rows,
        'rerank_rows': total_rerank_rows,
        'noop_rows': total_rows - total_rerank_rows,
        'rerank_rate': total_rerank_rows / total_rows if total_rows else 0.0,
        'top_changed_rows': total_top_changed_rows,
        'top_changed_rate': total_top_changed_rows / total_rows if total_rows else 0.0,
        'banks': banks_summary,
        'outputs': {
            'summary_json': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_summary.json'),
            'summary_md': str(args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_summary.md'),
            'rows_jsonl': str(rows_path),
            'candidates_jsonl': str(candidates_path),
        },
    }
    write_json(args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_summary.json', summary)
    write_markdown(args.output_dir / 'rankstage_l2_atom_hidden_gate_apply_summary.md', summary)
    print(
        json.dumps(
            {
                'elapsed_seconds': summary['elapsed_seconds'],
                'output_dir': str(args.output_dir),
                'row_count': total_rows,
                'rerank_rows': total_rerank_rows,
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
