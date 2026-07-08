#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m109_diffsae_aligned_train import load_embedding_map
from research_sae_m110_full_corpus_index_eval import load_retriever
from train_rankstage_l2_frozen_atom_head import (
    FEATURE_NAMES,
    AtomRerankHead,
    compute_head_scores,
    freeze_module,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_OUTPUT_DIR = RUNS_ROOT / 'rankstage-l2-s22-ood-head-eval-v2'
METRIC_KEYS = (
    'ndcg@10',
    'ndcg@20',
    'ndcg@100',
    'mrr@10',
    'mrr@20',
    'hit@10',
    'hit@20',
    'hit@100',
    'recall@10',
    'recall@20',
    'recall@100',
    'map@10',
    'map@20',
    'map@100',
)


@dataclass
class OodEvalBank:
    name: str
    root: Path
    query_embeddings: torch.Tensor
    doc_embeddings: torch.Tensor
    bm25_scores: torch.Tensor
    dense_scores: torch.Tensor
    labels: list[list[float]]
    graded_labels: list[list[float]]
    splits: list[str]
    source_families: list[str]
    row_categories: list[str]
    row_ids: list[str]
    query_ids: list[str]
    candidate_doc_ids: list[list[str]]
    candidate_depths: list[int]
    kept_rows: int
    dropped_rows: dict[str, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate trained RankStage-L2 frozen atom heads on OOD candidate '
            'roots without retraining.'
        ),
    )
    parser.add_argument('--head-checkpoint', action='append', type=Path, required=True)
    parser.add_argument('--candidate-root', action='append', type=Path, required=True)
    parser.add_argument('--init-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--candidate-k', type=int, default=20)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42300)
    parser.add_argument('--seed', type=int, default=42300)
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


def root_label(root: Path) -> str:
    parts = root.parts
    if 'validation' in parts:
        prefix = 'validation'
    elif 'test' in parts:
        prefix = 'test'
    elif 'heldout' in root.name:
        prefix = 'heldout'
    else:
        prefix = ''
    label = '_'.join(part for part in (prefix, root.name) if part)
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', label)


def load_ood_eval_bank(
    root: Path,
    *,
    name: str,
    candidate_k: int,
    max_rows: int,
    seed: int,
) -> OodEvalBank:
    raw_rows = read_jsonl_prefix(root / 'candidate_rows.jsonl', max_rows)
    rng = random.Random(seed)
    rng.shuffle(raw_rows)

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
    dropped = {
        'short_candidates': 0,
        'missing_query_embedding': 0,
        'missing_doc_embedding': 0,
        'score_length_mismatch': 0,
        'label_length_mismatch': 0,
    }

    for row in raw_rows:
        doc_ids_full = [str(doc_id) for doc_id in row.get('candidate_doc_ids') or []]
        row_labels = [float(value) for value in row.get('labels') or []]
        if len(doc_ids_full) < candidate_k:
            dropped['short_candidates'] += 1
            continue
        if len(row_labels) < len(doc_ids_full):
            dropped['label_length_mismatch'] += 1
            continue
        dense = [float(value) for value in row.get('dense_scores') or []]
        bm25 = [float(value) for value in row.get('bm25_scores') or []]
        if len(dense) < candidate_k or len(bm25) < candidate_k:
            dropped['score_length_mismatch'] += 1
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

        raw_graded = row.get('graded_labels') or row.get('qrel_grades')
        if isinstance(raw_graded, list) and len(raw_graded) >= len(doc_ids_full):
            row_graded = [float(value) for value in raw_graded[: len(doc_ids_full)]]
        else:
            row_graded = row_labels[: len(doc_ids_full)]

        query_embeddings.append(query_embedding)
        doc_embeddings.append(torch.stack([doc_by_id[doc_id] for doc_id in top_doc_ids]))
        bm25_scores.append(bm25[:candidate_k])
        dense_scores.append(dense[:candidate_k])
        labels.append(row_labels[: len(doc_ids_full)])
        graded_labels.append(row_graded)
        splits.append(str(row.get('split') or 'unknown'))
        source_families.append(str(row.get('source_family') or 'unknown'))
        row_categories.append(str(row.get('row_category') or 'unknown'))
        row_ids.append(str(row.get('id') or len(row_ids)))
        kept_query_ids.append(query_id)
        kept_candidate_doc_ids.append(doc_ids_full)
        candidate_depths.append(len(doc_ids_full))

    if not query_embeddings:
        raise ValueError(f'no usable candidate rows loaded from {root}')

    return OodEvalBank(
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


def dcg(labels: Sequence[float], k: int) -> float:
    total = 0.0
    for index, label in enumerate(labels[:k]):
        total += (math.pow(2.0, max(float(label), 0.0)) - 1.0) / math.log2(index + 2.0)
    return total


def first_positive_rank(labels: Sequence[float], k: int | None = None) -> int | None:
    window = labels if k is None else labels[:k]
    for index, label in enumerate(window, start=1):
        if float(label) > 0.0:
            return index
    return None


def per_query_metrics(
    labels: Sequence[float],
    graded_labels: Sequence[float],
) -> dict[str, float | int | None]:
    binary = [1.0 if float(value) > 0.0 else 0.0 for value in labels]
    graded = [float(value) for value in graded_labels]
    total_relevant = sum(binary)
    output: dict[str, float | int | None] = {
        'first_positive_rank': first_positive_rank(binary),
    }
    for k in (10, 20, 100):
        rank = first_positive_rank(binary, k)
        output[f'hit@{k}'] = 1.0 if rank is not None else 0.0
        output[f'mrr@{k}'] = 1.0 / rank if rank is not None else 0.0
        output[f'recall@{k}'] = (
            sum(binary[:k]) / total_relevant if total_relevant > 0.0 else 0.0
        )
        precision_sum = 0.0
        hits = 0.0
        for index, value in enumerate(binary[:k], start=1):
            if value > 0.0:
                hits += 1.0
                precision_sum += hits / index
        output[f'map@{k}'] = precision_sum / total_relevant if total_relevant > 0.0 else 0.0
        ideal = dcg(sorted(graded, reverse=True), k)
        output[f'ndcg@{k}'] = dcg(graded, k) / ideal if ideal > 0.0 else 0.0
    return output


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {key: 0.0 for key in METRIC_KEYS}
    return {
        key: statistics.fmean(float(row.get(key) or 0.0) for row in rows)
        for key in METRIC_KEYS
    }


def paired_bootstrap(
    baseline_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    *,
    metrics: Sequence[str],
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    if len(baseline_rows) != len(candidate_rows):
        raise ValueError('baseline and candidate rows must have equal lengths')
    n = len(baseline_rows)
    deltas_by_metric = {
        metric: [
            float(candidate.get(metric) or 0.0) - float(baseline.get(metric) or 0.0)
            for baseline, candidate in zip(baseline_rows, candidate_rows)
        ]
        for metric in metrics
    }
    if n == 0:
        return {
            metric: {'mean_delta': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}
            for metric in metrics
        }
    if samples <= 0:
        return {
            metric: {
                'mean_delta': statistics.fmean(deltas),
                'ci95_low': statistics.fmean(deltas),
                'ci95_high': statistics.fmean(deltas),
            }
            for metric, deltas in deltas_by_metric.items()
        }
    rng = random.Random(seed)
    output: dict[str, dict[str, float]] = {}
    for metric, deltas in deltas_by_metric.items():
        means: list[float] = []
        for _sample in range(samples):
            total = 0.0
            for _index in range(n):
                total += deltas[rng.randrange(n)]
            means.append(total / n)
        means.sort()
        low = min(len(means) - 1, max(0, int(0.025 * len(means))))
        high = min(len(means) - 1, max(0, int(0.975 * len(means)) - 1))
        output[metric] = {
            'mean_delta': statistics.fmean(deltas),
            'ci95_low': means[low],
            'ci95_high': means[high],
        }
    return output


def group_values(bank: OodEvalBank) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {'all': list(range(bank.kept_rows))}
    for index, value in enumerate(bank.splits):
        groups.setdefault(f'split:{value}', []).append(index)
    for index, value in enumerate(bank.source_families):
        groups.setdefault(f'family:{value}', []).append(index)
    for index, value in enumerate(bank.row_categories):
        groups.setdefault(f'category:{value}', []).append(index)
    return groups


def ordered_labels_for_scores(
    *,
    labels: Sequence[float],
    graded_labels: Sequence[float],
    scores: Sequence[float],
    depth: int,
) -> tuple[list[float], list[float]]:
    use_depth = min(int(depth), len(labels), len(scores))
    head = list(range(use_depth))
    head.sort(key=lambda index: (-float(scores[index]), index))
    order = head + list(range(use_depth, len(labels)))
    return (
        [float(labels[index]) for index in order],
        [float(graded_labels[index]) for index in order],
    )


def metric_rows_for_scores(
    *,
    bank: OodEvalBank,
    label: str,
    scores: torch.Tensor | None,
    depth: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(bank.kept_rows):
        if scores is None:
            row_labels = bank.labels[index]
            row_graded = bank.graded_labels[index]
        else:
            row_labels, row_graded = ordered_labels_for_scores(
                labels=bank.labels[index],
                graded_labels=bank.graded_labels[index],
                scores=scores[index].tolist(),
                depth=depth,
            )
        row: dict[str, Any] = {
            'candidate_depth': bank.candidate_depths[index],
            'label': label,
            'query_id': bank.query_ids[index],
            'row_category': bank.row_categories[index],
            'row_id': bank.row_ids[index],
            'source_family': bank.source_families[index],
            'split': bank.splits[index],
        }
        row.update(per_query_metrics(row_labels, row_graded))
        rows.append(row)
    return rows


def group_summary(
    *,
    bank: OodEvalBank,
    rows_by_label: dict[str, list[dict[str, Any]]],
    baseline_label: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    groups = group_values(bank)
    output: dict[str, Any] = {}
    for group, indices in sorted(groups.items()):
        label_metrics: dict[str, Any] = {}
        selected_by_label = {
            label: [rows[index] for index in indices]
            for label, rows in rows_by_label.items()
        }
        for label, rows in selected_by_label.items():
            label_metrics[label] = summarize_rows(rows)
        base_rows = selected_by_label[baseline_label]
        deltas = {
            label: {
                key: label_metrics[label][key] - label_metrics[baseline_label][key]
                for key in METRIC_KEYS
            }
            for label in rows_by_label
            if label != baseline_label
        }
        item: dict[str, Any] = {
            'rows': len(indices),
            'metrics': label_metrics,
            f'deltas_vs_{baseline_label}': deltas,
        }
        if group == 'all':
            item[f'bootstrap_vs_{baseline_label}'] = {
                label: paired_bootstrap(
                    base_rows,
                    selected_by_label[label],
                    metrics=METRIC_KEYS,
                    samples=bootstrap_samples,
                    seed=bootstrap_seed,
                )
                for label in rows_by_label
                if label != baseline_label
            }
        output[group] = item
    return output


def summarize_bank(bank: OodEvalBank) -> dict[str, Any]:
    def counts(values: Sequence[str]) -> dict[str, int]:
        output: dict[str, int] = {}
        for value in values:
            output[value] = output.get(value, 0) + 1
        return dict(sorted(output.items()))

    positives = [sum(1 for value in labels if float(value) > 0.0) for labels in bank.labels]
    return {
        'candidate_depth_max': max(bank.candidate_depths),
        'candidate_depth_min': min(bank.candidate_depths),
        'candidate_depth_mean': statistics.fmean(bank.candidate_depths),
        'candidate_k_scored': int(bank.doc_embeddings.shape[1]),
        'd_model': int(bank.query_embeddings.shape[1]),
        'dropped_rows': bank.dropped_rows,
        'kept_rows': bank.kept_rows,
        'positive_count_mean': statistics.fmean(positives),
        'positive_in_top20_rate': statistics.fmean(
            1.0 if any(float(value) > 0.0 for value in labels[:20]) else 0.0
            for labels in bank.labels
        ),
        'row_category_counts': counts(bank.row_categories),
        'source_family_counts': counts(bank.source_families),
        'split_counts': counts(bank.splits),
    }


def load_head(head_checkpoint: Path, device: torch.device) -> tuple[str, AtomRerankHead, Path, dict[str, Any]]:
    payload = torch.load(head_checkpoint, map_location='cpu', weights_only=False)
    feature_names = list(payload.get('feature_names') or FEATURE_NAMES)
    if feature_names != FEATURE_NAMES:
        raise ValueError(
            f'checkpoint feature_names are not compatible with current feature builder: {head_checkpoint}'
        )
    config = dict(payload.get('config') or {})
    state = payload['head_state']
    n_features = int(
        config.get('n_features')
        or (state.get('atom_weight').numel() if state.get('atom_weight') is not None else 16384)
    )
    head = AtomRerankHead(
        feature_names=feature_names,
        mode=str(payload.get('head_mode') or config.get('head_mode') or 'feature_linear'),
        n_features=n_features,
        hidden=int(config.get('head_hidden') or 0),
        dropout=float(config.get('dropout') or 0.0),
    )
    head.load_state_dict(state)
    head.to(device)
    head.eval()
    init_checkpoint = Path(str(config.get('init_checkpoint') or ''))
    label = str(payload.get('run_name') or head_checkpoint.parent.name)
    return label, head, init_checkpoint, payload


def score_bank(
    *,
    head: AtomRerankHead,
    retriever: torch.nn.Module,
    bank: OodEvalBank,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_chunks: list[torch.Tensor] = []
    atom_chunks: list[torch.Tensor] = []
    rows = torch.arange(bank.kept_rows, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, bank.kept_rows, batch_size):
            batch_rows = rows[start: start + batch_size]
            head_scores, atom_scores = compute_head_scores(
                head=head,
                retriever=retriever,
                bank=bank,
                rows=batch_rows,
                device=device,
            )
            head_chunks.append(head_scores.detach().cpu())
            atom_chunks.append(atom_scores.detach().cpu())
    return torch.cat(head_chunks, dim=0), torch.cat(atom_chunks, dim=0)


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
    results: dict[str, Any] = {}
    head_payloads: dict[str, Any] = {}
    head_sources: dict[str, str] = {}

    for head_index, checkpoint in enumerate(args.head_checkpoint):
        head_label, head, init_checkpoint, payload = load_head(checkpoint, device)
        if args.init_checkpoint is not None:
            init_checkpoint = args.init_checkpoint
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
            'checkpoint': str(checkpoint),
            'head_mode': str(payload.get('head_mode') or payload.get('config', {}).get('head_mode')),
            'head_parameters': int(sum(parameter.numel() for parameter in head.parameters())),
            'init_checkpoint': str(init_checkpoint),
            'run_name': head_label,
        }
        results[safe_head_label] = {}

        for bank in banks:
            head_scores, atom_scores = score_bank(
                head=head,
                retriever=retriever,
                bank=bank,
                batch_size=int(args.eval_batch_size),
                device=device,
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
                    scores=head_scores,
                    depth=int(args.candidate_k),
                ),
                'atom_score': metric_rows_for_scores(
                    bank=bank,
                    label='atom_score',
                    scores=atom_scores,
                    depth=int(args.candidate_k),
                ),
                'bm25': metric_rows_for_scores(
                    bank=bank,
                    label='bm25',
                    scores=bank.bm25_scores,
                    depth=int(args.candidate_k),
                ),
                'dense': metric_rows_for_scores(
                    bank=bank,
                    label='dense',
                    scores=bank.dense_scores,
                    depth=int(args.candidate_k),
                ),
            }
            results[safe_head_label][bank.name] = group_summary(
                bank=bank,
                rows_by_label=rows_by_label,
                baseline_label='original',
                bootstrap_samples=int(args.bootstrap_samples),
                bootstrap_seed=int(args.bootstrap_seed),
            )

    return {
        'banks': {bank.name: summarize_bank(bank) for bank in banks},
        'candidate_k': int(args.candidate_k),
        'candidate_roots': {bank.name: str(bank.root) for bank in banks},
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
    write_json(args.output_dir / 'rankstage_l2_ood_head_eval_summary.json', summary)
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'run_name': str(args.run_name),
        'elapsed_seconds': summary['elapsed_seconds'],
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
