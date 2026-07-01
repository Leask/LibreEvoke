#!/usr/bin/env python3
"""M406 qrels-free static-hybrid candidate survival gate."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from research_sae_m393_mteb_tail_bm25_eval import (
    DEFAULT_SHARED_ROOT,
    build_bm25,
    load_matrix_rows,
    load_qrels,
    rows_from_scores,
    score_source,
    select_budget,
    summarize,
    top_indices,
    write_json,
    zscore,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    add_source_stats,
    build_targets,
    evaluate_routes,
    make_route,
    route_scores,
)
from research_sae_m403_dense_vs_bm25_aware import (
    build_rank_groups,
    project_queries,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots
from research_sae_m405_overlap_anchored_query_correction import (
    train_model as train_query_correction,
)


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m406-static-hybrid-survival-gate')
DEFAULT_TASKS = 'FiQA2018'


@dataclass(frozen=True)
class SurvivalExamples:
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray


class SurvivalGate(nn.Module):
    def __init__(self, *, feature_dims: int, hidden_dims: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, hidden_dims),
            nn.GELU(),
            nn.LayerNorm(hidden_dims),
            nn.Linear(hidden_dims, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.model(values).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M406 static-hybrid survival gate.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--hidden-dims', type=int, default=512)
    parser.add_argument('--gate-hidden-dims', type=int, default=64)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--survival-k', type=int, default=1000)
    parser.add_argument('--candidate-sample-k', type=int, default=2048)
    parser.add_argument('--random-sample-k', type=int, default=512)
    parser.add_argument('--dense-pool-k', type=int, default=128)
    parser.add_argument('--structural-pool-k', type=int, default=128)
    parser.add_argument('--bm25-pool-k', type=int, default=128)
    parser.add_argument('--random-negatives', type=int, default=128)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--max-train-groups', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--gate-epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--gate-batch-size', type=int, default=4096)
    parser.add_argument('--project-batch-size', type=int, default=2048)
    parser.add_argument('--learning-rate', type=float, default=2.0e-4)
    parser.add_argument('--gate-learning-rate', type=float, default=8.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--score-weight', type=float, default=0.35)
    parser.add_argument('--listwise-weight', type=float, default=0.80)
    parser.add_argument('--pairwise-weight', type=float, default=0.35)
    parser.add_argument('--dense-anchor-weight', type=float, default=0.35)
    parser.add_argument('--query-anchor-weight', type=float, default=0.15)
    parser.add_argument('--calibration-weight', type=float, default=0.02)
    parser.add_argument('--alpha-prior', type=float, default=0.0)
    parser.add_argument('--static-alpha', type=float, default=0.10)
    parser.add_argument('--teacher-temperature', type=float, default=0.035)
    parser.add_argument('--student-temperature', type=float, default=0.08)
    parser.add_argument('--pairwise-winners', type=int, default=24)
    parser.add_argument('--pairwise-scale', type=float, default=6.0)
    parser.add_argument('--residual-scale', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=406)
    parser.add_argument('--report-name', default='m406_static_hybrid_gate.md')
    parser.add_argument('--json-name', default='m406_static_hybrid_gate.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m406] {message}', flush=True)


def blend_scores(
    structural_scores: np.ndarray,
    bm25_scores: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    return ((1.0 - alpha) * zscore(structural_scores) + alpha * zscore(
        bm25_scores.astype(np.float32),
    )).astype(np.float32)


def candidate_features(
    *,
    admission_scores: np.ndarray,
    tail_scores: np.ndarray,
    bm25_scores: np.ndarray,
    alpha: float,
) -> np.ndarray:
    admission_z = zscore(admission_scores)
    tail_z = zscore(tail_scores)
    bm25_z = zscore(bm25_scores.astype(np.float32))
    blend = ((1.0 - alpha) * tail_z + alpha * bm25_z).astype(np.float32)
    bm25_hit = (bm25_scores > 0.0).astype(np.float32)
    return np.stack(
        [
            admission_z,
            tail_z,
            bm25_z,
            blend,
            tail_z - admission_z,
            tail_z * bm25_z,
            bm25_hit,
        ],
        axis=1,
    ).astype(np.float32)


def build_survival_examples(
    *,
    route: Any,
    bm25: Any,
    query_texts: Sequence[str],
    train_queries: np.ndarray,
    doc_count: int,
    args: argparse.Namespace,
    seed: int,
) -> SurvivalExamples:
    rng = np.random.default_rng(seed)
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    feature_rows = []
    label_rows = []
    weight_rows = []
    query_list = train_queries.tolist()
    if args.max_train_groups > 0 and len(query_list) > args.max_train_groups:
        query_list = sorted(
            rng.choice(
                np.asarray(query_list, dtype=np.int64),
                size=args.max_train_groups,
                replace=False,
            ).tolist(),
        )
    for query_index in query_list:
        query_index = int(query_index)
        candidates = route.heads.candidates(route.query_sparse[query_index])
        if len(candidates) == 0:
            continue
        bm25_scores = bm25.score_query(query_texts[query_index]).astype(np.float32)
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        union = np.asarray(
            sorted(set(candidates.tolist()) | set(bm25_selected.tolist())),
            dtype=np.int64,
        )
        union_tail = route_scores(
            route,
            query_index=query_index,
            doc_indices=union,
        )
        union_blend = blend_scores(
            union_tail,
            bm25_scores[union],
            alpha=args.static_alpha,
        )
        survivor_docs = set(
            int(union[int(i)])
            for i in np.argsort(-union_blend, kind='mergesort')[
                :args.survival_k
            ].tolist()
        )
        admission = (
            route.doc_sparse[candidates] @ route.query_sparse[query_index]
        ).astype(np.float32)
        tail = route_scores(
            route,
            query_index=query_index,
            doc_indices=candidates,
        )
        candidate_blend = blend_scores(
            tail,
            bm25_scores[candidates],
            alpha=args.static_alpha,
        )
        labels = np.asarray(
            [1.0 if int(doc) in survivor_docs else 0.0 for doc in candidates],
            dtype=np.float32,
        )
        positives = np.flatnonzero(labels > 0.0)
        top_blend = top_indices(candidate_blend, top_k=args.candidate_sample_k)
        top_admission = top_indices(admission, top_k=args.candidate_sample_k)
        random_count = min(args.random_sample_k, len(candidates))
        random_rows = rng.choice(
            np.arange(len(candidates), dtype=np.int64),
            size=random_count,
            replace=False,
        )
        selected_rows = np.unique(
            np.concatenate([positives, top_blend, top_admission, random_rows]),
        )
        features = candidate_features(
            admission_scores=admission[selected_rows],
            tail_scores=tail[selected_rows],
            bm25_scores=bm25_scores[candidates[selected_rows]],
            alpha=args.static_alpha,
        )
        selected_labels = labels[selected_rows]
        positive_rate = float(max(labels.mean(), 1.0e-4))
        weights = np.where(
            selected_labels > 0.0,
            min(8.0, 1.0 / positive_rate),
            1.0,
        ).astype(np.float32)
        feature_rows.append(features)
        label_rows.append(selected_labels)
        weight_rows.append(weights)
    if not feature_rows:
        raise ValueError('no M406 survival examples collected')
    return SurvivalExamples(
        features=np.concatenate(feature_rows, axis=0),
        labels=np.concatenate(label_rows, axis=0),
        weights=np.concatenate(weight_rows, axis=0),
    )


def train_gate(
    examples: SurvivalExamples,
    *,
    args: argparse.Namespace,
) -> tuple[SurvivalGate, dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SurvivalGate(
        feature_dims=examples.features.shape[1],
        hidden_dims=args.gate_hidden_dims,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.gate_learning_rate,
        weight_decay=args.weight_decay,
    )
    dataset = TensorDataset(
        torch.tensor(examples.features, dtype=torch.float32),
        torch.tensor(examples.labels, dtype=torch.float32),
        torch.tensor(examples.weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.gate_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    traces: dict[str, list[float]] = {'loss': [], 'positive_rate': []}
    for _epoch in range(args.gate_epochs):
        losses = []
        for features, labels, weights in loader:
            features = features.to(device)
            labels = labels.to(device)
            weights = weights.to(device)
            logits = model(features)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                labels,
                weight=weights,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        traces['loss'].append(round(float(np.mean(losses)), 6))
        traces['positive_rate'].append(round(float(examples.labels.mean()), 6))
    return model.cpu(), {
        'device': str(device),
        'examples': int(len(examples.labels)),
        'feature_dims': int(examples.features.shape[1]),
        **{f'{key}_trace': value for key, value in traces.items()},
    }


def gate_scores(
    model: SurvivalGate,
    features: np.ndarray,
    *,
    batch_size: int = 65536,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.tensor(features[start:start + batch_size])
            logits = model(batch.to(dtype=torch.float32))
            chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def evaluate_admission_routes(
    *,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    query_texts: Sequence[str],
    eval_queries: np.ndarray,
    qrels: dict[str, dict[str, float]],
    routes: Sequence[tuple[str, Any, SurvivalGate]],
    bm25: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_count = len(doc_ids)
    budget_docs = max(args.selection_min_k, int(math.ceil(doc_count * args.budget)))
    bm25_budget_docs = max(
        args.selection_min_k,
        int(math.ceil(doc_count * args.bm25_budget)),
    )
    names = []
    for prefix, _route, _gate in routes:
        names.extend([f'{prefix}_static_admission', f'{prefix}_survival_gate'])
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {
        name: {} for name in names
    }
    touched: dict[str, list[int]] = {name: [] for name in names}
    overlaps: dict[str, list[float]] = {name: [] for name in names}
    for query_index in eval_queries.tolist():
        query_index = int(query_index)
        query_id = query_ids[query_index]
        if query_id not in qrels:
            continue
        dense_scores = doc_matrix @ query_matrix[query_index]
        dense_top = set(int(i) for i in top_indices(dense_scores, top_k=100))
        bm25_scores = bm25.score_query(query_texts[query_index]).astype(np.float32)
        bm25_selected = top_indices(bm25_scores, top_k=bm25_budget_docs)
        for prefix, route, gate in routes:
            candidates = route.heads.candidates(route.query_sparse[query_index])
            if len(candidates) == 0:
                continue
            admission = (
                route.doc_sparse[candidates] @ route.query_sparse[query_index]
            ).astype(np.float32)
            tail = route_scores(
                route,
                query_index=query_index,
                doc_indices=candidates,
            )
            features = candidate_features(
                admission_scores=admission,
                tail_scores=tail,
                bm25_scores=bm25_scores[candidates],
                alpha=args.static_alpha,
            )
            static_scores = features[:, 3]
            gate_values = gate_scores(gate, features)
            for suffix, selector_scores in [
                ('static_admission', static_scores),
                ('survival_gate', gate_values),
            ]:
                name = f'{prefix}_{suffix}'
                selected = select_budget(
                    candidates,
                    selector_scores,
                    budget_docs,
                )
                union = np.asarray(
                    sorted(set(selected.tolist()) | set(bm25_selected.tolist())),
                    dtype=np.int64,
                )
                union_tail = route_scores(
                    route,
                    query_index=query_index,
                    doc_indices=union,
                )
                final_scores = blend_scores(
                    union_tail,
                    bm25_scores[union],
                    alpha=args.static_alpha,
                )
                rankings[name][query_id] = rows_from_scores(
                    doc_ids=doc_ids,
                    doc_indices=union,
                    scores=final_scores,
                    top_k=args.top_k,
                )
                touched[name].append(len(union))
                top = set(
                    int(union[int(i)])
                    for i in np.argsort(-final_scores, kind='mergesort')[
                        :100
                    ].tolist()
                )
                overlaps[name].append(
                    len(dense_top & top) / float(max(len(dense_top), 1)),
                )
    return {
        name: add_source_stats(
            source=name,
            rankings=rankings[name],
            touched=touched[name],
            overlaps=overlaps[name],
            doc_count=doc_count,
            qrels=qrels,
        )
        for name in names
    }


def run_task(task_root: Path, *, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'load {task}')
    documents = load_matrix_rows(task_root / 'documents.jsonl')
    queries = load_matrix_rows(task_root / 'queries.jsonl')
    qrels = load_qrels(
        task_root / 'quality_qrels.json',
        query_ids=set(queries.ids),
        doc_ids=set(documents.ids),
    )
    train_queries, eval_queries = split_queries(
        len(queries.ids),
        fraction=args.train_query_fraction,
        seed=args.seed + sum(ord(ch) for ch in task),
    )
    eval_qrels = {
        queries.ids[int(index)]: qrels[queries.ids[int(index)]]
        for index in eval_queries.tolist()
        if queries.ids[int(index)] in qrels
    }
    log(
        f'{task}: docs={len(documents.ids)} queries={len(queries.ids)} '
        f'train_queries={len(train_queries)} eval_queries={len(eval_queries)}',
    )
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    groups = build_rank_groups(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        targets=targets,
        bm25=bm25,
        query_texts=queries.texts,
        args=args,
        seed=args.seed + len(task),
    )
    log(f'{task}: train M405 query correction')
    query_model, query_training = train_query_correction(
        query_matrix=queries.matrix,
        targets=targets,
        groups=groups,
        args=args,
    )
    query_rot, query_sketch, _alpha = project_queries(
        query_model,
        queries.matrix,
        targets.query_rot,
        targets.query_sketch,
        batch_size=args.project_batch_size,
    )
    teacher_route = make_route(
        name='m406_teacher_structural_tail',
        doc_rot=targets.doc_rot,
        query_rot=targets.query_rot,
        doc_sketch=targets.doc_sketch,
        query_sketch=targets.query_sketch,
        args=args,
    )
    corrected_route = make_route(
        name='m406_m405_query',
        doc_rot=targets.doc_rot,
        query_rot=query_rot,
        doc_sketch=targets.doc_sketch,
        query_sketch=query_sketch,
        args=args,
    )
    gates = {}
    route_specs = []
    for prefix, route in [
        ('m406_teacher', teacher_route),
        ('m406_m405', corrected_route),
    ]:
        log(f'{task}: train {prefix} survival gate')
        examples = build_survival_examples(
            route=route,
            bm25=bm25,
            query_texts=queries.texts,
            train_queries=train_queries,
            doc_count=len(documents.ids),
            args=args,
            seed=args.seed + len(prefix) + len(task),
        )
        gate, training = train_gate(examples, args=args)
        gates[prefix] = training
        route_specs.append((prefix, route, gate))
    sources = {
        'exact_dense_teacher': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    log(f'{task}: evaluate base routes')
    sources.update(
        evaluate_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=[teacher_route, corrected_route],
            bm25=bm25,
            args=args,
        ),
    )
    log(f'{task}: evaluate gate routes')
    sources.update(
        evaluate_admission_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=route_specs,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
        'training': {
            'gates': gates,
            'query_correction': query_training,
        },
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M406 Static-Hybrid Survival Gate',
        '',
        'M406 tests qrels-free admission under a fixed static BM25 blend.',
        '',
        '## Config',
        '',
        f"- Shared root: `{payload['config']['shared_root']}`",
        f"- Tasks: `{', '.join(payload['config']['tasks'])}`",
        f"- Static alpha: `{payload['config']['static_alpha']}`",
        f"- Survival k: `{payload['config']['survival_k']}`",
        f"- Max train groups: `{payload['config']['max_train_groups']}`",
        '',
        '## Macro Mean',
        '',
        '| Source | NDCG@10 | Tasks |',
        '| --- | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['summary']['source_macro'].items(),
        key=lambda item: (-float(item[1]['main_score']), item[0]),
    ):
        lines.append(
            f"| `{source}` | {float(row['main_score']):.5f} | "
            f"{int(row['tasks'])} |",
        )
    lines.extend([
        '',
        '## Unit Rows',
        '',
        '| Task | Source | NDCG@10 | Touch | Dense O@100 | Recall@100 | MRR@20 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['summary']['unit_rows']:
        fanout = row.get('fanout', {})
        overlap = row.get('teacher_overlap', {})
        metrics = row.get('metrics', {})
        lines.append(
            f"| `{row['task']}` | `{row['source']}` | "
            f"{float(row['main_score']):.5f} | "
            f"{float(fanout.get('mean_touched_ratio', 0.0)):.5f} | "
            f"{float(overlap.get('overlap_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('recall_at_100', 0.0)):.5f} | "
            f"{float(metrics.get('mrr_at_20', 0.0)):.5f} | "
            f"{float(metrics.get('map_at_100', 0.0)):.5f} |",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    raw_task_names = parse_csv(args.tasks)
    task_roots = resolve_task_roots(raw_task_names, shared_root=args.shared_root)
    units = [run_task(task_root, args=args) for _name, task_root in task_roots]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get('teacher_overlap', {})
                    break
    payload = {
        'config': {
            'active_dims': args.active_dims,
            'budget': args.budget,
            'max_train_groups': args.max_train_groups,
            'shared_root': str(args.shared_root),
            'sketch_dims': args.sketch_dims,
            'static_alpha': args.static_alpha,
            'survival_k': args.survival_k,
            'tasks': [name for name, _root in task_roots],
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': summary,
        'units': units,
    }
    output_json = args.output_root / args.json_name
    output_md = args.output_root / args.report_name
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
