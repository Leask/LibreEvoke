#!/usr/bin/env python3
"""M415 shared multitask dense-geometry distillation.

M415 extends M414 from per-task training to one shared raw-text student
encoder trained across multiple materialized dense-teacher task roots.
Qrels, posting, and BM25 remain evaluation-only.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

import research_sae_m412_trainable_student_dense_distill as m412
from research_sae_m393_mteb_tail_bm25_eval import (
    build_bm25,
    iter_jsonl,
    load_matrix_rows,
    load_qrels,
    summarize,
    write_json,
)
from research_sae_m397_dense_distilled_posting_encoder import (
    evaluate_exact_dense,
    parse_csv,
    split_queries,
)
from research_sae_m401_structural_dense_tail_distillation import (
    build_targets,
    evaluate_routes,
    make_route,
)
from research_sae_m404_multitask_dense_preservation import resolve_task_roots
from research_sae_m410_encoder_parity_posting import postprocess_encoded
from research_sae_m414_geometry_dense_distill import geometry_losses


DEFAULT_SHARED_ROOT = Path(
    '/home/huoju/leask/runs/'
    'bm25sae-m150-c4-official-beir-df012-v2/all-test',
)
DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m415-shared-geometry-dense-distill')
DEFAULT_TASKS = 'nfcorpus,scifact,fiqa,arguana'
DEFAULT_STUDENT_MODEL = 'BAAI/bge-base-en-v1.5'


@dataclass(frozen=True)
class SampleStats:
    docs_seen: int
    docs_used: int
    queries_seen: int
    queries_used: int
    task: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M415 shared multitask dense-geometry distillation.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--student-model', default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--student-query-prefix', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-batch-size', type=int, default=32)
    parser.add_argument('--project-batch-size', type=int, default=128)
    parser.add_argument('--max-seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=4000)
    parser.add_argument('--max-doc-rows-per-task', type=int, default=8192)
    parser.add_argument('--max-query-rows-per-task', type=int, default=2048)
    parser.add_argument('--query-repeat', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--checkpoint-every-epochs', type=int, default=4)
    parser.add_argument('--head-hidden-dims', default='2048')
    parser.add_argument('--dropout', type=float, default=0.02)
    parser.add_argument('--learning-rate', type=float, default=8.0e-6)
    parser.add_argument('--head-learning-rate', type=float, default=3.0e-4)
    parser.add_argument('--weight-decay', type=float, default=1.0e-5)
    parser.add_argument('--train-last-layers', type=int, default=4)
    parser.add_argument('--cosine-weight', type=float, default=1.0)
    parser.add_argument('--mse-weight', type=float, default=1.0)
    parser.add_argument('--relational-kl-weight', type=float, default=0.10)
    parser.add_argument('--relational-mse-weight', type=float, default=5.0)
    parser.add_argument('--topk-sim-weight', type=float, default=5.0)
    parser.add_argument('--relational-temperature', type=float, default=0.05)
    parser.add_argument('--relational-top-k', type=int, default=8)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--sketch-dims', type=int, default=256)
    parser.add_argument('--prefix', type=int, default=256)
    parser.add_argument('--budget', type=float, default=0.08)
    parser.add_argument('--bm25-budget', type=float, default=0.08)
    parser.add_argument('--bm25-alphas', default='0.10')
    parser.add_argument('--selection-min-k', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--train-query-fraction', type=float, default=0.5)
    parser.add_argument('--projection-query-fraction', type=float, default=0.5)
    parser.add_argument('--eval-rows', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=415)
    parser.add_argument('--report-name', default='m415_shared_geometry_dense.md')
    parser.add_argument('--json-name', default='m415_shared_geometry_dense.json')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m415] {message}', flush=True)


def resolve_m415_task_roots(
    task_names: Sequence[str],
    *,
    shared_root: Path,
) -> list[tuple[str, Path]]:
    """Prefer exact BEIR directory names, then fall back to older aliases."""
    roots: list[tuple[str, Path]] = []
    missing: list[str] = []
    for raw_name in task_names:
        name = raw_name.strip()
        if not name:
            continue
        exact = shared_root / name
        if exact.exists():
            roots.append((name, exact))
            continue
        try:
            roots.extend(resolve_task_roots([name], shared_root=shared_root))
        except FileNotFoundError:
            missing.append(name)
    if missing:
        available = sorted(
            path.name
            for path in shared_root.iterdir()
            if path.is_dir()
        )
        raise FileNotFoundError(
            f'missing task roots: {missing}; available: {available}',
        )
    return roots


def reservoir_sample_rows(
    path: Path,
    *,
    limit: int,
    query: bool,
    rng: np.random.Generator,
) -> tuple[list[m412.TextDenseRow], int, int]:
    rows: list[m412.TextDenseRow] = []
    seen = 0
    dims = 0
    for raw in iter_jsonl(path):
        vector = raw.get('embedding') or []
        text = str(raw.get('text') or '')
        if not isinstance(vector, list) or not vector or not text:
            continue
        target = np.asarray(vector, dtype=np.float32)
        if dims == 0:
            dims = int(target.shape[0])
        elif int(target.shape[0]) != dims:
            raise ValueError(f'{path}: inconsistent embedding dims')
        item = m412.TextDenseRow(text=text, target=target, query=query)
        seen += 1
        if limit <= 0:
            rows.append(item)
            continue
        if len(rows) < limit:
            rows.append(item)
            continue
        replacement = int(rng.integers(0, seen))
        if replacement < limit:
            rows[replacement] = item
    if seen == 0 or dims == 0:
        raise ValueError(f'{path}: no usable embedding rows')
    return rows, seen, dims


def build_multitask_training_rows(
    task_roots: Sequence[tuple[str, Path]],
    *,
    args: argparse.Namespace,
) -> tuple[list[m412.TextDenseRow], list[SampleStats], int]:
    all_rows: list[m412.TextDenseRow] = []
    stats: list[SampleStats] = []
    expected_dims = 0
    for task_name, task_root in task_roots:
        rng = np.random.default_rng(args.seed + sum(ord(ch) for ch in task_name))
        log(f'{task_name}: sample training rows')
        doc_rows, docs_seen, doc_dims = reservoir_sample_rows(
            task_root / 'documents.jsonl',
            limit=args.max_doc_rows_per_task,
            query=False,
            rng=rng,
        )
        query_rows, queries_seen, query_dims = reservoir_sample_rows(
            task_root / 'queries.jsonl',
            limit=args.max_query_rows_per_task,
            query=True,
            rng=rng,
        )
        if doc_dims != query_dims:
            raise ValueError(f'{task_name}: doc/query dims mismatch')
        if expected_dims == 0:
            expected_dims = doc_dims
        elif expected_dims != doc_dims:
            raise ValueError(f'{task_name}: expected {expected_dims}, got {doc_dims}')
        repeated_queries = []
        for _ in range(max(1, args.query_repeat)):
            repeated_queries.extend(query_rows)
        all_rows.extend(doc_rows)
        all_rows.extend(repeated_queries)
        stats.append(
            SampleStats(
                docs_seen=docs_seen,
                docs_used=len(doc_rows),
                queries_seen=queries_seen,
                queries_used=len(query_rows),
                task=task_name,
            ),
        )
    if not all_rows or expected_dims == 0:
        raise ValueError('no training rows collected')
    return all_rows, stats, expected_dims


def train_shared_student(
    rows: Sequence[m412.TextDenseRow],
    *,
    args: argparse.Namespace,
    output_dims: int,
) -> tuple[m412.TrainableDenseStudent, Any, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    device = m412.resolve_torch_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    base_model = AutoModel.from_pretrained(args.student_model)
    m412.configure_trainable_layers(base_model, args.train_last_layers)
    model = m412.TrainableDenseStudent(
        base_model=base_model,
        dropout=args.dropout,
        head_hidden_dims=m412.parse_int_csv(args.head_hidden_dims),
        output_dims=output_dims,
    ).to(device)
    loader = DataLoader(
        m412.TextDenseDataset(rows),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: m412.collate_rows(
            batch,
            tokenizer=tokenizer,
            args=args,
        ),
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(
        m412.build_optimizer_groups(model, args),
        weight_decay=args.weight_decay,
    )
    traces: dict[str, list[float]] = {
        'cosine': [],
        'loss': [],
        'mse': [],
        'relational_kl': [],
        'relational_mse': [],
        'topk_sim': [],
    }
    model.train()
    for epoch in range(args.epochs):
        epoch_values: dict[str, list[float]] = {key: [] for key in traces}
        for batch in loader:
            input_ids, attention_mask, targets = m412.move_batch(batch, device)
            predicted = model(input_ids=input_ids, attention_mask=attention_mask)
            losses = geometry_losses(predicted=predicted, targets=targets, args=args)
            optimizer.zero_grad(set_to_none=True)
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key in traces:
                epoch_values[key].append(float(losses[key].detach().cpu()))
        for key, values_for_key in epoch_values.items():
            traces[key].append(round(float(np.mean(values_for_key)), 8))
        log(
            'epoch '
            f'{epoch + 1}/{args.epochs}: '
            f"loss={traces['loss'][-1]:.6f} "
            f"cos={traces['cosine'][-1]:.6f} "
            f"relkl={traces['relational_kl'][-1]:.6f} "
            f"relmse={traces['relational_mse'][-1]:.6f} "
            f"topk={traces['topk_sim'][-1]:.6f}",
        )
        if (
            args.checkpoint_every_epochs > 0
            and (epoch + 1) % args.checkpoint_every_epochs == 0
        ):
            m412.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                args=args,
            )
    model.cpu()
    model.eval()
    return model, tokenizer, {
        'checkpoint_every_epochs': args.checkpoint_every_epochs,
        'device': str(device),
        'epochs': args.epochs,
        'head_hidden_dims': m412.parse_int_csv(args.head_hidden_dims),
        'loss_weights': {
            'cosine': args.cosine_weight,
            'mse': args.mse_weight,
            'relational_kl': args.relational_kl_weight,
            'relational_mse': args.relational_mse_weight,
            'topk_sim': args.topk_sim_weight,
        },
        'query_repeat': args.query_repeat,
        'relational_temperature': args.relational_temperature,
        'relational_top_k': args.relational_top_k,
        'rows': len(rows),
        'train_last_layers': args.train_last_layers,
        'trainable_parameters': m412.count_trainable_parameters(model),
        'variant': 'shared_geometry_dense_distill',
        **{f'{key}_trace': values for key, values in traces.items()},
    }


def evaluate_task(
    task_root: Path,
    *,
    model: m412.TrainableDenseStudent,
    tokenizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started = time.perf_counter()
    task = task_root.name
    log(f'{task}: load evaluation rows')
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
        f'eval_queries={len(eval_qrels)}',
    )
    targets = build_targets(
        doc_matrix=documents.matrix,
        query_matrix=queries.matrix,
        train_queries=train_queries,
        args=args,
        task=task,
    )
    log(f'{task}: project documents with shared student')
    student_doc_dense = m412.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=documents.texts,
        query=False,
        args=args,
    )
    log(f'{task}: project queries with shared student')
    student_query_dense = m412.project_texts(
        model=model,
        tokenizer=tokenizer,
        texts=queries.texts,
        query=True,
        args=args,
    )
    tensors = postprocess_encoded(
        doc_matrix=student_doc_dense,
        query_matrix=student_query_dense,
        targets=targets,
        args=args,
    )
    diagnostics = {
        'shared_student_dense': {
            'representation': m412.representation_metrics(
                tensors=tensors,
                student_doc_dense=student_doc_dense,
                student_query_dense=student_query_dense,
                teacher_doc_dense=documents.matrix,
                teacher_query_dense=queries.matrix,
                targets=targets,
                args=args,
                seed=args.seed + len(task),
            ),
        },
    }
    log(f'{task}: build BM25 and evaluate routes')
    bm25 = build_bm25(documents.texts, k1=0.9, b=0.4)
    routes = [
        make_route(
            name='m415_teacher_structural_tail',
            doc_rot=targets.doc_rot,
            query_rot=targets.query_rot,
            doc_sketch=targets.doc_sketch,
            query_sketch=targets.query_sketch,
            args=args,
        ),
        make_route(
            name='m415_shared_student_structural_tail',
            doc_rot=tensors.doc_coord,
            query_rot=tensors.query_coord,
            doc_sketch=tensors.doc_sketch,
            query_sketch=tensors.query_sketch,
            args=args,
        ),
    ]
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
        'exact_dense_student': evaluate_exact_dense(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=student_doc_dense,
            query_matrix=student_query_dense,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            top_k=args.top_k,
        ),
    }
    sources.update(
        evaluate_routes(
            doc_ids=documents.ids,
            query_ids=queries.ids,
            doc_matrix=documents.matrix,
            query_matrix=queries.matrix,
            query_texts=queries.texts,
            eval_queries=eval_queries,
            qrels=eval_qrels,
            routes=routes,
            bm25=bm25,
            args=args,
        ),
    )
    return {
        'diagnostics': diagnostics,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sources': sources,
        'split': 'heldout_query_canary',
        'subset': 'default',
        'task': task,
        'task_root': str(task_root),
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    config = payload['config']
    lines = [
        '# M415 Shared Geometry Dense Distillation',
        '',
        'M415 trains one shared raw-text student encoder across multiple',
        'materialized PPLX dense-teacher task roots.  Qrels, posting, and',
        'BM25 are evaluation-only.',
        '',
        '## Config',
        '',
        f"- Shared root: `{config['shared_root']}`",
        f"- Tasks: `{', '.join(config['tasks'])}`",
        f"- Student model: `{config['student_model']}`",
        f"- Rows: `{payload['training']['rows']}`",
        f"- Max docs/task: `{config['max_doc_rows_per_task']}`",
        f"- Max queries/task: `{config['max_query_rows_per_task']}`",
        f"- Query repeat: `{config['query_repeat']}`",
        f"- Epochs: `{config['epochs']}`",
        f"- Train last layers: `{config['train_last_layers']}`",
        f"- Loss weights: `{config['loss_weights']}`",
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
        '## Sampled Training Rows',
        '',
        '| Task | Docs Used / Seen | Queries Used / Seen |',
        '| --- | ---: | ---: |',
    ])
    for row in payload['sample_stats']:
        lines.append(
            f"| `{row['task']}` | {row['docs_used']} / {row['docs_seen']} | "
            f"{row['queries_used']} / {row['queries_seen']} |",
        )
    lines.extend([
        '',
        '## Representation Diagnostics',
        '',
        '| Task | Doc Dense Cos | Query Dense Cos | Doc Active Jaccard | Query Active Jaccard |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for unit in payload['units']:
        row = unit['diagnostics']['shared_student_dense']['representation']
        lines.append(
            f"| `{unit['task']}` | "
            f"{float(row['doc_dense_cosine']):.5f} | "
            f"{float(row['query_dense_cosine']):.5f} | "
            f"{float(row['doc_active_jaccard']):.5f} | "
            f"{float(row['query_active_jaccard']):.5f} |",
        )
    lines.extend([
        '',
        '## Training Diagnostics',
        '',
    ])
    training = payload['training']
    lines.append(f"- Final loss: `{training['loss_trace'][-1]:.6f}`")
    lines.append(f"- Final cosine loss: `{training['cosine_trace'][-1]:.6f}`")
    lines.append(
        f"- Final relational KL: `{training['relational_kl_trace'][-1]:.6f}`",
    )
    lines.append(
        f"- Final relational MSE: `{training['relational_mse_trace'][-1]:.6f}`",
    )
    lines.append(f"- Final top-k sim MSE: `{training['topk_sim_trace'][-1]:.6f}`")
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
    started = time.perf_counter()
    task_roots = resolve_m415_task_roots(
        parse_csv(args.tasks),
        shared_root=args.shared_root,
    )
    rows, sample_stats, output_dims = build_multitask_training_rows(
        task_roots,
        args=args,
    )
    log(f'train shared student rows={len(rows)} dims={output_dims}')
    model, tokenizer, training = train_shared_student(
        rows,
        args=args,
        output_dims=output_dims,
    )
    units = [
        evaluate_task(task_root, model=model, tokenizer=tokenizer, args=args)
        for _name, task_root in task_roots
    ]
    summary = summarize(units)
    for unit in units:
        for source, source_payload in unit['sources'].items():
            for row in summary['unit_rows']:
                if row['task'] == unit['task'] and row['source'] == source:
                    row['teacher_overlap'] = source_payload.get(
                        'teacher_overlap',
                        {},
                    )
                    break
    payload = {
        'config': {
            'device': args.device,
            'epochs': args.epochs,
            'checkpoint_every_epochs': args.checkpoint_every_epochs,
            'head_hidden_dims': args.head_hidden_dims,
            'loss_weights': training['loss_weights'],
            'max_doc_rows_per_task': args.max_doc_rows_per_task,
            'max_query_rows_per_task': args.max_query_rows_per_task,
            'query_repeat': args.query_repeat,
            'relational_temperature': args.relational_temperature,
            'relational_top_k': args.relational_top_k,
            'shared_root': str(args.shared_root),
            'student_model': args.student_model,
            'student_query_prefix': args.student_query_prefix,
            'tasks': [name for name, _root in task_roots],
            'train_last_layers': args.train_last_layers,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'sample_stats': [stat.__dict__ for stat in sample_stats],
        'summary': summary,
        'training': training,
        'units': units,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / args.json_name, payload)
    render_markdown(args.output_root / args.report_name, payload)
    print(payload['summary']['source_macro'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
