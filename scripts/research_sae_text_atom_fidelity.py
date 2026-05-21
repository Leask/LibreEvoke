#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_aim import (
    add_aim_args,
    close_aim_run,
    make_aim_run,
    track_aim_metrics,
)
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    write_json,
)
from research_sae_text_atom_eval_checkpoint import load_checkpoint
from research_sae_text_atom_train import encode_records
from research_sae_unified_sparse_eval import build_sae_postings, run_unified_sparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate text-to-atoms teacher-fidelity metrics.',
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--doc-active-dims', type=int, default=128)
    parser.add_argument('--query-active-dims', type=int, default=96)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', default='mps')
    parser.add_argument(
        '--neighborhood-sample-queries',
        type=int,
        default=0,
        help=(
            'Optional sampled pure-SAE teacher-neighborhood overlap. This is '
            'the Stage-A retrieval-shape metric; 0 disables it.'
        ),
    )
    parser.add_argument('--neighborhood-top-k', type=int, default=100)
    parser.add_argument('--neighborhood-seed', type=int, default=37)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    add_aim_args(parser)
    return parser.parse_args()


def compare_latents(
    *,
    student: Sequence[LatentRecord],
    teacher: Sequence[LatentRecord],
) -> dict[str, Any]:
    teacher_by_id = {row.record_id: row for row in teacher}
    recalls: list[float] = []
    jaccards: list[float] = []
    overlap_counts: list[int] = []
    value_abs: list[float] = []
    value_sq: list[float] = []
    norm_ratios: list[float] = []

    for row in student:
        other = teacher_by_id.get(row.record_id)
        if other is None:
            continue
        student_dims = set(row.dimensions)
        teacher_dims = set(other.dimensions)
        if not teacher_dims:
            continue
        overlap = student_dims & teacher_dims
        recalls.append(len(overlap) / len(teacher_dims))
        jaccards.append(len(overlap) / max(1, len(student_dims | teacher_dims)))
        overlap_counts.append(len(overlap))

        student_weights = dict(zip(row.dimensions, row.weights))
        teacher_weights = dict(zip(other.dimensions, other.weights))
        for dim in overlap:
            diff = student_weights[dim] - teacher_weights[dim]
            value_abs.append(abs(diff))
            value_sq.append(diff * diff)
        if other.norm > 0.0:
            norm_ratios.append(row.norm / other.norm)

    return {
        'records': len(recalls),
        'mean_teacher_recall': statistics.fmean(recalls) if recalls else 0.0,
        'median_teacher_recall': statistics.median(recalls) if recalls else 0.0,
        'mean_jaccard': statistics.fmean(jaccards) if jaccards else 0.0,
        'median_jaccard': statistics.median(jaccards) if jaccards else 0.0,
        'mean_overlap_dims': (
            statistics.fmean(overlap_counts) if overlap_counts else 0.0
        ),
        'median_overlap_dims': (
            statistics.median(overlap_counts) if overlap_counts else 0.0
        ),
        'value_mae_on_overlap': (
            statistics.fmean(value_abs) if value_abs else 0.0
        ),
        'value_rmse_on_overlap': (
            math.sqrt(statistics.fmean(value_sq)) if value_sq else 0.0
        ),
        'mean_norm_ratio': statistics.fmean(norm_ratios) if norm_ratios else 0.0,
        'median_norm_ratio': (
            statistics.median(norm_ratios) if norm_ratios else 0.0
        ),
    }


def ranking_overlap(
    *,
    teacher_rows: dict[str, list[tuple[str, float]]],
    student_rows: dict[str, list[tuple[str, float]]],
    top_k: int,
) -> dict[str, Any]:
    recalls: list[float] = []
    jaccards: list[float] = []
    overlap_counts: list[int] = []
    for query_id, teacher_ranking in teacher_rows.items():
        student_ranking = student_rows.get(query_id)
        if student_ranking is None:
            continue
        teacher_ids = {
            doc_id
            for doc_id, _score in teacher_ranking[:top_k]
        }
        student_ids = {
            doc_id
            for doc_id, _score in student_ranking[:top_k]
        }
        if not teacher_ids:
            continue
        overlap = teacher_ids & student_ids
        recalls.append(len(overlap) / len(teacher_ids))
        jaccards.append(len(overlap) / max(1, len(teacher_ids | student_ids)))
        overlap_counts.append(len(overlap))
    return {
        'queries': len(recalls),
        'top_k': top_k,
        'mean_teacher_recall': statistics.fmean(recalls) if recalls else 0.0,
        'median_teacher_recall': statistics.median(recalls) if recalls else 0.0,
        'mean_jaccard': statistics.fmean(jaccards) if jaccards else 0.0,
        'median_jaccard': statistics.median(jaccards) if jaccards else 0.0,
        'mean_overlap_docs': (
            statistics.fmean(overlap_counts) if overlap_counts else 0.0
        ),
        'median_overlap_docs': (
            statistics.median(overlap_counts) if overlap_counts else 0.0
        ),
    }


def sampled_neighborhood_overlap(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    teacher_docs: Sequence[LatentRecord],
    teacher_queries: Sequence[LatentRecord],
    student_docs: Sequence[LatentRecord],
    student_queries: Sequence[LatentRecord],
    sample_queries: int,
    top_k: int,
    seed: int,
    score_mode: str,
) -> dict[str, Any]:
    if sample_queries <= 0 or not queries:
        return {'enabled': False}
    rng = random.Random(seed)
    query_sample = list(queries)
    if sample_queries < len(query_sample):
        query_sample = rng.sample(query_sample, sample_queries)
    teacher_postings, teacher_stats = build_sae_postings(
        teacher_docs,
        score_mode=score_mode,
    )
    student_postings, student_stats = build_sae_postings(
        student_docs,
        score_mode=score_mode,
    )
    teacher_rankings = run_unified_sparse(
        documents=documents,
        queries=query_sample,
        query_latents=teacher_queries,
        postings=teacher_postings,
        combos=(('sae',),),
        weights={'sae': 1.0},
        final_k=top_k,
    )['sae']
    student_rankings = run_unified_sparse(
        documents=documents,
        queries=query_sample,
        query_latents=student_queries,
        postings=student_postings,
        combos=(('sae',),),
        weights={'sae': 1.0},
        final_k=top_k,
    )['sae']
    return {
        'enabled': True,
        'sample_queries': len(query_sample),
        'requested_sample_queries': sample_queries,
        'teacher_index': teacher_stats,
        'student_index': student_stats,
        'pure_sae': ranking_overlap(
            teacher_rows=teacher_rankings,
            student_rows=student_rankings,
            top_k=top_k,
        ),
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# Text-To-Atoms Teacher Fidelity',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `checkpoint`: `{payload['checkpoint']}`",
        f"- `data_root`: `{payload['data_root']}`",
        f"- `teacher_run`: `{payload['teacher_run']}`",
        '',
        '| Split | Student active | Teacher active | Recall | Jaccard | '
        'Overlap dims | Value MAE | Norm ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split in ('docs', 'queries'):
        row = payload[split]
        lines.append(
            f"| `{split}` | {payload['active_dims'][split]} | "
            f"{payload['teacher_active_dims'][split]} | "
            f"{row['mean_teacher_recall']:.4f} | "
            f"{row['mean_jaccard']:.4f} | "
            f"{row['mean_overlap_dims']:.2f} | "
            f"{row['value_mae_on_overlap']:.4f} | "
            f"{row['mean_norm_ratio']:.4f} |"
        )
    neighborhood = payload.get('neighborhood_overlap', {})
    if neighborhood.get('enabled'):
        row = neighborhood['pure_sae']
        lines.extend(
            [
                '',
                '## Teacher Neighborhood Overlap',
                '',
                '| Path | Queries | Top K | Recall | Jaccard | Overlap docs |',
                '| --- | ---: | ---: | ---: | ---: | ---: |',
                (
                    f"| pure SAE | {row['queries']} | {row['top_k']} | "
                    f"{row['mean_teacher_recall']:.4f} | "
                    f"{row['mean_jaccard']:.4f} | "
                    f"{row['mean_overlap_docs']:.2f} |"
                ),
            ]
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    started = time.perf_counter()
    device = torch.device(args.device)
    model, vocab, config = load_checkpoint(args.checkpoint, device=device)
    eval_args = argparse.Namespace(
        device=args.device,
        batch_size=args.batch_size,
        max_tokens=int(config['max_tokens']),
        feature_mode=str(config['feature_mode']),
        latent_dims=int(config['latent_dims']),
        student_active_dims=max(args.doc_active_dims, args.query_active_dims),
        student_doc_active_dims=args.doc_active_dims,
        student_query_active_dims=args.query_active_dims,
    )

    docs = load_embedding_records(args.data_root / 'documents.jsonl')
    queries = load_embedding_records(args.data_root / 'queries.jsonl')
    teacher_dir = args.data_root / args.teacher_run
    teacher_docs = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    teacher_queries = load_latent_records(teacher_dir / 'query_latents.jsonl')

    student_docs = encode_records(
        model=model,
        records=docs,
        kind=0,
        vocab=vocab,
        args=eval_args,
    )
    student_queries = encode_records(
        model=model,
        records=queries,
        kind=1,
        vocab=vocab,
        args=eval_args,
    )
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': str(args.checkpoint),
        'data_root': str(args.data_root),
        'teacher_run': args.teacher_run,
        'active_dims': {
            'docs': args.doc_active_dims,
            'queries': args.query_active_dims,
        },
        'teacher_active_dims': {
            'docs': len(teacher_docs[0].dimensions) if teacher_docs else 0,
            'queries': len(teacher_queries[0].dimensions) if teacher_queries else 0,
        },
        'docs': compare_latents(student=student_docs, teacher=teacher_docs),
        'queries': compare_latents(
            student=student_queries,
            teacher=teacher_queries,
        ),
        'neighborhood_overlap': sampled_neighborhood_overlap(
            documents=docs,
            queries=queries,
            teacher_docs=teacher_docs,
            teacher_queries=teacher_queries,
            student_docs=student_docs,
            student_queries=student_queries,
            sample_queries=args.neighborhood_sample_queries,
            top_k=args.neighborhood_top_k,
            seed=args.neighborhood_seed,
            score_mode=args.score_mode,
        ),
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_dir / 'teacher_fidelity.json', payload)
    render_markdown(payload, args.output_dir / 'teacher_fidelity.md')
    aim_run = make_aim_run(
        args=args,
        run_kind='text_atom_fidelity',
        hparams={
            **vars(args),
            'teacher_docs': len(teacher_docs),
            'teacher_queries': len(teacher_queries),
            'student_docs': len(student_docs),
            'student_queries': len(student_queries),
        },
    )
    if aim_run is not None:
        aim_run['output_dir'] = str(args.output_dir)
        for split in ('docs', 'queries'):
            track_aim_metrics(
                aim_run,
                payload[split],
                step=1,
                context={'phase': 'fidelity', 'split': split},
            )
        track_aim_metrics(
            aim_run,
            {'elapsed_seconds': payload['elapsed_seconds']},
            step=1,
            context={'phase': 'fidelity'},
        )
        neighborhood = payload.get('neighborhood_overlap', {})
        if neighborhood.get('enabled'):
            track_aim_metrics(
                aim_run,
                neighborhood['pure_sae'],
                step=1,
                context={'phase': 'fidelity', 'split': 'neighborhood'},
            )
    close_aim_run(aim_run)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
