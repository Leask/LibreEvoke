#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import torch

from research_sae_m110_full_corpus_index_eval import (
    load_retriever,
    resolve_torch_device,
)
from research_sae_m130_bm25sae_stage_b_train import (
    final_bm25_sae_scores,
    load_latent_idf,
    scale_init,
    semantic_scores,
)
from research_sae_m330_teacher_v2_rows import (
    dataset_from_query_id,
    load_embedding_map,
    positive_indices,
    rank_best_positive,
)
from research_sae_m351_candidate_root_checkpoint_eval import (
    fusion_config_from_payload,
    scorer_args_from_payload,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_CANDIDATE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_train_pplx_candidate_root_h160_clean'
)
DEFAULT_GATE_ROOT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-data-mined-hard-v1'
    / 'embedded_candidate_roots_h160_clean'
    / 'q1_gate_dev_pplx_candidate_root_h160_clean'
)
DEFAULT_TEACHER_CHECKPOINT = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1'
    / 'bm25sae_stageb_best.pt'
)
DEFAULT_STUDENT_CHECKPOINT = (
    RUNS_ROOT
    / 'ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1'
    / 'bm25sae_stagea_best.pt'
)
DEFAULT_OUTPUT_DIR = (
    RUNS_ROOT / 'ii42-q2-stagea-a2-strong-s0-h160-q96-vs-a1-audit-v1'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Audit source-aligned old-only rows on an H160 candidate root by '
            'rescoring rows with a teacher checkpoint and the current A1 '
            'student checkpoint.'
        ),
    )
    parser.add_argument('--candidate-root', type=Path, default=DEFAULT_CANDIDATE_ROOT)
    parser.add_argument('--gate-root', type=Path, default=DEFAULT_GATE_ROOT)
    parser.add_argument('--teacher-checkpoint', type=Path, default=DEFAULT_TEACHER_CHECKPOINT)
    parser.add_argument('--student-checkpoint', type=Path, default=DEFAULT_STUDENT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--teacher-query-k', type=int, default=96)
    parser.add_argument('--teacher-doc-k', type=int, default=192)
    parser.add_argument('--student-query-k', type=int, default=64)
    parser.add_argument('--student-doc-k', type=int, default=96)
    parser.add_argument('--teacher-good-rank', type=int, default=20)
    parser.add_argument('--student-late-rank', type=int, default=20)
    parser.add_argument('--teacher-wide-rank', type=int, default=100)
    parser.add_argument('--student-wide-late-rank', type=int, default=100)
    parser.add_argument('--rank-gap-min', type=int, default=20)
    parser.add_argument('--max-gap-rows-out', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[q2_a2_checkpoint_gap_audit] {message}', flush=True)


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_prefix(path: Path, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
        if max_rows > 0 and len(rows) >= max_rows:
            break
    return rows


def load_query_ids(root: Path) -> set[str]:
    path = root / 'queries.jsonl'
    if not path.exists():
        return set()
    return {str(row.get('id')) for row in iter_jsonl(path)}


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def numeric_stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        'count': len(values),
        'mean': statistics.fmean(values) if values else None,
        'p50': quantile(values, 0.50),
        'p90': quantile(values, 0.90),
        'max': max(values) if values else None,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def positive_doc_ids(row: dict[str, Any], *, candidate_k: int) -> list[str]:
    doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
    labels = [float(value) for value in row.get('labels', ())[:candidate_k]]
    return [
        doc_ids[index]
        for index in positive_indices(labels)
        if index < len(doc_ids)
    ]


def classify_gap(
    *,
    teacher_rank: int | None,
    student_rank: int | None,
    candidate_k: int,
    args: argparse.Namespace,
) -> list[str]:
    if teacher_rank is None:
        return []
    student_effective = student_rank if student_rank is not None else candidate_k + 1
    classes: list[str] = []
    if (
        teacher_rank <= args.teacher_good_rank
        and student_effective > args.student_late_rank
    ):
        classes.append('old_only_top20_gap')
    if (
        teacher_rank <= args.teacher_wide_rank
        and student_effective > args.student_wide_late_rank
    ):
        classes.append('old_only_top100_gap')
    if student_effective - teacher_rank >= args.rank_gap_min:
        classes.append(f'old_only_rank_gap_ge{args.rank_gap_min}')
    if student_rank is None and teacher_rank <= args.teacher_wide_rank:
        classes.append('old_only_absent_positive')
    return classes


def rank_above_positive_count(
    scores: Sequence[float],
    labels: Sequence[float],
) -> int:
    positives = positive_indices(labels)
    if not positives:
        return 0
    best_positive_score = max(float(scores[index]) for index in positives)
    positive_set = set(positives)
    return sum(
        1
        for index, score in enumerate(scores)
        if index not in positive_set and float(score) > best_positive_score
    )


def enrich_scorer_args(args: SimpleNamespace, payload: dict[str, Any]) -> SimpleNamespace:
    config = payload.get('config') or {}
    profile = (payload.get('q1_protocol') or {}).get('scorer_profile') or {}
    values = vars(args).copy()
    values['m310_latent_score_weight'] = float(
        config.get(
            'm310_latent_score_weight',
            profile.get('m310_latent_score_weight', 1.0),
        ),
    )
    values['m310_sparse_dot_weight'] = float(
        config.get(
            'm310_sparse_dot_weight',
            profile.get('m310_sparse_dot_weight', 0.5),
        ),
    )
    return SimpleNamespace(**values)


class CheckpointScorer:
    def __init__(
        self,
        *,
        checkpoint: Path,
        label: str,
        query_k: int,
        doc_k: int,
        device: torch.device,
    ) -> None:
        self.checkpoint = checkpoint
        self.label = label
        self.device = device
        query_override = query_k if query_k > 0 else None
        doc_override = doc_k if doc_k > 0 else None
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.payload = payload
        self.retriever = load_retriever(
            checkpoint,
            device=device,
            query_feature_k_override=query_override,
            doc_feature_k_override=doc_override,
        )
        self.retriever.eval()
        self.args = enrich_scorer_args(scorer_args_from_payload(payload), payload)
        self.fusion = fusion_config_from_payload(payload)
        self.latent_idf = load_latent_idf(
            self.args.latent_bm25_idf_path,
            n_features=int((payload.get('config') or {}).get('n_features', 16384)),
            device=device,
        )
        self.sae_scale = scale_init(float(self.fusion['sae_scale'])).to(device)
        self.bm25_scale = scale_init(float(self.fusion['bm25_scale'])).to(device)
        self.query_k = query_override
        self.doc_k = doc_override

    def score(
        self,
        *,
        query: torch.Tensor,
        docs: torch.Tensor,
        bm25_scores: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = self.retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
                query_active_k_override=self.query_k,
                doc_active_k_override=self.doc_k,
            )
            sae_scores = semantic_scores(
                out,
                args=self.args,
                latent_idf=self.latent_idf,
            )
            return final_bm25_sae_scores(
                sae_scores,
                bm25_scores,
                sae_scale=self.sae_scale,
                bm25_scale=self.bm25_scale,
                normalize_sae=bool(self.fusion['normalize_sae']),
                bm25_mode=str(self.fusion['bm25_mode']),
            ).detach().cpu()

    def metadata(self) -> dict[str, Any]:
        return {
            'checkpoint': str(self.checkpoint),
            'doc_k': self.doc_k,
            'fusion': self.fusion,
            'query_k': self.query_k,
            'sae_score_mode': self.args.sae_score_mode,
        }


def score_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    query_by_id: dict[str, torch.Tensor],
    doc_by_id: dict[str, torch.Tensor],
    teacher: CheckpointScorer,
    student: CheckpointScorer,
    candidate_k: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[list[float] | None], list[list[float] | None]]:
    teacher_scores: list[list[float] | None] = [None for _row in rows]
    student_scores: list[list[float] | None] = [None for _row in rows]
    batch_payload: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def flush_batch() -> None:
        if not batch_payload:
            return
        query = torch.stack([item[1] for item in batch_payload]).to(device)
        docs = torch.stack([item[2] for item in batch_payload]).to(device)
        bm25 = torch.stack([item[3] for item in batch_payload]).to(device)
        teacher_batch = teacher.score(query=query, docs=docs, bm25_scores=bm25)
        student_batch = student.score(query=query, docs=docs, bm25_scores=bm25)
        for offset, (row_index, _query, _docs, _bm25) in enumerate(batch_payload):
            teacher_scores[row_index] = [
                float(value) for value in teacher_batch[offset].tolist()
            ]
            student_scores[row_index] = [
                float(value) for value in student_batch[offset].tolist()
            ]
        batch_payload.clear()

    for row_index, row in enumerate(rows):
        if len(row.get('candidate_doc_ids', ())) < candidate_k:
            continue
        if len(row.get('bm25_scores') or []) < candidate_k:
            continue
        query_embedding = query_by_id.get(str(row.get('query_id')))
        if query_embedding is None:
            continue
        doc_ids = [str(value) for value in row.get('candidate_doc_ids', ())[:candidate_k]]
        if any(doc_id not in doc_by_id for doc_id in doc_ids):
            continue
        docs = torch.stack([doc_by_id[doc_id] for doc_id in doc_ids])
        bm25 = torch.tensor(
            [float(value) for value in row.get('bm25_scores', ())[:candidate_k]],
            dtype=torch.float32,
        )
        batch_payload.append((row_index, query_embedding, docs, bm25))
        if len(batch_payload) >= batch_size:
            flush_batch()
    flush_batch()
    return teacher_scores, student_scores


def ratio(count: int, total: int) -> float:
    return float(count) / max(1, int(total))


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f'{args.output_dir} exists; pass --overwrite to replace audit files',
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    rows = read_jsonl_prefix(args.candidate_root / 'candidate_rows.jsonl', args.max_rows)
    log(f'loaded candidate rows: {len(rows)}')
    query_ids = {str(row.get('query_id')) for row in rows}
    doc_ids = {
        str(doc_id)
        for row in rows
        for doc_id in row.get('candidate_doc_ids', ())[:args.candidate_k]
    }
    log(f'loading embeddings: queries={len(query_ids)} docs={len(doc_ids)}')
    query_by_id = load_embedding_map(args.candidate_root / 'queries.jsonl', query_ids)
    doc_by_id = load_embedding_map(args.candidate_root / 'documents.jsonl', doc_ids)

    device = resolve_torch_device(args.device)
    log('loading teacher scorer')
    teacher = CheckpointScorer(
        checkpoint=args.teacher_checkpoint,
        label='teacher',
        query_k=args.teacher_query_k,
        doc_k=args.teacher_doc_k,
        device=device,
    )
    log('loading student scorer')
    student = CheckpointScorer(
        checkpoint=args.student_checkpoint,
        label='student',
        query_k=args.student_query_k,
        doc_k=args.student_doc_k,
        device=device,
    )

    log('scoring rows')
    teacher_scores_by_row, student_scores_by_row = score_candidate_rows(
        rows,
        query_by_id=query_by_id,
        doc_by_id=doc_by_id,
        teacher=teacher,
        student=student,
        candidate_k=args.candidate_k,
        batch_size=args.batch_size,
        device=device,
    )

    gate_query_ids = load_query_ids(args.gate_root)
    gap_rows: list[dict[str, Any]] = []
    teacher_ranks: list[float] = []
    student_ranks: list[float] = []
    rank_gaps: list[float] = []
    candidate_lengths: list[float] = []
    class_counts: Counter[str] = Counter()
    dataset_counts_all: Counter[str] = Counter()
    dataset_counts_gap: Counter[str] = Counter()
    source_counts_gap: Counter[str] = Counter()
    category_counts_gap: Counter[str] = Counter()
    missing_scores = 0
    rows_with_positive = 0
    rows_short = 0

    for row_index, (row, teacher_scores, student_scores) in enumerate(
        zip(rows, teacher_scores_by_row, student_scores_by_row),
    ):
        candidate_len = len(row.get('candidate_doc_ids', ()))
        candidate_lengths.append(float(candidate_len))
        if candidate_len < args.candidate_k:
            rows_short += 1
            continue
        labels = [float(value) for value in row.get('labels', ())[:args.candidate_k]]
        if positive_indices(labels):
            rows_with_positive += 1
        dataset = dataset_from_query_id(str(row.get('query_id', '')))
        dataset_counts_all[dataset] += 1
        if teacher_scores is None or student_scores is None:
            missing_scores += 1
            continue

        teacher_rank = rank_best_positive(teacher_scores, labels)
        student_rank = rank_best_positive(student_scores, labels)
        if teacher_rank is not None:
            teacher_ranks.append(float(teacher_rank))
        if student_rank is not None:
            student_ranks.append(float(student_rank))
        if teacher_rank is not None and student_rank is not None:
            rank_gaps.append(float(student_rank - teacher_rank))
        elif teacher_rank is not None:
            rank_gaps.append(float(args.candidate_k + 1 - teacher_rank))

        classes = classify_gap(
            teacher_rank=teacher_rank,
            student_rank=student_rank,
            candidate_k=args.candidate_k,
            args=args,
        )
        if not classes:
            continue
        for gap_class in classes:
            class_counts[gap_class] += 1
        query_id = str(row.get('query_id'))
        dataset_counts_gap[dataset] += 1
        source_counts_gap[str(row.get('source_family') or 'unknown')] += 1
        category_counts_gap[str(row.get('row_category') or 'unknown')] += 1
        gap_rows.append(
            {
                'row_index': row_index,
                'row_id': str(row.get('id') or row_index),
                'query_id': query_id,
                'dataset': dataset,
                'source_family': str(row.get('source_family') or 'unknown'),
                'row_category': str(row.get('row_category') or 'unknown'),
                'teacher_rank': int(teacher_rank) if teacher_rank is not None else None,
                'student_rank': int(student_rank) if student_rank is not None else None,
                'rank_gap': (
                    int(student_rank - teacher_rank)
                    if teacher_rank is not None and student_rank is not None
                    else None
                ),
                'teacher_ranked_above_positive': (
                    rank_above_positive_count(teacher_scores, labels)
                    if teacher_scores is not None else None
                ),
                'student_ranked_above_positive': (
                    rank_above_positive_count(student_scores, labels)
                    if student_scores is not None else None
                ),
                'gap_classes': classes,
                'positive_doc_ids': positive_doc_ids(row, candidate_k=args.candidate_k),
            },
        )

    gap_query_ids = {row['query_id'] for row in gap_rows}
    gate_overlap = sorted(gap_query_ids & gate_query_ids)
    stored_gap_rows = gap_rows
    if args.max_gap_rows_out > 0:
        stored_gap_rows = gap_rows[:args.max_gap_rows_out]

    summary = {
        'schema_version': 1,
        'inputs': {
            'candidate_root': str(args.candidate_root),
            'gate_root': str(args.gate_root),
            'teacher_checkpoint': str(args.teacher_checkpoint),
            'student_checkpoint': str(args.student_checkpoint),
            'candidate_k': args.candidate_k,
            'max_rows': args.max_rows,
        },
        'scorers': {
            'teacher': teacher.metadata(),
            'student': student.metadata(),
        },
        'thresholds': {
            'teacher_good_rank': args.teacher_good_rank,
            'student_late_rank': args.student_late_rank,
            'teacher_wide_rank': args.teacher_wide_rank,
            'student_wide_late_rank': args.student_wide_late_rank,
            'rank_gap_min': args.rank_gap_min,
        },
        'total_rows': len(rows),
        'candidate_length': numeric_stats(candidate_lengths),
        'rows_shorter_than_candidate_k': rows_short,
        'rows_with_positive_in_candidate': rows_with_positive,
        'scored_rows': len(rows) - missing_scores,
        'missing_scores': missing_scores,
        'all_dataset_distribution': dict(sorted(dataset_counts_all.items())),
        'student_vs_teacher_rank': {
            'teacher_rank_pos': numeric_stats(teacher_ranks),
            'student_rank_pos': numeric_stats(student_ranks),
            'rank_gap_student_minus_teacher': numeric_stats(rank_gaps),
        },
        'a2_s0_oldonly_failure': {
            'total_oldonly_rows': len(gap_rows),
            'oldonly_query_count': len(gap_query_ids),
            'oldonly_positive_count': sum(
                len(row['positive_doc_ids']) for row in gap_rows
            ),
            'rows_with_oldonly_positive_in_top160': len(gap_rows),
            'rows_with_pairwise_preferences': 0,
            'pair_preferences_total': 0,
            'judged_negative_ratio': 0.0,
            'known_negative_type_ratio': 0.0,
            'unknown_negative_type_ratio': 0.0,
            'unjudged_negative_ratio': 0.0,
            'dataset_distribution': dict(sorted(dataset_counts_gap.items())),
            'source_distribution': dict(source_counts_gap.most_common()),
            'row_category_distribution': dict(sorted(category_counts_gap.items())),
            'gap_class_distribution': dict(sorted(class_counts.items())),
            'teacher_rank_pos': numeric_stats(
                [
                    float(row['teacher_rank'])
                    for row in gap_rows
                    if row['teacher_rank'] is not None
                ],
            ),
            'student_rank_pos': numeric_stats(
                [
                    float(row['student_rank'])
                    for row in gap_rows
                    if row['student_rank'] is not None
                ],
            ),
            'rank_gap': numeric_stats(
                [
                    float(row['rank_gap'])
                    for row in gap_rows
                    if row['rank_gap'] is not None
                ],
            ),
            'overlap_with_gate_queries': len(gate_overlap),
            'heldout_gate_query_overlap_rate': ratio(len(gate_overlap), len(gap_query_ids)),
        },
        'notes': [
            (
                'This audit intentionally does not emit pairwise preferences. '
                'The H160/M441 qrels available here contain positive grades '
                'only, so safe negative construction must remain a separate '
                'builder step or be disabled for A2-S1 CE-only.'
            ),
        ],
        'elapsed_seconds': time.perf_counter() - started,
    }
    write_json(args.output_dir / 'a2_s0_checkpoint_gap_audit_summary.json', summary)
    with (args.output_dir / 'a2_s0_checkpoint_gap_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in stored_gap_rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')

    report_lines = [
        '# A2-S0 Checkpoint Gap Audit',
        '',
        f'- total_rows: {summary["total_rows"]}',
        f'- scored_rows: {summary["scored_rows"]}',
        f'- oldonly_failure_rows: {len(gap_rows)}',
        f'- oldonly_query_count: {len(gap_query_ids)}',
        f'- oldonly_positive_count: {summary["a2_s0_oldonly_failure"]["oldonly_positive_count"]}',
        f'- overlap_with_gate_queries: {len(gate_overlap)}',
        '',
        '## Gap Classes',
        '',
        json.dumps(dict(sorted(class_counts.items())), indent=2, sort_keys=True),
        '',
        '## Dataset Distribution',
        '',
        json.dumps(dict(sorted(dataset_counts_gap.items())), indent=2, sort_keys=True),
        '',
        '## Rank Stats',
        '',
        json.dumps(summary['a2_s0_oldonly_failure']['rank_gap'], indent=2, sort_keys=True),
        '',
    ]
    (args.output_dir / 'a2_s0_checkpoint_gap_audit_report.md').write_text(
        '\n'.join(report_lines),
        encoding='utf-8',
    )
    log(f'wrote audit to {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
