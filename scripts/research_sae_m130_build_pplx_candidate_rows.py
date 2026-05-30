#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build DiffSAE candidate rows from PPLX dense/BM25 rankings. The '
            'output is compatible with research_sae_m109_diffsae_aligned_train.'
        ),
    )
    parser.add_argument('--embedding-root', type=Path, required=True)
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--candidate-k', type=int, default=80)
    parser.add_argument('--source-top-k', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1300)
    parser.add_argument('--split', default='train')
    parser.add_argument(
        '--source-family',
        default='m130_pplx_bm25_diffsae_candidate_refresh',
    )
    parser.add_argument('--teacher-dense-weight', type=float, default=1.0)
    parser.add_argument('--teacher-fusion-rank-weight', type=float, default=0.3)
    parser.add_argument('--teacher-bm25-rank-weight', type=float, default=0.0)
    parser.add_argument(
        '--teacher-bm25-sae-rank-weight',
        type=float,
        default=0.0,
        help=(
            'Rank teacher weight from BM25+SAE score fusion. M150 uses this '
            'as the primary Stage-C teacher because Stage B is already a '
            'BM25+SAE surface, not a dense-only surface.'
        ),
    )
    parser.add_argument(
        '--teacher-sae-rank-weight',
        type=float,
        default=0.0,
        help='Rank teacher weight from standalone SAE rankings.',
    )
    parser.add_argument(
        '--keep-hard-negative-order',
        action='store_true',
        help=(
            'Retain negatives in source-ranking order before truncation. This '
            'is useful for Stage-B hard rows because the highest-ranked false '
            'positives are the training signal.'
        ),
    )
    parser.add_argument('--row-weight-default', type=float, default=1.0)
    parser.add_argument('--row-weight-bm25-sae-hit', type=float, default=1.0)
    parser.add_argument('--row-weight-dense-miss', type=float, default=1.0)
    parser.add_argument('--row-weight-score-low', type=float, default=1.0)
    parser.add_argument('--row-weight-not-retrieved', type=float, default=1.0)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def ranking_ids(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


def score_map(ranking: Sequence[Sequence[Any]]) -> dict[str, float]:
    return {str(row[0]): float(row[1]) for row in ranking}


def append_unique(target: list[str], values: Iterable[str], limit: int) -> None:
    seen = set(target)
    for value in values:
        if value in seen:
            continue
        target.append(value)
        seen.add(value)
        if len(target) >= limit:
            return


def add_rank_scores(
    scores: dict[str, float],
    ranking: Sequence[Sequence[Any]],
    *,
    weight: float,
    top_k: int,
) -> None:
    if weight == 0.0:
        return
    for rank, row in enumerate(ranking[:top_k], start=1):
        doc_id = str(row[0])
        scores[doc_id] = scores.get(doc_id, 0.0) + weight / rank


def ranking_set(
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> set[str]:
    return set(ranking_ids(ranking, top_k=top_k))


def row_hard_category(
    *,
    relevant: Sequence[str],
    bm25: Sequence[Sequence[Any]],
    dense: Sequence[Sequence[Any]],
    sae: Sequence[Sequence[Any]],
    bm25_dense: Sequence[Sequence[Any]],
    bm25_sae: Sequence[Sequence[Any]],
    top_k: int,
) -> str:
    relevant_set = set(relevant)
    bm25_set = ranking_set(bm25, top_k=top_k)
    dense_set = ranking_set(dense, top_k=top_k)
    sae_set = ranking_set(sae, top_k=top_k)
    bm25_dense_set = ranking_set(bm25_dense, top_k=top_k)
    bm25_sae_set = ranking_set(bm25_sae, top_k=top_k)

    if relevant_set & bm25_sae_set:
        return 'bm25_sae_hit'
    if relevant_set & (bm25_dense_set | dense_set):
        return 'dense_miss'
    if relevant_set & (bm25_set | sae_set):
        return 'candidate_hit_score_low'
    return 'not_retrieved_by_controls'


def category_weight(
    *,
    category: str,
    row_weight_default: float,
    row_weight_bm25_sae_hit: float,
    row_weight_dense_miss: float,
    row_weight_score_low: float,
    row_weight_not_retrieved: float,
) -> float:
    if category == 'bm25_sae_hit':
        return row_weight_bm25_sae_hit
    if category == 'dense_miss':
        return row_weight_dense_miss
    if category == 'candidate_hit_score_low':
        return row_weight_score_low
    if category == 'not_retrieved_by_controls':
        return row_weight_not_retrieved
    return row_weight_default


def build_row(
    *,
    row: dict[str, Any],
    candidate_k: int,
    source_top_k: int,
    rng: random.Random,
    split: str,
    source_family: str,
    teacher_dense_weight: float,
    teacher_fusion_rank_weight: float,
    teacher_bm25_rank_weight: float,
    teacher_bm25_sae_rank_weight: float,
    teacher_sae_rank_weight: float,
    keep_hard_negative_order: bool,
    row_weight_default: float,
    row_weight_bm25_sae_hit: float,
    row_weight_dense_miss: float,
    row_weight_score_low: float,
    row_weight_not_retrieved: float,
) -> dict[str, Any] | None:
    query_id = str(row['query_id'])
    relevant = [str(value) for value in row.get('relevant') or []]
    if not relevant:
        return None
    relevant_set = set(relevant)
    max_sources = candidate_k * 4

    bm25 = row.get('bm25') or []
    bm25_dense = row.get('bm25_dense_score_fusion') or []
    bm25_dense_rrf = row.get('bm25_dense_rrf') or []
    bm25_sae = row.get('bm25_sae_score_fusion') or []
    bm25_sae_rrf = row.get('bm25_sae_rrf') or []
    dense = row.get('dense') or []
    sae = row.get('sae') or []

    category = row_hard_category(
        relevant=relevant,
        bm25=bm25,
        dense=dense,
        sae=sae,
        bm25_dense=bm25_dense,
        bm25_sae=bm25_sae,
        top_k=source_top_k,
    )
    row_weight = category_weight(
        category=category,
        row_weight_default=row_weight_default,
        row_weight_bm25_sae_hit=row_weight_bm25_sae_hit,
        row_weight_dense_miss=row_weight_dense_miss,
        row_weight_score_low=row_weight_score_low,
        row_weight_not_retrieved=row_weight_not_retrieved,
    )

    candidates: list[str] = []
    append_unique(candidates, relevant, max_sources)
    # Stage C uses actual BM25+SAE output as hard negatives: if SAE retrieved
    # a high-scoring wrong doc, the candidate row must expose it to the ranker.
    for ranking in (
        dense,
        bm25_dense,
        bm25_sae,
        sae,
        bm25_dense_rrf,
        bm25_sae_rrf,
        bm25,
    ):
        append_unique(
            candidates,
            ranking_ids(ranking, top_k=source_top_k),
            max_sources,
        )

    positives = [doc_id for doc_id in candidates if doc_id in relevant_set]
    negatives = [doc_id for doc_id in candidates if doc_id not in relevant_set]
    if not keep_hard_negative_order:
        rng.shuffle(negatives)
    retained = (positives + negatives)[:candidate_k]
    rng.shuffle(retained)
    if not any(doc_id in relevant_set for doc_id in retained):
        return None

    dense_raw = score_map(dense)
    bm25_raw = score_map(bm25)
    teacher_scores: dict[str, float] = {}
    if teacher_dense_weight != 0.0:
        for doc_id, score in dense_raw.items():
            teacher_scores[doc_id] = teacher_dense_weight * score
    add_rank_scores(
        teacher_scores,
        bm25_dense,
        weight=teacher_fusion_rank_weight,
        top_k=source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        bm25,
        weight=teacher_bm25_rank_weight,
        top_k=source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        bm25_sae,
        weight=teacher_bm25_sae_rank_weight,
        top_k=source_top_k,
    )
    add_rank_scores(
        teacher_scores,
        sae,
        weight=teacher_sae_rank_weight,
        top_k=source_top_k,
    )
    labels = [1.0 if doc_id in relevant_set else 0.0 for doc_id in retained]
    return {
        'bm25_scores': [bm25_raw.get(doc_id, 0.0) for doc_id in retained],
        'candidate_doc_ids': retained,
        'dense_scores': [
            teacher_scores.get(doc_id, 0.0)
            for doc_id in retained
        ],
        'id': f'm130-pplx:{split}:{query_id}',
        'labels': labels,
        'query_id': query_id,
        'row_category': category,
        'row_weight': row_weight,
        'source_family': source_family,
        'split': split,
    }


def symlink_or_replace(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    rows = []
    categories: Counter[str] = Counter()
    raw_rows = 0
    for row in read_jsonl(args.rankings):
        raw_rows += 1
        candidate = build_row(
            row=row,
            candidate_k=args.candidate_k,
            source_top_k=args.source_top_k,
            rng=rng,
            split=str(args.split),
            source_family=str(args.source_family),
            teacher_dense_weight=args.teacher_dense_weight,
            teacher_fusion_rank_weight=args.teacher_fusion_rank_weight,
            teacher_bm25_rank_weight=args.teacher_bm25_rank_weight,
            teacher_bm25_sae_rank_weight=args.teacher_bm25_sae_rank_weight,
            teacher_sae_rank_weight=args.teacher_sae_rank_weight,
            keep_hard_negative_order=args.keep_hard_negative_order,
            row_weight_default=args.row_weight_default,
            row_weight_bm25_sae_hit=args.row_weight_bm25_sae_hit,
            row_weight_dense_miss=args.row_weight_dense_miss,
            row_weight_score_low=args.row_weight_score_low,
            row_weight_not_retrieved=args.row_weight_not_retrieved,
        )
        if candidate is not None:
            rows.append(candidate)
            categories[str(candidate.get('row_category') or 'unknown')] += 1

    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / 'candidate_rows.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    for name in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
        symlink_or_replace(args.embedding_root / name, args.output_root / name)
    summary = {
        'candidate_k': args.candidate_k,
        'embedding_root': str(args.embedding_root),
        'output_root': str(args.output_root),
        'rankings': str(args.rankings),
        'raw_rows': raw_rows,
        'rows': len(rows),
        'row_category_counts': dict(sorted(categories.items())),
        'source_family': args.source_family,
        'source_top_k': args.source_top_k,
        'split': args.split,
        'teacher_bm25_rank_weight': args.teacher_bm25_rank_weight,
        'teacher_bm25_sae_rank_weight': args.teacher_bm25_sae_rank_weight,
        'teacher_dense_weight': args.teacher_dense_weight,
        'teacher_fusion_rank_weight': args.teacher_fusion_rank_weight,
        'teacher_sae_rank_weight': args.teacher_sae_rank_weight,
        'keep_hard_negative_order': args.keep_hard_negative_order,
        'row_weight_bm25_sae_hit': args.row_weight_bm25_sae_hit,
        'row_weight_default': args.row_weight_default,
        'row_weight_dense_miss': args.row_weight_dense_miss,
        'row_weight_not_retrieved': args.row_weight_not_retrieved,
        'row_weight_score_low': args.row_weight_score_low,
    }
    (args.output_root / 'm130_candidate_rows_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
