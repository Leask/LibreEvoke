#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    evaluate_rankings,
)
from research_sae_m212_source_scorer import (
    SourceScorer,
    reciprocal_rank,
    row_minmax,
    top_flag,
)


DEFAULT_SCORER = Path(
    '/home/huoju/leask/runs/'
    'ii42-m212-source-scorer-native-admitted-v1/source_scorer_best.pt',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Apply an M212 source scorer to full-corpus rankings.',
    )
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--scorer', type=Path, default=DEFAULT_SCORER)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--candidate-sources',
        default='bm25,sae,bm25_sae_score_fusion',
        help='Comma-separated ranking columns used as candidate union.',
    )
    parser.add_argument(
        '--blend-base',
        choices=[
            'none',
            'bm25',
            'sae',
            'bm25_sae_score_fusion',
        ],
        default='none',
        help='Optional base ranking score to blend with the learned scorer.',
    )
    parser.add_argument(
        '--blend-alpha',
        type=float,
        default=1.0,
        help='Learned scorer weight when blend-base is enabled.',
    )
    parser.add_argument(
        '--preserve-base-top-k',
        type=int,
        default=0,
        help='Keep the first K docs from blend-base before admission filling.',
    )
    parser.add_argument('--device', default='auto')
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def read_rankings(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'empty rankings file: {path}')
    return rows


def ranking_map(
    values: Sequence[Sequence[Any]],
) -> tuple[dict[str, float], dict[str, int]]:
    scores: dict[str, float] = {}
    ranks: dict[str, int] = {}
    for index, item in enumerate(values, start=1):
        doc_id = str(item[0])
        scores.setdefault(doc_id, float(item[1]))
        ranks.setdefault(doc_id, index)
    return scores, ranks


def tensor_row(values: Sequence[float]) -> torch.Tensor:
    return torch.tensor([list(values)], dtype=torch.float32)


def source_features(
    *,
    candidate_ids: Sequence[str],
    bm25_scores: dict[str, float],
    bm25_ranks: dict[str, int],
    sae_scores: dict[str, float],
    sae_ranks: dict[str, int],
    bm25_sae_scores: dict[str, float],
    bm25_sae_ranks: dict[str, int],
) -> torch.Tensor:
    bm25 = tensor_row([bm25_scores.get(doc_id, 0.0) for doc_id in candidate_ids])
    sae = tensor_row([sae_scores.get(doc_id, 0.0) for doc_id in candidate_ids])
    bm25_sae = tensor_row([
        bm25_sae_scores.get(doc_id, 0.0) for doc_id in candidate_ids
    ])
    bm25_rank = tensor_row([
        float(bm25_ranks.get(doc_id, 0)) for doc_id in candidate_ids
    ])
    sae_rank = tensor_row([
        float(sae_ranks.get(doc_id, 0)) for doc_id in candidate_ids
    ])
    bm25_sae_rank = tensor_row([
        float(bm25_sae_ranks.get(doc_id, 0)) for doc_id in candidate_ids
    ])
    bm25_n = row_minmax(bm25)
    sae_n = row_minmax(sae)
    bm25_sae_n = row_minmax(bm25_sae)
    return torch.stack(
        [
            bm25_n,
            sae_n,
            bm25_sae_n,
            reciprocal_rank(bm25_rank),
            reciprocal_rank(sae_rank),
            reciprocal_rank(bm25_sae_rank),
            top_flag(bm25_rank, 10),
            top_flag(sae_rank, 10),
            top_flag(bm25_sae_rank, 10),
            top_flag(bm25_rank, 20),
            top_flag(sae_rank, 20),
            top_flag(bm25_sae_rank, 20),
            (bm25_rank > 0).to(dtype=torch.float32),
            (sae_rank > 0).to(dtype=torch.float32),
            (bm25_sae_rank > 0).to(dtype=torch.float32),
            bm25_n * sae_n,
            bm25_n * (1.0 - sae_n),
            sae_n * (1.0 - bm25_n),
        ],
        dim=-1,
    ).squeeze(0)


def minmax_map(values: dict[str, float], candidate_ids: Sequence[str]) -> dict[str, float]:
    if not candidate_ids:
        return {}
    raw = [float(values.get(doc_id, 0.0)) for doc_id in candidate_ids]
    low = min(raw)
    high = max(raw)
    if abs(high - low) < 1.0e-8:
        return {doc_id: 1.0 for doc_id in candidate_ids}
    return {
        doc_id: (float(values.get(doc_id, 0.0)) - low) / (high - low)
        for doc_id in candidate_ids
    }


def load_scorer(path: Path, *, device: torch.device) -> SourceScorer:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    state = payload['model']
    input_dim = int(state['net.1.weight'].shape[1])
    hidden_dim = int(config.get('hidden_dim') or state['net.1.weight'].shape[0])
    dropout = float(config.get('dropout') or 0.0)
    model = SourceScorer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def append_unique(
    output: list[str],
    seen: set[str],
    ranking: Sequence[Sequence[Any]],
    *,
    top_k: int,
) -> None:
    for item in ranking[:top_k]:
        doc_id = str(item[0])
        if doc_id not in seen:
            seen.add(doc_id)
            output.append(doc_id)


def score_row(
    row: dict[str, Any],
    *,
    model: SourceScorer,
    blend_alpha: float,
    blend_base: str,
    candidate_sources: Sequence[str],
    preserve_base_top_k: int,
    top_k: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    bm25_scores, bm25_ranks = ranking_map(row.get('bm25') or [])
    sae_scores, sae_ranks = ranking_map(row.get('sae') or [])
    bm25_sae_scores, bm25_sae_ranks = ranking_map(
        row.get('bm25_sae_score_fusion') or [],
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for source in candidate_sources:
        append_unique(candidates, seen, row.get(source) or [], top_k=top_k)
    if not candidates:
        return []
    features = source_features(
        candidate_ids=candidates,
        bm25_scores=bm25_scores,
        bm25_ranks=bm25_ranks,
        sae_scores=sae_scores,
        sae_ranks=sae_ranks,
        bm25_sae_scores=bm25_sae_scores,
        bm25_sae_ranks=bm25_sae_ranks,
    ).to(device)
    with torch.no_grad():
        learned = model(features).detach().cpu().tolist()
    learned_map = minmax_map(
        dict(zip(candidates, [float(value) for value in learned])),
        candidates,
    )
    if blend_base == 'bm25':
        base_map = minmax_map(bm25_scores, candidates)
    elif blend_base == 'sae':
        base_map = minmax_map(sae_scores, candidates)
    elif blend_base == 'bm25_sae_score_fusion':
        base_map = minmax_map(bm25_sae_scores, candidates)
    else:
        base_map = {doc_id: 0.0 for doc_id in candidates}
    alpha = min(1.0, max(0.0, blend_alpha))
    scores = [
        alpha * learned_map.get(doc_id, 0.0)
        + (1.0 - alpha) * base_map.get(doc_id, 0.0)
        for doc_id in candidates
    ]
    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )
    if preserve_base_top_k > 0 and blend_base != 'none':
        base_order = [
            str(item[0])
            for item in (row.get(blend_base) or [])[:preserve_base_top_k]
        ]
        ranked_scores = {doc_id: score for doc_id, score in ranked}
        output: list[tuple[str, float]] = []
        seen: set[str] = set()
        for doc_id in base_order:
            if doc_id in ranked_scores and doc_id not in seen:
                output.append((doc_id, float(ranked_scores[doc_id])))
                seen.add(doc_id)
        for doc_id, score in ranked:
            if doc_id not in seen:
                output.append((doc_id, float(score)))
                seen.add(doc_id)
            if len(output) >= top_k:
                break
        return output[:top_k]
    return [(doc_id, float(score)) for doc_id, score in ranked[:top_k]]


def source_coverage(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
) -> dict[str, float]:
    total = max(1, len(relevant))
    rel_total = sum(len(row) for row in relevant)
    rel_seen = 0
    row_seen = 0
    for ranking, rel in zip(rankings, relevant):
        docs = {doc_id for doc_id, _score in ranking}
        hit = len(docs & rel)
        rel_seen += hit
        if hit > 0:
            row_seen += 1
    return {
        'positive_label_coverage': rel_seen / max(1, rel_total),
        'positive_row_coverage': row_seen / total,
        'queries': total,
        'relevant_labels': rel_total,
    }


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    rows = read_rankings(args.rankings)
    model = load_scorer(args.scorer, device=device)
    sources = [
        value.strip()
        for value in args.candidate_sources.split(',')
        if value.strip()
    ]
    learned_rankings: list[list[tuple[str, float]]] = []
    baselines: dict[str, list[list[tuple[str, float]]]] = defaultdict(list)
    relevant: list[set[str]] = []
    for row in rows:
        rel = {str(doc_id) for doc_id in row.get('relevant') or []}
        relevant.append(rel)
        learned_rankings.append(
            score_row(
                row,
                model=model,
                blend_alpha=args.blend_alpha,
                blend_base=args.blend_base,
                candidate_sources=sources,
                preserve_base_top_k=args.preserve_base_top_k,
                top_k=args.top_k,
                device=device,
            ),
        )
        for key in (
            'bm25',
            'dense',
            'sae',
            'bm25_sae_score_fusion',
            'bm25_sae_rrf',
            'bm25_sae_calibrated_score_fusion',
        ):
            baselines[key].append([
                (str(item[0]), float(item[1]))
                for item in (row.get(key) or [])[:args.top_k]
            ])

    metrics = {
        key: evaluate_rankings(rankings, relevant)
        for key, rankings in sorted(baselines.items())
    }
    metrics['m212_source_scorer'] = evaluate_rankings(
        learned_rankings,
        relevant,
    )
    diagnostics = {
        'candidate_sources': sources,
        'coverage': {
            key: source_coverage(rankings, relevant)
            for key, rankings in sorted(baselines.items())
        },
        'learned_coverage': source_coverage(learned_rankings, relevant),
        'queries': len(rows),
        'rankings': str(args.rankings),
        'scorer': str(args.scorer),
        'top_k': args.top_k,
        'blend_alpha': args.blend_alpha,
        'blend_base': args.blend_base,
        'preserve_base_top_k': args.preserve_base_top_k,
    }
    payload = {
        'diagnostics': diagnostics,
        'metrics': metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm212_source_scorer_transfer.json', payload)
    with (args.output_dir / 'm212_source_scorer_rankings.jsonl').open(
        'w',
        encoding='utf-8',
    ) as handle:
        for row, ranking in zip(rows, learned_rankings):
            handle.write(json.dumps({
                'm212_source_scorer': ranking,
                'query_id': row.get('query_id'),
                'relevant': row.get('relevant') or [],
            }, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
