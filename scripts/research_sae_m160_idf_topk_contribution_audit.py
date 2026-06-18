#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import (
    clip_sparse_vectors,
    evaluate_rankings,
    load_embeddings,
    load_queries,
    load_retriever,
    minmax_bm25_sae_fusion,
    read_jsonl,
    sparse_df_counter,
)
from research_sae_m160_idf_topk_sweep import (
    encode_activation_candidates,
    select_idf_topk_vectors,
)
from research_sae_m160_latent_bm25_audit import (
    activation_values,
    average_stats,
    bm25_lengths,
    df_summary,
    filtered_indices_values,
    high_df_allowed,
    idf_tensor,
    load_bm25_rankings,
    run_variant,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Compare raw activation TopK against IDF-aware retrieval TopK by '
            'decomposing latent-BM25 contribution into kept/dropped/added atom '
            'groups on fused top-ranked documents.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--audit-rank-k', type=int, default=100)
    parser.add_argument('--intruder-rank-k', type=int, default=20)
    parser.add_argument('--candidate-active-k', type=int, default=256)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--idf-alpha', type=float, default=0.25)
    parser.add_argument('--head-quota', type=int, default=8)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--bm25-k1', type=float, default=1.2)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--bm25-length-mode',
        choices=['l0', 'sum'],
        default='sum',
    )
    parser.add_argument('--score-scale', type=float, default=20.0)
    parser.add_argument('--score-fusion-latent-weight', type=float, default=1.0)
    parser.add_argument('--score-fusion-bm25-weight', type=float, default=0.45)
    parser.add_argument(
        '--fusion-mode',
        choices=['additive', 'residual', 'excess'],
        default='additive',
    )
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--sparse-search-batch-size', type=int, default=256)
    parser.add_argument(
        '--sparse-index-backend',
        choices=['auto', 'python', 'production'],
        default='auto',
    )
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m160_idf_topk_contribution_audit] {message}', flush=True)


def feature_count_from_checkpoint(checkpoint: Path) -> int:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = payload.get('config') or {}
    value = config.get('n_features')
    if value is not None:
        return int(value)
    model_state = payload.get('model') or {}
    weight = model_state.get('query_sae.encoder.weight')
    if weight is None:
        raise ValueError(f'cannot infer n_features from {checkpoint}')
    return int(weight.shape[0])


def normalize_sparse_values(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values.to(torch.float32)
    return F.normalize(values.float().unsqueeze(0), dim=-1, eps=1.0e-8).squeeze(0)


def select_activation_topk_vector(vector: Any, *, active_k: int) -> Any:
    from diffsae.index import SparseVector

    indices = vector.indices.detach().cpu().to(torch.long)
    values = vector.values.detach().cpu().to(torch.float32)
    if indices.numel() == 0 or active_k <= 0:
        return SparseVector(indices=indices[:0], values=values[:0])
    if indices.numel() > active_k:
        order = values.clamp_min(0.0).argsort(descending=True)[:active_k]
        indices = indices[order]
        values = values[order]
    return SparseVector(
        indices=indices.contiguous(),
        values=normalize_sparse_values(values).contiguous(),
    )


def select_activation_topk_vectors(
    vectors: Sequence[Any],
    *,
    active_k: int,
) -> list[Any]:
    return [select_activation_topk_vector(vector, active_k=active_k) for vector in vectors]


def vector_support(vector: Any, *, allowed: set[int] | None = None) -> set[int]:
    indices = vector.indices.detach().cpu().to(torch.long)
    if allowed is None:
        return {int(index) for index in indices.tolist()}
    return {int(index) for index in indices.tolist() if int(index) in allowed}


def vector_map(vector: Any, *, allowed: set[int] | None = None) -> dict[int, float]:
    indices, values = filtered_indices_values(vector, allowed=allowed)
    return {
        int(index): float(value)
        for index, value in zip(indices.tolist(), values.tolist())
        if float(value) > 0.0
    }


def support_overlap_summary(
    left_vectors: Sequence[Any],
    right_vectors: Sequence[Any],
    *,
    left_allowed: set[int] | None = None,
    right_allowed: set[int] | None = None,
) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    for left, right in zip(left_vectors, right_vectors):
        left_set = vector_support(left, allowed=left_allowed)
        right_set = vector_support(right, allowed=right_allowed)
        inter = len(left_set & right_set)
        union = len(left_set | right_set)
        rows.append(
            {
                'left_count': float(len(left_set)),
                'right_count': float(len(right_set)),
                'intersection': float(inter),
                'jaccard': float(inter / union) if union else 1.0,
                'left_only': float(len(left_set - right_set)),
                'right_only': float(len(right_set - left_set)),
            },
        )
    return average_stats(rows)


def transformed_doc_lengths(
    vectors: Sequence[Any],
    *,
    allowed: set[int] | None,
    activation_transform: str,
    mode: str,
) -> tuple[list[float], float]:
    lengths = bm25_lengths(
        vectors,
        allowed=allowed,
        activation_transform=activation_transform,
        mode=mode,
    )
    return lengths, sum(lengths) / max(1, len(lengths))


def transformed_doc_map(
    vector: Any,
    *,
    doc_length: float,
    avgdl: float,
    idf: torch.Tensor,
    allowed: set[int] | None,
    activation_transform: str,
    bm25_k1: float,
    bm25_b: float,
) -> dict[int, float]:
    indices, values = filtered_indices_values(vector, allowed=allowed)
    if indices.numel() == 0:
        return {}
    tf = activation_values(values, activation_transform)
    norm = bm25_k1 * (1.0 - bm25_b + bm25_b * doc_length / max(avgdl, 1.0e-8))
    saturated = (tf * (bm25_k1 + 1.0)) / (tf + norm).clamp_min(1.0e-8)
    weights = saturated * idf[indices]
    return {
        int(index): float(value)
        for index, value in zip(indices.tolist(), weights.tolist())
        if float(value) > 0.0
    }


def rank_class(rank: int, doc_id: str, relevant: set[str], *, intruder_rank_k: int) -> str:
    if doc_id in relevant:
        return 'positive'
    if rank <= intruder_rank_k:
        return f'intruder_top{intruder_rank_k}'
    return 'unjudged_top100'


def empty_nested_float() -> defaultdict[str, float]:
    return defaultdict(float)


def summarize_group_contributions(
    *,
    name: str,
    group_label: str,
    rankings: Sequence[Sequence[tuple[str, float]]],
    query_vectors: Sequence[Any],
    doc_vectors: Sequence[Any],
    other_query_vectors: Sequence[Any],
    other_doc_vectors: Sequence[Any],
    doc_ids: Sequence[str],
    relevant: Sequence[set[str]],
    idf: torch.Tensor,
    df: Counter[int],
    doc_allowed: set[int] | None,
    query_allowed: set[int] | None,
    other_doc_allowed: set[int] | None,
    other_query_allowed: set[int] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    doc_id_to_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    doc_lengths, avgdl = transformed_doc_lengths(
        doc_vectors,
        allowed=doc_allowed,
        activation_transform='sqrt',
        mode=args.bm25_length_mode,
    )
    query_maps = [vector_map(vector, allowed=query_allowed) for vector in query_vectors]
    other_query_supports = [
        vector_support(vector, allowed=other_query_allowed)
        for vector in other_query_vectors
    ]
    doc_map_cache: dict[int, dict[int, float]] = {}
    doc_support_cache: dict[int, set[int]] = {}
    other_doc_support_cache: dict[int, set[int]] = {}

    class_total: defaultdict[str, float] = defaultdict(float)
    class_doc_count: Counter[str] = Counter()
    class_nonzero_count: Counter[str] = Counter()
    group_by_class: dict[str, defaultdict[str, float]] = defaultdict(empty_nested_float)
    atom_by_group: dict[str, dict[int, defaultdict[str, float]]] = defaultdict(
        lambda: defaultdict(empty_nested_float),
    )

    def doc_map(index: int) -> dict[int, float]:
        cached = doc_map_cache.get(index)
        if cached is None:
            cached = transformed_doc_map(
                doc_vectors[index],
                doc_length=doc_lengths[index],
                avgdl=avgdl,
                idf=idf,
                allowed=doc_allowed,
                activation_transform='sqrt',
                bm25_k1=args.bm25_k1,
                bm25_b=args.bm25_b,
            )
            doc_map_cache[index] = cached
        return cached

    def doc_support(index: int) -> set[int]:
        cached = doc_support_cache.get(index)
        if cached is None:
            cached = vector_support(doc_vectors[index], allowed=doc_allowed)
            doc_support_cache[index] = cached
        return cached

    def other_doc_support(index: int) -> set[int]:
        cached = other_doc_support_cache.get(index)
        if cached is None:
            cached = vector_support(other_doc_vectors[index], allowed=other_doc_allowed)
            other_doc_support_cache[index] = cached
        return cached

    for query_index, ranking in enumerate(rankings):
        qmap = query_maps[query_index]
        other_q = other_query_supports[query_index]
        rel = relevant[query_index]
        for rank, (doc_id, _score) in enumerate(ranking[: args.audit_rank_k], 1):
            doc_index = doc_id_to_index.get(str(doc_id))
            if doc_index is None:
                continue
            label = rank_class(
                rank,
                str(doc_id),
                rel,
                intruder_rank_k=args.intruder_rank_k,
            )
            class_doc_count[label] += 1
            dmap = doc_map(doc_index)
            if not qmap or not dmap:
                continue
            this_doc_support = doc_support(doc_index)
            other_doc = other_doc_support(doc_index)
            total = 0.0
            for atom in set(qmap) & set(dmap):
                contribution = qmap[atom] * dmap[atom]
                if contribution <= 0.0:
                    continue
                total += contribution
                if atom in other_q and atom in other_doc:
                    atom_group = 'kept_pair'
                else:
                    atom_group = group_label
                group_by_class[label][atom_group] += contribution
                atom_by_group[atom_group][atom][label] += contribution
                atom_by_group[atom_group][atom]['all'] += contribution
            if total > 0.0:
                class_nonzero_count[label] += 1
                class_total[label] += total

    classes = sorted(set(class_doc_count) | set(class_total))
    by_class: dict[str, Any] = {}
    for label in classes:
        total = float(class_total.get(label, 0.0))
        groups = {
            group: float(value)
            for group, value in sorted(group_by_class[label].items())
        }
        by_class[label] = {
            'doc_count': int(class_doc_count.get(label, 0)),
            'latent_nonzero_doc_count': int(class_nonzero_count.get(label, 0)),
            'total_contribution': total,
            'mean_contribution_per_doc': (
                total / max(1, int(class_doc_count.get(label, 0)))
            ),
            'group_contribution': groups,
            'group_share': {
                group: (float(value) / total if total > 0.0 else 0.0)
                for group, value in groups.items()
            },
        }

    def top_atoms_for_group(group: str, limit: int = 25) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for atom, values in atom_by_group.get(group, {}).items():
            pos = float(values.get('positive', 0.0))
            intr = float(values.get(f'intruder_top{args.intruder_rank_k}', 0.0))
            unjudged = float(values.get('unjudged_top100', 0.0))
            total = float(values.get('all', 0.0))
            rows.append(
                {
                    'atom': int(atom),
                    'df': int(df.get(atom, 0)),
                    'df_ratio': float(df.get(atom, 0) / max(1, len(doc_vectors))),
                    'idf': float(idf[atom].item()) if 0 <= atom < idf.numel() else 0.0,
                    'total_contribution': total,
                    'positive_contribution': pos,
                    f'intruder_top{args.intruder_rank_k}_contribution': intr,
                    'unjudged_top100_contribution': unjudged,
                    'positive_share': pos / total if total > 0.0 else 0.0,
                    f'intruder_top{args.intruder_rank_k}_share': (
                        intr / total if total > 0.0 else 0.0
                    ),
                },
            )
        rows.sort(
            key=lambda row: (
                float(row['total_contribution']),
                float(row['positive_contribution']),
            ),
            reverse=True,
        )
        return rows[:limit]

    return {
        'name': name,
        'group_label': group_label,
        'classes': by_class,
        'top_atoms': {
            'kept_pair': top_atoms_for_group('kept_pair'),
            group_label: top_atoms_for_group(group_label),
        },
        'cache_stats': {
            'doc_maps_materialized': len(doc_map_cache),
            'doc_supports_materialized': len(doc_support_cache),
            'other_doc_supports_materialized': len(other_doc_support_cache),
        },
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    def metric_line(name: str, metrics: dict[str, float]) -> str:
        return (
            f"| `{name}` | {metrics['recall@100']:.6f} | "
            f"{metrics['mrr@20']:.6f} | {metrics['ndcg@10']:.6f} | "
            f"{metrics['map@100']:.6f} |"
        )

    lines = [
        '# IDF TopK Contribution Audit',
        '',
        f"- checkpoint: `{payload['config']['checkpoint']}`",
        f"- corpus_root: `{payload['config']['corpus_root']}`",
        f"- idf_alpha: `{payload['config']['idf_alpha']}`",
        f"- head_quota: `{payload['config']['head_quota']}`",
        '',
        '## Quality',
        '',
        '| Source | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in payload['metrics'].items():
        lines.append(metric_line(name, metrics))

    lines.extend(
        [
            '',
            '## Support Change',
            '',
            '```json',
            json.dumps(payload['support_change'], indent=2, sort_keys=True),
            '```',
            '',
            '## Contribution Summary',
            '',
        ],
    )
    for key in ['raw_on_raw_fusion', 'idf_on_idf_fusion']:
        audit = payload['contribution_audits'][key]
        lines.extend(
            [
                f"### `{key}`",
                '',
                '| Class | Docs | Nonzero latent docs | Total contribution | Group shares |',
                '| --- | ---: | ---: | ---: | --- |',
            ],
        )
        for label, row in sorted(audit['classes'].items()):
            shares = ', '.join(
                f'{group}={share:.4f}'
                for group, share in sorted(row['group_share'].items())
            )
            lines.append(
                f"| `{label}` | {row['doc_count']} | "
                f"{row['latent_nonzero_doc_count']} | "
                f"{row['total_contribution']:.6f} | {shares} |",
            )
        lines.append('')

    lines.extend(
        [
            '## Top Added/Dropped Atoms',
            '',
            '```json',
            json.dumps(
                {
                    'raw_dropped_by_idf': payload['contribution_audits'][
                        'raw_on_raw_fusion'
                    ]['top_atoms'].get('dropped_by_idf', [])[:10],
                    'idf_added_by_idf': payload['contribution_audits'][
                        'idf_on_idf_fusion'
                    ]['top_atoms'].get('added_by_idf', [])[:10],
                },
                indent=2,
                sort_keys=True,
            ),
            '```',
        ],
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log(f'loading qrels from {args.corpus_root}')
    qrels = json.loads((args.corpus_root / 'quality_qrels.json').read_text())
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    query_ids, _query_texts, query_embeddings, relevant = load_queries(query_rows, qrels)
    embed_doc_set = set(doc_ids)
    valid = [index for index, rel in enumerate(relevant) if rel & embed_doc_set]
    query_ids = [query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    feature_count = feature_count_from_checkpoint(args.checkpoint)

    log(f'encoding document activation candidates k={args.candidate_active_k}')
    doc_candidates = encode_activation_candidates(
        retriever.query_sae,
        doc_embeddings,
        candidate_k=args.candidate_active_k,
        batch_size=args.doc_batch_size,
        device=device,
    )
    log(f'encoding query activation candidates k={args.candidate_active_k}')
    query_candidates = encode_activation_candidates(
        retriever.query_sae,
        query_embeddings,
        candidate_k=args.candidate_active_k,
        batch_size=args.query_batch_size,
        device=device,
    )

    raw_doc_vectors = select_activation_topk_vectors(
        doc_candidates,
        active_k=args.doc_active_k,
    )
    raw_query_vectors = select_activation_topk_vectors(
        query_candidates,
        active_k=args.query_active_k,
    )
    raw_df = sparse_df_counter(raw_doc_vectors)
    raw_idf = idf_tensor(
        df=raw_df,
        doc_count=len(raw_doc_vectors),
        feature_count=feature_count,
    )

    candidate_df = sparse_df_counter(doc_candidates)
    candidate_idf = idf_tensor(
        df=candidate_df,
        doc_count=len(doc_candidates),
        feature_count=feature_count,
    )
    head_count = max(1, int(math.ceil(max(1, len(candidate_df)) * 0.01)))
    candidate_head_atoms = {
        int(atom)
        for atom, _count in sorted(
            candidate_df.items(),
            key=lambda item: (-int(item[1]), int(item[0])),
        )[:head_count]
    }
    idf_doc_vectors = select_idf_topk_vectors(
        doc_candidates,
        idf=candidate_idf,
        alpha=args.idf_alpha,
        active_k=args.doc_active_k,
        head_atoms=candidate_head_atoms,
        head_quota=args.head_quota,
    )
    idf_query_vectors = select_idf_topk_vectors(
        query_candidates,
        idf=candidate_idf,
        alpha=args.idf_alpha,
        active_k=args.query_active_k,
        head_atoms=candidate_head_atoms,
        head_quota=args.head_quota,
    )
    del doc_candidates
    del query_candidates
    gc.collect()

    raw_allowed_query_atoms = None
    idf_allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        raw_max_df = int(args.max_df_ratio * max(1, len(raw_doc_vectors)))
        raw_allowed_query_atoms = {
            int(atom)
            for atom, count in raw_df.items()
            if int(count) <= raw_max_df
        }
        idf_max_df = int(args.max_df_ratio * max(1, len(doc_ids)))
        idf_allowed_query_atoms = {
            int(atom)
            for atom, count in candidate_df.items()
            if int(count) <= idf_max_df
        }
        raw_query_vectors = clip_sparse_vectors(
            raw_query_vectors,
            active_k=args.query_active_k,
            allowed=raw_allowed_query_atoms,
        )
        idf_query_vectors = clip_sparse_vectors(
            idf_query_vectors,
            active_k=args.query_active_k,
            allowed=idf_allowed_query_atoms,
        )

    idf_df = sparse_df_counter(idf_doc_vectors)
    idf_variant_idf = idf_tensor(
        df=idf_df,
        doc_count=len(idf_doc_vectors),
        feature_count=feature_count,
    )
    idf_allowed, idf_removed = high_df_allowed(
        df=idf_df,
        feature_count=feature_count,
        prune_frac=0.01,
    )

    bm25_rankings = load_bm25_rankings(args.baseline_rankings, query_ids=query_ids)

    log('running raw latent_bm25_sqrt')
    raw_result = run_variant(
        name='raw_topk_latent_bm25_sqrt',
        kind='latent_bm25',
        doc_vectors=raw_doc_vectors,
        query_vectors=raw_query_vectors,
        doc_ids=doc_ids,
        relevant=relevant,
        args=args,
        idf=raw_idf,
        activation_transform='sqrt',
    )
    raw_rankings = raw_result.pop('rankings')
    log('running idf_topk_a0p25_hq8 latent_bm25_sqrt_head_prune_0p01')
    idf_result = run_variant(
        name='idf_topk_latent_bm25_sqrt_head_prune_0p01',
        kind='latent_bm25',
        doc_vectors=idf_doc_vectors,
        query_vectors=idf_query_vectors,
        doc_ids=doc_ids,
        relevant=relevant,
        args=args,
        idf=idf_variant_idf,
        doc_allowed=idf_allowed,
        query_allowed=idf_allowed,
        activation_transform='sqrt',
    )
    idf_rankings = idf_result.pop('rankings')

    raw_fusion_rankings = [
        minmax_bm25_sae_fusion(
            latent_ranking,
            bm25_ranking,
            weight_sae=args.score_fusion_latent_weight,
            weight_bm25=args.score_fusion_bm25_weight,
            mode=args.fusion_mode,
            top_k=args.top_k,
        )
        for bm25_ranking, latent_ranking in zip(bm25_rankings, raw_rankings)
    ]
    idf_fusion_rankings = [
        minmax_bm25_sae_fusion(
            latent_ranking,
            bm25_ranking,
            weight_sae=args.score_fusion_latent_weight,
            weight_bm25=args.score_fusion_bm25_weight,
            mode=args.fusion_mode,
            top_k=args.top_k,
        )
        for bm25_ranking, latent_ranking in zip(bm25_rankings, idf_rankings)
    ]

    log('summarizing support overlap')
    support_change = {
        'query_raw_vs_idf_final': support_overlap_summary(
            raw_query_vectors,
            idf_query_vectors,
            right_allowed=idf_allowed,
        ),
        'doc_raw_vs_idf_final': support_overlap_summary(
            raw_doc_vectors,
            idf_doc_vectors,
            right_allowed=idf_allowed,
        ),
    }

    log('auditing raw dropped contribution on raw fusion top docs')
    raw_audit = summarize_group_contributions(
        name='raw_on_raw_fusion',
        group_label='dropped_by_idf',
        rankings=raw_fusion_rankings,
        query_vectors=raw_query_vectors,
        doc_vectors=raw_doc_vectors,
        other_query_vectors=idf_query_vectors,
        other_doc_vectors=idf_doc_vectors,
        doc_ids=doc_ids,
        relevant=relevant,
        idf=raw_idf,
        df=raw_df,
        doc_allowed=None,
        query_allowed=None,
        other_doc_allowed=idf_allowed,
        other_query_allowed=idf_allowed,
        args=args,
    )
    log('auditing idf added contribution on idf fusion top docs')
    idf_audit = summarize_group_contributions(
        name='idf_on_idf_fusion',
        group_label='added_by_idf',
        rankings=idf_fusion_rankings,
        query_vectors=idf_query_vectors,
        doc_vectors=idf_doc_vectors,
        other_query_vectors=raw_query_vectors,
        other_doc_vectors=raw_doc_vectors,
        doc_ids=doc_ids,
        relevant=relevant,
        idf=idf_variant_idf,
        df=idf_df,
        doc_allowed=idf_allowed,
        query_allowed=idf_allowed,
        other_doc_allowed=None,
        other_query_allowed=None,
        args=args,
    )

    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents_with_embeddings': len(doc_ids),
            'queries_with_embedding_and_relevance': len(query_ids),
            'feature_count': feature_count,
            'top_k': args.top_k,
            'audit_rank_k': args.audit_rank_k,
            'intruder_rank_k': args.intruder_rank_k,
        },
        'df_summary': {
            'raw_topk': df_summary(raw_df, doc_count=len(raw_doc_vectors)),
            'idf_topk': df_summary(idf_df, doc_count=len(idf_doc_vectors)),
            'candidate_topk': df_summary(candidate_df, doc_count=len(raw_doc_vectors)),
        },
        'idf_head_prune': {
            'removed_atom_count': len(idf_removed),
            'removed_atoms_top20': idf_removed[:20],
        },
        'support_change': support_change,
        'metrics': {
            'raw_latent_bm25_sqrt': raw_result['metrics'],
            'raw_bm25_latent_bm25_sqrt_score_fusion': evaluate_rankings(
                raw_fusion_rankings,
                relevant,
            ),
            'idf_latent_bm25_sqrt_head_prune_0p01': idf_result['metrics'],
            'idf_bm25_latent_bm25_sqrt_score_fusion': evaluate_rankings(
                idf_fusion_rankings,
                relevant,
            ),
        },
        'variant_stats': {
            'raw': raw_result['stats'],
            'idf': idf_result['stats'],
        },
        'contribution_audits': {
            'raw_on_raw_fusion': raw_audit,
            'idf_on_idf_fusion': idf_audit,
        },
        'notes': {
            'intruder_definition': (
                'intruder_topK is an unjudged/non-qrel top-ranked proxy for '
                'diagnostics only; it is not a training negative label.'
            ),
        },
    }
    write_json(args.output_dir / 'm160_idf_topk_contribution_audit.json', payload)
    render_markdown(payload, args.output_dir / 'm160_idf_topk_contribution_audit.md')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
