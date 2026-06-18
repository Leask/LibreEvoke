#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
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
from research_sae_m160_latent_bm25_audit import (
    average_stats,
    df_summary,
    high_df_allowed,
    idf_tensor,
    load_bm25_rankings,
    run_variant,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Post-hoc IDF-aware retrieval TopK sweep for latent-BM25. '
            'The SAE is fixed; only retrieval support selection changes.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, default=None)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-active-k', type=int, default=256)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument('--head-quotas', nargs='+', type=int, default=[4, 8, 12])
    parser.add_argument(
        '--include-no-quota',
        action='store_true',
        help='Also evaluate IDF-aware selection without a head quota.',
    )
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
    print(f'[m160_idf_topk_sweep] {message}', flush=True)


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


@torch.no_grad()
def encode_activation_candidates(
    sae: torch.nn.Module,
    embeddings: torch.Tensor,
    *,
    candidate_k: int,
    batch_size: int,
    device: torch.device,
) -> list[Any]:
    from diffsae.index import SparseVector

    was_training = sae.training
    sae.eval()
    out: list[Any] = []
    for start in range(0, embeddings.size(0), batch_size):
        batch = embeddings[start:start + batch_size].to(device)
        pre = sae.encoder(batch)
        activations = sae._activate(pre)  # type: ignore[attr-defined]
        k = min(int(candidate_k), int(activations.size(1)))
        values, indices = activations.topk(k=k, dim=-1)
        for row_indices, row_values in zip(indices, values):
            keep = row_values > 0.0
            out.append(
                SparseVector(
                    indices=row_indices[keep].detach().cpu().to(torch.long).contiguous(),
                    values=row_values[keep].detach().cpu().to(torch.float32).contiguous(),
                ),
            )
    sae.train(was_training)
    return out


def select_idf_topk_vector(
    vector: Any,
    *,
    idf: torch.Tensor,
    alpha: float,
    active_k: int,
    head_atoms: set[int],
    head_quota: int | None,
) -> Any:
    from diffsae.index import SparseVector

    indices = vector.indices.detach().cpu().to(torch.long)
    values = vector.values.detach().cpu().to(torch.float32)
    if indices.numel() == 0 or active_k <= 0:
        return SparseVector(indices=indices[:0], values=values[:0])
    scores = values.clamp_min(0.0) * idf[indices].clamp_min(0.0).pow(float(alpha))
    order = scores.argsort(descending=True)
    selected: list[int] = []
    head_count = 0
    for offset in order.tolist():
        atom = int(indices[offset])
        if head_quota is not None and atom in head_atoms:
            if head_count >= head_quota:
                continue
            head_count += 1
        selected.append(offset)
        if len(selected) >= active_k:
            break
    if not selected:
        return SparseVector(indices=indices[:0], values=values[:0])
    pick = torch.tensor(selected, dtype=torch.long)
    return SparseVector(
        indices=indices[pick].contiguous(),
        values=normalize_sparse_values(values[pick]).contiguous(),
    )


def select_idf_topk_vectors(
    vectors: Sequence[Any],
    *,
    idf: torch.Tensor,
    alpha: float,
    active_k: int,
    head_atoms: set[int],
    head_quota: int | None,
) -> list[Any]:
    return [
        select_idf_topk_vector(
            vector,
            idf=idf,
            alpha=alpha,
            active_k=active_k,
            head_atoms=head_atoms,
            head_quota=head_quota,
        )
        for vector in vectors
    ]


def format_float(value: float) -> str:
    text = f'{value:g}'
    return text.replace('.', 'p').replace('-', 'm')


def quota_label(value: int | None) -> str:
    return 'noquota' if value is None else f'hq{value}'


def metric_row(metrics: dict[str, float]) -> dict[str, float]:
    return {
        'recall@100': float(metrics.get('recall@100', 0.0)),
        'mrr@20': float(metrics.get('mrr@20', 0.0)),
        'ndcg@10': float(metrics.get('ndcg@10', 0.0)),
        'map@100': float(metrics.get('map@100', 0.0)),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    rows: list[tuple[str, dict[str, float], str]] = []
    for name, result in payload['variants'].items():
        rows.append((name, result['metrics'], 'latent'))
        fused = payload.get('fusion_metrics', {}).get(f'bm25_{name}_score_fusion')
        if fused:
            rows.append((f'bm25_{name}_score_fusion', fused, 'fusion'))
    rows.sort(key=lambda row: metric_row(row[1])['ndcg@10'], reverse=True)
    lines = [
        '# IDF-aware TopK Sweep',
        '',
        f"- checkpoint: `{payload['config']['checkpoint']}`",
        f"- corpus_root: `{payload['config']['corpus_root']}`",
        f"- candidate_active_k: `{payload['config']['candidate_active_k']}`",
        f"- doc_active_k: `{payload['config']['doc_active_k']}`",
        f"- query_active_k: `{payload['config']['query_active_k']}`",
        '',
        '## Quality',
        '',
        '| Source | Kind | R@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics, kind in rows:
        row = metric_row(metrics)
        lines.append(
            f"| `{name}` | {kind} | {row['recall@100']:.6f} | "
            f"{row['mrr@20']:.6f} | {row['ndcg@10']:.6f} | "
            f"{row['map@100']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Candidate DF Summary',
            '',
            '```json',
            json.dumps(payload['candidate_df_summary'], indent=2, sort_keys=True),
            '```',
            '',
            '## Selected DF Summary',
            '',
            '```json',
            json.dumps(payload['selected_df_summary'], indent=2, sort_keys=True),
            '```',
        ],
    )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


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

    candidate_df = sparse_df_counter(doc_candidates)
    idf = idf_tensor(df=candidate_df, doc_count=len(doc_candidates), feature_count=feature_count)
    max_df = int(0.01 * max(1, len(doc_candidates)))
    head_count = max(1, int(math.ceil(max(1, len(candidate_df)) * 0.01)))
    head_atoms = {
        int(atom)
        for atom, _count in sorted(
            candidate_df.items(),
            key=lambda item: (-int(item[1]), int(item[0])),
        )[:head_count]
    }
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        query_max_df = int(args.max_df_ratio * max(1, len(doc_candidates)))
        allowed_query_atoms = {
            int(atom)
            for atom, count in candidate_df.items()
            if int(count) <= query_max_df
        }

    bm25_rankings = load_bm25_rankings(args.baseline_rankings, query_ids=query_ids)
    quotas: list[int | None] = list(args.head_quotas)
    if args.include_no_quota:
        quotas = [None] + quotas

    variants: dict[str, Any] = {}
    fusion_metrics: dict[str, dict[str, float]] = {}
    selected_df_summary: dict[str, Any] = {}
    quota_details: dict[str, Any] = {}
    for alpha in args.alphas:
        for quota in quotas:
            name = f'idf_topk_a{format_float(alpha)}_{quota_label(quota)}'
            log(f'variant {name}: selecting support')
            doc_vectors = select_idf_topk_vectors(
                doc_candidates,
                idf=idf,
                alpha=float(alpha),
                active_k=args.doc_active_k,
                head_atoms=head_atoms,
                head_quota=quota,
            )
            query_vectors = select_idf_topk_vectors(
                query_candidates,
                idf=idf,
                alpha=float(alpha),
                active_k=args.query_active_k,
                head_atoms=head_atoms,
                head_quota=quota,
            )
            if allowed_query_atoms is not None:
                query_vectors = clip_sparse_vectors(
                    query_vectors,
                    active_k=args.query_active_k,
                    allowed=allowed_query_atoms,
                )
            selected_df = sparse_df_counter(doc_vectors)
            selected_df_summary[name] = df_summary(
                selected_df,
                doc_count=len(doc_vectors),
            )
            allowed, removed = high_df_allowed(
                df=selected_df,
                feature_count=feature_count,
                prune_frac=0.01,
            )
            quota_details[name] = {
                'alpha': alpha,
                'head_quota': quota,
                'candidate_head_atom_count': len(head_atoms),
                'selected_head_prune_0p01_removed_top20': removed[:20],
            }
            result = run_variant(
                name=name,
                kind='latent_bm25',
                doc_vectors=doc_vectors,
                query_vectors=query_vectors,
                doc_ids=doc_ids,
                relevant=relevant,
                args=args,
                idf=idf_tensor(
                    df=selected_df,
                    doc_count=len(doc_vectors),
                    feature_count=feature_count,
                ),
                doc_allowed=allowed,
                query_allowed=allowed,
                activation_transform='sqrt',
            )
            rankings = result.pop('rankings')
            variants[name] = result
            fusion_metrics[f'bm25_{name}_score_fusion'] = evaluate_rankings(
                [
                    minmax_bm25_sae_fusion(
                        latent_ranking,
                        bm25_ranking,
                        weight_sae=args.score_fusion_latent_weight,
                        weight_bm25=args.score_fusion_bm25_weight,
                        mode=args.fusion_mode,
                        top_k=args.top_k,
                    )
                    for bm25_ranking, latent_ranking in zip(bm25_rankings, rankings)
                ],
                relevant,
            )
            del doc_vectors
            del query_vectors
            gc.collect()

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
        },
        'candidate_df_summary': df_summary(candidate_df, doc_count=len(doc_candidates)),
        'quota_details': quota_details,
        'selected_df_summary': selected_df_summary,
        'variants': variants,
        'fusion_metrics': fusion_metrics,
    }
    write_json(args.output_dir / 'm160_idf_topk_sweep.json', payload)
    render_markdown(payload, args.output_dir / 'm160_idf_topk_sweep.md')
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
