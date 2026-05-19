#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    ensure_dir,
    tokenize,
    write_json,
)
from research_sae_m29_query_ranking_train import (
    DEFAULT_DATASETS,
    DEFAULT_DATA_ROOT,
    DEFAULT_PREFIX_CACHE,
    DatasetContext,
    build_context,
    metric_row,
    trace_candidate_counts,
)
from research_sae_m31_joint_final_ranking_train import (
    build_doc_token_df,
    export_payload_pairs,
    lexical_df_features,
    sae_df_fraction_tensor,
)
from research_sae_m40_df_gate_sweep import is_broad, parse_float_csv
from research_sae_m42_atom_utility_prune_sweep import parse_int_csv
from research_sae_text_atom_eval_checkpoint import load_checkpoint
from research_sae_text_atom_train import (
    TextAtomCollator,
    TextAtomDataset,
    TextAtomExample,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/m40/lexical-df-gate-train-eval-current'
    / 'm31_joint_final_ranking_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m45/checkpoint-export-sweep'
METRICS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
HARD_DATASETS = ['trec-covid', 'msmarco', 'dbpedia-entity', 'nfcorpus']


@dataclass(frozen=True)
class ScoredQuery:
    query_id: str
    rows: tuple[tuple[str, float, float], ...]


@dataclass(frozen=True)
class Bm25QueryScores:
    scores: dict[int, float]


@dataclass(frozen=True)
class EncodedQuery:
    record_id: str
    support_logits: torch.Tensor
    value_pred: torch.Tensor
    content_mean_df: float
    content_high_df_share: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M45 checkpoint export sweep. This loads one text-to-atoms '
            'checkpoint, generates fanout-aware query payload variants, and '
            'evaluates BM25+SAE DF gates without repeatedly rescanning the '
            'same checkpoint from separate processes.'
        ),
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--prefix-cache-root', type=Path, default=DEFAULT_PREFIX_CACHE)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--bm25-mode', choices=('plain', 'field_aware'), default='plain')
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--pool-active-dims', default='96,128')
    parser.add_argument('--export-active-dims', default='40,48,56')
    parser.add_argument(
        '--fanout-powers',
        default='0.10,0.15,0.20,0.25,0.30,0.35,0.50',
    )
    parser.add_argument('--thresholds', default='0.10,0.12,0.15')
    parser.add_argument('--low-weights', default='0.30,0.35,0.40,0.45')
    parser.add_argument('--high-weights', default='0.75,1.0,1.25')
    parser.add_argument('--high-share-threshold', type=float, default=0.25)
    parser.add_argument('--content-high-df-feature-threshold', type=float, default=0.10)
    parser.add_argument('--top-n', type=int, default=20)
    parser.add_argument('--device', default='mps')
    return parser.parse_args()


def context_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=args.data_root,
        teacher_run=args.teacher_run,
        prefix_cache_root=args.prefix_cache_root,
        score_mode=args.score_mode,
        bm25_mode=args.bm25_mode,
        bm25_weight=args.bm25_weight,
        teacher_sae_weight=args.teacher_sae_weight,
        student_sae_weight=0.75,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        max_candidates=args.max_candidates,
        qrel_target_boost=0.0,
    )


def resolve_device(name: str) -> torch.device:
    if name == 'mps' and not torch.backends.mps.is_available():
        return torch.device('cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(name)


def encode_queries(
    *,
    model: torch.nn.Module,
    vocab: dict[str, int],
    checkpoint_config: dict[str, Any],
    context: DatasetContext,
    high_df_threshold: float,
    device: torch.device,
) -> list[EncodedQuery]:
    max_tokens = int(checkpoint_config['max_tokens'])
    feature_mode = str(checkpoint_config['feature_mode'])
    doc_df, doc_count = build_doc_token_df(context)
    examples = [
        TextAtomExample(
            record_id=query.record_id,
            text=query.text,
            kind=1,
            dimensions=[],
            weights=[],
        )
        for query in context.queries
    ]
    dataset = TextAtomDataset(
        examples,
        vocab=vocab,
        max_tokens=max_tokens,
        feature_mode=feature_mode,
    )
    collator = TextAtomCollator(dataset)
    rows: list[EncodedQuery] = []
    model.eval()
    with torch.no_grad():
        for example in examples:
            batch = collator([example])
            support_logits, value_pred = model(
                batch['token_ids'].to(device),
                batch['kinds'].to(device),
            )
            content_mean_df, content_high_df_share = lexical_df_features(
                query_text=example.text,
                doc_df=doc_df,
                doc_count=doc_count,
                high_df_threshold=high_df_threshold,
            )
            rows.append(
                EncodedQuery(
                    record_id=example.record_id,
                    support_logits=support_logits[0].detach().cpu(),
                    value_pred=value_pred[0].detach().cpu(),
                    content_mean_df=content_mean_df,
                    content_high_df_share=content_high_df_share,
                )
            )
    return rows


def export_pairs_from_encoded(
    *,
    encoded: EncodedQuery,
    df_fraction: torch.Tensor,
    pool_dims: int,
    export_dims: int,
    fanout_power: float,
) -> list[tuple[int, float]]:
    # Reuse the same scoring semantics as M43/M44, but run it against cached
    # checkpoint outputs so M45 can sweep many physical payload shapes cheaply.
    pairs = export_payload_pairs(
        support_logits=encoded.support_logits.unsqueeze(0),
        value_pred=encoded.value_pred.unsqueeze(0),
        df_fraction=df_fraction,
        pool_dims=pool_dims,
        export_dims=export_dims,
        fanout_power=fanout_power,
    )
    return pairs


def build_query_latents(
    *,
    encoded_queries: Sequence[EncodedQuery],
    df_fraction: torch.Tensor,
    pool_dims: int,
    export_dims: int,
    fanout_power: float,
) -> list[LatentRecord]:
    rows: list[LatentRecord] = []
    for encoded in encoded_queries:
        pairs = export_pairs_from_encoded(
            encoded=encoded,
            df_fraction=df_fraction,
            pool_dims=pool_dims,
            export_dims=export_dims,
            fanout_power=fanout_power,
        )
        weights = [weight for _dim, weight in pairs]
        rows.append(
            LatentRecord(
                record_id=encoded.record_id,
                dimensions=[dim for dim, _weight in pairs],
                weights=weights,
                norm=math.sqrt(sum(weight * weight for weight in weights)),
                metadata={
                    'source': 'm45_checkpoint_export_sweep',
                    'content_mean_df': encoded.content_mean_df,
                    'content_high_df_share': encoded.content_high_df_share,
                    'export_pool_active_dims': pool_dims,
                    'export_active_dims': export_dims,
                    'export_fanout_power': fanout_power,
                },
            )
        )
    return rows


def bm25_query_dims(
    query: EmbeddingRecord,
    *,
    bm25_mode: str,
) -> list[tuple[str, float]]:
    dims: list[tuple[str, float]] = []
    for term in set(tokenize(query.text)):
        if bm25_mode == 'plain':
            dims.append((term, 1.0))
        elif bm25_mode == 'field_aware':
            dims.append((f'title:{term}', 2.0))
            dims.append((f'body:{term}', 1.0))
        else:
            raise ValueError(f'unsupported BM25 mode: {bm25_mode}')
    return dims


def precompute_scores(
    *,
    context: DatasetContext,
    latents: Sequence[LatentRecord],
    bm25_scores: dict[str, Bm25QueryScores],
) -> dict[str, ScoredQuery]:
    doc_ids = [row.record_id for row in context.documents]
    latent_by_id = {row.record_id: row for row in latents}
    output: dict[str, ScoredQuery] = {}
    for query in context.queries:
        source_scores: dict[int, dict[str, float]] = {
            doc_index: {'bm25': score}
            for doc_index, score in bm25_scores[query.record_id].scores.items()
        }
        latent = latent_by_id[query.record_id]
        for dim, query_weight in zip(latent.dimensions, latent.weights):
            for doc_index, impact in context.teacher_postings.get(
                ('sae', str(dim)),
                [],
            ):
                scores = source_scores.setdefault(doc_index, {})
                scores['sae'] = scores.get('sae', 0.0) + query_weight * impact

        sae_max = max(
            (scores.get('sae', 0.0) for scores in source_scores.values()),
            default=0.0,
        )
        rows = []
        for doc_index, scores in source_scores.items():
            bm25_norm = scores.get('bm25', 0.0)
            sae_norm = (
                scores.get('sae', 0.0) / sae_max
                if sae_max > 0.0 else 0.0
            )
            rows.append((doc_ids[doc_index], bm25_norm, sae_norm))
        output[query.record_id] = ScoredQuery(
            query_id=query.record_id,
            rows=tuple(rows),
        )
    return output


def precompute_bm25_scores(
    *,
    context: DatasetContext,
    bm25_mode: str,
) -> dict[str, Bm25QueryScores]:
    output: dict[str, Bm25QueryScores] = {}
    for query in context.queries:
        scores: dict[int, float] = {}
        for dim_key, query_weight in bm25_query_dims(query, bm25_mode=bm25_mode):
            for doc_index, impact in context.teacher_postings.get(
                ('bm25', dim_key),
                [],
            ):
                scores[doc_index] = scores.get(doc_index, 0.0) + query_weight * impact
        max_score = max(scores.values(), default=0.0)
        if max_score > 0.0:
            scores = {
                doc_index: score / max_score
                for doc_index, score in scores.items()
            }
        output[query.record_id] = Bm25QueryScores(scores=scores)
    return output


def rankings_for_gate(
    *,
    context: DatasetContext,
    latents: Sequence[LatentRecord],
    scored: dict[str, ScoredQuery],
    threshold: float,
    low_weight: float,
    high_weight: float,
    high_share_threshold: float,
    final_k: int,
) -> tuple[dict[str, list[tuple[str, float]]], int]:
    latent_by_id = {row.record_id: row for row in latents}
    rankings: dict[str, list[tuple[str, float]]] = {}
    broad_count = 0
    for query in context.queries:
        latent = latent_by_id[query.record_id]
        metadata = latent.metadata or {}
        broad = is_broad(
            mean_df=float(metadata.get('content_mean_df') or 0.0),
            high_share=float(metadata.get('content_high_df_share') or 0.0),
            threshold=threshold,
            high_share_threshold=high_share_threshold,
        )
        if broad:
            broad_count += 1
        sae_weight = low_weight if broad else high_weight
        rows = [
            (doc_id, bm25_norm + sae_weight * sae_norm)
            for doc_id, bm25_norm, sae_norm in scored[query.record_id].rows
            if bm25_norm > 0.0 or sae_norm > 0.0
        ]
        rows.sort(key=lambda item: (-item[1], item[0]))
        rankings[query.record_id] = rows[:final_k]
    return rankings, broad_count


def evaluate_gate(
    *,
    contexts: dict[str, DatasetContext],
    latents: dict[str, list[LatentRecord]],
    scored: dict[str, dict[str, ScoredQuery]],
    threshold: float,
    low_weight: float,
    high_weight: float,
    high_share_threshold: float,
    final_k: int,
) -> dict[str, Any]:
    results: dict[str, dict[str, float]] = {}
    broad_counts: dict[str, int] = {}
    for dataset, context in contexts.items():
        rankings, broad_count = rankings_for_gate(
            context=context,
            latents=latents[dataset],
            scored=scored[dataset],
            threshold=threshold,
            low_weight=low_weight,
            high_weight=high_weight,
            high_share_threshold=high_share_threshold,
            final_k=final_k,
        )
        results[dataset] = metric_row(
            rankings,
            context.queries,
            context.quality_qrels,
        )
        broad_counts[dataset] = broad_count
    mean = {
        metric: statistics.fmean(results[dataset][metric] for dataset in contexts)
        for metric in METRICS
    }
    return {
        'threshold': threshold,
        'low_weight': low_weight,
        'high_weight': high_weight,
        'high_share_threshold': high_share_threshold,
        'score': mean['ndcg@10'] + mean['map@100'],
        'mean': mean,
        'hard_datasets': {
            dataset: results[dataset]
            for dataset in HARD_DATASETS
            if dataset in results
        },
        'broad_counts': broad_counts,
    }


def physical_means(
    *,
    contexts: dict[str, DatasetContext],
    latents: dict[str, list[LatentRecord]],
) -> dict[str, float]:
    by_dataset = {}
    for dataset, context in contexts.items():
        sae_postings = {
            key: value
            for key, value in context.teacher_postings.items()
            if key[0] == 'sae'
        }
        by_dataset[dataset] = trace_candidate_counts(
            queries=context.queries,
            query_latents=latents[dataset],
            bm25_postings=context.bm25_postings,
            sae_postings=sae_postings,
        )
    return {
        key: statistics.fmean(row[key] for row in by_dataset.values())
        for key in ['candidate_docs', 'bm25_postings', 'sae_postings']
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M45 Checkpoint Export Sweep',
        '',
        f"- `created_at`: `{payload['created_at']}`",
        f"- `checkpoint`: `{payload['config']['checkpoint']}`",
        f"- `elapsed_seconds`: `{payload['elapsed_seconds']:.1f}`",
        '',
        '## M44 Reference',
        '',
        '| Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        '| 0.8691 | 0.9090 | 0.7945 | 0.7677 | 0.4641 | 2822.8 | 1157.4 |',
        '',
        '## Top Results',
        '',
        '| Rank | Pool | Export | Fanout | Threshold | Low | High | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | TREC MAP | Candidate docs | SAE postings |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for index, row in enumerate(payload['top_results'], start=1):
        mean = row['mean']
        trec = row['hard_datasets'].get('trec-covid', {})
        physical = row['physical_means']
        lines.append(
            f'| {index} | {row["pool_active_dims"]} | '
            f'{row["export_active_dims"]} | {row["fanout_power"]:.2f} | '
            f'{row["threshold"]:.2f} | {row["low_weight"]:.2f} | '
            f'{row["high_weight"]:.2f} | {mean["recall@100"]:.4f} | '
            f'{mean["mrr@20"]:.4f} | {mean["ndcg@10"]:.4f} | '
            f'{mean["map@100"]:.4f} | '
            f'{trec.get("map@100", 0.0):.4f} | '
            f'{physical["candidate_docs"]:.1f} | '
            f'{physical["sae_postings"]:.1f} |'
        )
    lines.extend(
        [
            '',
            '## Best Broad Counts',
            '',
            '| Dataset | Broad queries |',
            '| --- | ---: |',
        ]
    )
    best = payload['top_results'][0] if payload['top_results'] else None
    if best is not None:
        for dataset in HARD_DATASETS:
            lines.append(f'| `{dataset}` | {best["broad_counts"].get(dataset, 0)} |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    ensure_dir(args.output_dir)
    ctx_args = context_args(args)
    contexts = {
        dataset: build_context(dataset=dataset, args=ctx_args)
        for dataset in args.datasets
    }
    device = resolve_device(args.device)
    model, vocab, checkpoint_config = load_checkpoint(args.checkpoint, device=device)
    latent_dims = int(checkpoint_config['latent_dims'])
    encoded_queries = {
        dataset: encode_queries(
            model=model,
            vocab=vocab,
            checkpoint_config=checkpoint_config,
            context=context,
            high_df_threshold=args.content_high_df_feature_threshold,
            device=device,
        )
        for dataset, context in contexts.items()
    }
    df_fractions = {
        dataset: sae_df_fraction_tensor(
            context=context,
            latent_dims=latent_dims,
            device=torch.device('cpu'),
        )
        for dataset, context in contexts.items()
    }
    bm25_scores = {
        dataset: precompute_bm25_scores(
            context=context,
            bm25_mode=args.bm25_mode,
        )
        for dataset, context in contexts.items()
    }
    rows: list[dict[str, Any]] = []
    for pool_dims in parse_int_csv(args.pool_active_dims):
        for export_dims in parse_int_csv(args.export_active_dims):
            if export_dims > pool_dims:
                continue
            for fanout_power in parse_float_csv(args.fanout_powers):
                current_latents = {
                    dataset: build_query_latents(
                        encoded_queries=encoded_queries[dataset],
                        df_fraction=df_fractions[dataset],
                        pool_dims=pool_dims,
                        export_dims=export_dims,
                        fanout_power=fanout_power,
                    )
                    for dataset in contexts
                }
                current_scored = {
                    dataset: precompute_scores(
                        context=context,
                        latents=current_latents[dataset],
                        bm25_scores=bm25_scores[dataset],
                    )
                    for dataset, context in contexts.items()
                }
                physical = physical_means(
                    contexts=contexts,
                    latents=current_latents,
                )
                for threshold in parse_float_csv(args.thresholds):
                    for low_weight in parse_float_csv(args.low_weights):
                        for high_weight in parse_float_csv(args.high_weights):
                            row = evaluate_gate(
                                contexts=contexts,
                                latents=current_latents,
                                scored=current_scored,
                                threshold=threshold,
                                low_weight=low_weight,
                                high_weight=high_weight,
                                high_share_threshold=args.high_share_threshold,
                                final_k=args.top_k,
                            )
                            row.update(
                                {
                                    'pool_active_dims': pool_dims,
                                    'export_active_dims': export_dims,
                                    'fanout_power': fanout_power,
                                    'physical_means': physical,
                                }
                            )
                            rows.append(row)
                print(
                    'finished payload '
                    f'pool={pool_dims} export={export_dims} '
                    f'fanout={fanout_power:.2f}',
                    flush=True,
                )
    rows.sort(key=lambda row: row['score'], reverse=True)
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_seconds': time.perf_counter() - started,
        'config': {
            'checkpoint': str(args.checkpoint),
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'teacher_run': args.teacher_run,
            'score_mode': args.score_mode,
            'bm25_mode': args.bm25_mode,
            'pool_active_dims': args.pool_active_dims,
            'export_active_dims': args.export_active_dims,
            'fanout_powers': args.fanout_powers,
            'thresholds': args.thresholds,
            'low_weights': args.low_weights,
            'high_weights': args.high_weights,
            'high_share_threshold': args.high_share_threshold,
            'content_high_df_feature_threshold': (
                args.content_high_df_feature_threshold
            ),
            'device': str(device),
        },
        'top_results': rows[: args.top_n],
        'all_results': rows,
    }
    write_json(args.output_dir / 'm45_checkpoint_export_sweep.json', payload)
    render_markdown(payload, args.output_dir / 'm45_checkpoint_export_sweep.md')
    print(f'wrote M45 checkpoint export sweep -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
